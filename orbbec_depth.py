"""Orbbec Gemini E 뎁스 센서 모듈 (Orbbec SDK v1, ctypes).

왜 이렇게 했나:
- Gemini E는 OpenNI 프로토콜(펌웨어 v1.x) 장치라 SDK v2(pyorbbecsdk2)는 인식 못 하고 SDK v1만 지원.
- 공식 v1 파이썬 패키지는 Intel Mac용 모듈이 깨져 있어서, SDK 본체(orbbec_sdk/libOrbbecSDK.1.10.dylib)의
  C API를 ctypes로 직접 호출.
- macOS에서는 컬러 카메라를 OS가 점유해서 SDK로 못 엶 → 컬러는 OpenCV(카메라 번호 1)로 받고,
  뎁스만 여기서 받음. 하드웨어 D2C를 켜서 뎁스를 컬러 카메라 시점에 맞춰 정렬해서 출력.

    from orbbec_depth import OrbbecDepth
    with OrbbecDepth() as cam:
        depth_mm = cam.latest()      # uint16 (360, 640), 단위 mm, 0 = 측정 불가 / 아직 없으면 None
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LIB = os.path.join(_HERE, "orbbec_sdk", "libOrbbecSDK.1.10.dylib")

# ---- SDK v1.10.5 상수 (ObTypes.h / Property.h) ----
OB_SENSOR_DEPTH = 3
OB_PERMISSION_READ, OB_PERMISSION_READ_WRITE = 1, 3
OB_PROP_DEPTH_ALIGN_HARDWARE_BOOL = 42
OB_PROP_LASER_BOOL = 3          # IR 레이저(프로젝터) on/off
OB_PROP_LDP_STATUS_BOOL = 32    # 레이저 근접 보호(LDP) 작동 중이면 True (읽기 전용)
LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR, LOG_FATAL, LOG_OFF = range(6)

_P, _E, _U32 = ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint32


class _Intrinsic(ct.Structure):
    _fields_ = [("fx", ct.c_float), ("fy", ct.c_float), ("cx", ct.c_float), ("cy", ct.c_float),
                ("width", ct.c_int16), ("height", ct.c_int16)]


class _Distortion(ct.Structure):
    _fields_ = [(k, ct.c_float) for k in ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")]


class _Transform(ct.Structure):
    _fields_ = [("rot", ct.c_float * 9), ("trans", ct.c_float * 3)]


class _CameraParam(ct.Structure):
    _fields_ = [("depthIntrinsic", _Intrinsic), ("rgbIntrinsic", _Intrinsic),
                ("depthDistortion", _Distortion), ("rgbDistortion", _Distortion),
                ("transform", _Transform), ("isMirrored", ct.c_bool)]


# 함수 이름: (반환형, [인자형...]) — 마지막 ob_error** 인자는 자동으로 붙음
_SIGS = {
    "ob_set_logger_severity": (None, [ct.c_int]),
    "ob_set_logger_to_console": (None, [ct.c_int]),
    "ob_set_logger_to_file": (None, [ct.c_int, ct.c_char_p]),
    "ob_create_context": (_P, []),
    "ob_delete_context": (None, [_P]),
    "ob_create_pipeline": (_P, []),
    "ob_delete_pipeline": (None, [_P]),
    "ob_pipeline_get_device": (_P, [_P]),
    "ob_delete_device": (None, [_P]),
    "ob_device_is_property_supported": (ct.c_bool, [_P, ct.c_int, ct.c_int]),
    "ob_device_set_bool_property": (None, [_P, ct.c_int, ct.c_bool]),
    "ob_device_get_bool_property": (ct.c_bool, [_P, ct.c_int]),
    "ob_create_config": (_P, []),
    "ob_delete_config": (None, [_P]),
    "ob_pipeline_get_stream_profile_list": (_P, [_P, ct.c_int]),
    "ob_stream_profile_list_get_profile": (_P, [_P, ct.c_int]),
    "ob_delete_stream_profile_list": (None, [_P]),
    "ob_delete_stream_profile": (None, [_P]),
    "ob_video_stream_profile_width": (_U32, [_P]),
    "ob_video_stream_profile_height": (_U32, [_P]),
    "ob_video_stream_profile_fps": (_U32, [_P]),
    "ob_config_enable_stream": (None, [_P, _P]),
    "ob_pipeline_start_with_config": (None, [_P, _P]),
    "ob_pipeline_stop": (None, [_P]),
    "ob_pipeline_get_camera_param": (_CameraParam, [_P]),
    "ob_pipeline_wait_for_frameset": (_P, [_P, _U32]),
    "ob_frameset_depth_frame": (_P, [_P]),
    "ob_frame_data": (_P, [_P]),
    "ob_frame_data_size": (_U32, [_P]),
    "ob_video_frame_width": (_U32, [_P]),
    "ob_video_frame_height": (_U32, [_P]),
    "ob_depth_frame_get_value_scale": (ct.c_float, [_P]),
    "ob_delete_frame": (None, [_P]),
}


class OrbbecError(RuntimeError):
    pass


class _Lib:
    _inst = None

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise OrbbecError(f"SDK 파일 없음: {path}")
        self.dll = ct.CDLL(path)
        d = self.dll
        d.ob_error_message.restype = ct.c_char_p
        d.ob_error_message.argtypes = [_P]
        d.ob_error_function.restype = ct.c_char_p
        d.ob_error_function.argtypes = [_P]
        d.ob_delete_error.argtypes = [_P]
        for name, (res, args) in _SIGS.items():
            f = getattr(d, name)
            f.restype = res
            f.argtypes = args + [_E]

    @classmethod
    def get(cls, path: str = DEFAULT_LIB) -> "_Lib":
        if cls._inst is None:
            cls._inst = cls(path)
        return cls._inst

    def __call__(self, name, *args):
        err = ct.c_void_p()
        r = getattr(self.dll, name)(*args, ct.byref(err))
        if err.value:
            fn = (self.dll.ob_error_function(err) or b"?").decode(errors="replace")
            msg = (self.dll.ob_error_message(err) or b"?").decode(errors="replace")
            self.dll.ob_delete_error(err)
            raise OrbbecError(f"{fn}: {msg}")
        return r


class OrbbecDepth:
    """뎁스 스트림을 백그라운드 스레드로 계속 받아서 최신 프레임만 보관."""

    def __init__(self, hw_align: bool = True, log_level: int = LOG_FATAL, lib_path: str = DEFAULT_LIB):
        self.lib = lib = _Lib.get(lib_path)
        lib("ob_set_logger_to_console", log_level)
        lib("ob_set_logger_to_file", LOG_OFF, b"")  # 실행 폴더에 Log/ 생기지 않게
        self.ctx = self.pipe = self.cfg = None
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._depth = None
        self._t = 0.0
        self.frames = 0
        try:
            self.ctx = lib("ob_create_context")
            self.pipe = lib("ob_create_pipeline")  # 연결된 Orbbec 장치가 없으면 여기서 예외
            self.hw_aligned = False
            dev = lib("ob_pipeline_get_device", self.pipe)
            try:
                # IR 레이저가 꺼져 있으면 뎁스가 전부 0 → 켜 둠 (근접 보호 LDP는 그대로 동작: 막히면 다시 꺼짐)
                try:
                    if lib("ob_device_is_property_supported", dev, OB_PROP_LASER_BOOL, OB_PERMISSION_READ_WRITE):
                        lib("ob_device_set_bool_property", dev, OB_PROP_LASER_BOOL, True)
                except OrbbecError:
                    pass
                if hw_align and lib("ob_device_is_property_supported", dev, OB_PROP_DEPTH_ALIGN_HARDWARE_BOOL,
                                    OB_PERMISSION_READ_WRITE):
                    lib("ob_device_set_bool_property", dev, OB_PROP_DEPTH_ALIGN_HARDWARE_BOOL, True)
                    self.hw_aligned = True
            finally:
                lib("ob_delete_device", dev)
            self.cfg = lib("ob_create_config")
            plist = lib("ob_pipeline_get_stream_profile_list", self.pipe, OB_SENSOR_DEPTH)
            try:
                prof = lib("ob_stream_profile_list_get_profile", plist, 0)  # 기본 프로필 (Gemini E: 640x360@30)
                self.profile = (lib("ob_video_stream_profile_width", prof),
                                lib("ob_video_stream_profile_height", prof),
                                lib("ob_video_stream_profile_fps", prof))
                lib("ob_config_enable_stream", self.cfg, prof)
                lib("ob_delete_stream_profile", prof)
            finally:
                lib("ob_delete_stream_profile_list", plist)
            lib("ob_pipeline_start_with_config", self.pipe, self.cfg)
            self._running = True
            p = lib("ob_pipeline_get_camera_param", self.pipe)
            ri = p.rgbIntrinsic
            # 컬러 카메라 내부 파라미터 (공장 캘리브레이션) — 크기 기반 거리 추정에도 사용
            self.color_intrinsic = (float(ri.fx), float(ri.fy), float(ri.cx), float(ri.cy),
                                    int(ri.width), int(ri.height)) if ri.width > 0 and ri.fx > 0 else None
        except Exception:
            self.close()
            raise
        self._thread = threading.Thread(target=self._loop, name="orbbec-depth", daemon=True)
        self._thread.start()

    @property
    def color_hfov_deg(self):
        if not self.color_intrinsic:
            return None
        fx, _, _, _, w, _ = self.color_intrinsic
        return math.degrees(2 * math.atan(w / 2 / fx))

    def ldp_triggered(self):
        """레이저 근접 보호(LDP) 작동 여부. True면 센서 앞이 아주 가까이 막혀서 레이저가 꺼짐 → 뎁스 전부 0.
        확인 불가면 None."""
        lib = self.lib
        try:
            dev = lib("ob_pipeline_get_device", self.pipe)
            try:
                if not lib("ob_device_is_property_supported", dev, OB_PROP_LDP_STATUS_BOOL, OB_PERMISSION_READ):
                    return None
                return bool(lib("ob_device_get_bool_property", dev, OB_PROP_LDP_STATUS_BOOL))
            finally:
                lib("ob_delete_device", dev)
        except OrbbecError:
            return None

    def _loop(self):
        lib = self.lib
        while self._running:
            try:
                fs = lib("ob_pipeline_wait_for_frameset", self.pipe, 200)
            except OrbbecError:
                time.sleep(0.05)
                continue
            if not fs:
                continue
            try:
                df = lib("ob_frameset_depth_frame", fs)
                if df:
                    try:
                        w, h = lib("ob_video_frame_width", df), lib("ob_video_frame_height", df)
                        n = lib("ob_frame_data_size", df)
                        ptr = lib("ob_frame_data", df)
                        scale = lib("ob_depth_frame_get_value_scale", df)
                        if ptr and n >= w * h * 2:
                            d = np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(ct.c_uint16)), shape=(h, w)).copy()
                            if scale > 0 and abs(scale - 1.0) > 1e-6:
                                d = np.clip(d.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
                            with self._lock:
                                self._depth, self._t = d, time.time()
                                self.frames += 1
                    finally:
                        lib("ob_delete_frame", df)
            finally:
                lib("ob_delete_frame", fs)

    def latest(self, max_age_s: float = 0.5):
        """가장 최근 뎁스(mm, uint16). 너무 오래됐거나 아직 없으면 None."""
        with self._lock:
            if self._depth is None or time.time() - self._t > max_age_s:
                return None
            return self._depth

    def close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        lib = self.lib
        if self.pipe is not None:
            try:
                lib("ob_pipeline_stop", self.pipe)
            except OrbbecError:
                pass
        for name, attr in (("ob_delete_config", "cfg"), ("ob_delete_pipeline", "pipe"), ("ob_delete_context", "ctx")):
            h = getattr(self, attr, None)
            if h:
                try:
                    lib(name, h)
                except OrbbecError:
                    pass
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    # 단독 테스트: python orbbec_depth.py → 5초간 뎁스 받아서 통계 출력
    with OrbbecDepth() as cam:
        print(f"뎁스 프로필 {cam.profile}, 하드웨어 정렬={cam.hw_aligned}, 컬러 HFOV={cam.color_hfov_deg}")
        time.sleep(5)
        d = cam.latest()
        print(f"5초간 {cam.frames}프레임 ({cam.frames / 5:.1f} fps)")
        if d is not None:
            v = d[d > 0]
            print(f"크기 {d.shape[1]}x{d.shape[0]}, 유효 {v.size / d.size * 100:.0f}%, "
                  f"중앙 {d[d.shape[0] // 2, d.shape[1] // 2]} mm, 중앙값 {np.median(v):.0f} mm")
