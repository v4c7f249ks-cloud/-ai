"""Orbbec Gemini E 뎁스 센서 모듈 (Orbbec SDK v1, ctypes).

왜 이렇게 했나:
- Gemini E는 OpenNI 프로토콜(펌웨어 v1.x) 장치라 SDK v2(pyorbbecsdk2)는 인식 못 하고 SDK v1만 지원.
- 공식 v1 파이썬 패키지는 Intel Mac용 모듈이 깨져 있어서, SDK 본체(orbbec_sdk/libOrbbecSDK.1.10.dylib)의
  C API를 ctypes로 직접 호출.
- macOS에서는 컬러 카메라를 OS가 점유해서 SDK로 못 엶 → 컬러는 OpenCV(카메라 번호 1)로 받고,
  뎁스만 여기서 받음. 하드웨어 D2C를 켜서 뎁스를 컬러 카메라 시점에 맞춰 정렬해서 출력.

    from orbbec_depth import OrbbecDepth
    with OrbbecDepth() as cam:
        depth_mm = cam.latest()      # uint16 (360, 640), 단위 mm, 0 = 측정 불가 / 오래됐거나 아직 없으면 None
        depth_mm, age_s = cam.latest_with_age(0.1)   # stale이어도 마지막 프레임 이후 경과 초는 돌려줌
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_LIB = os.path.join(_HERE, "orbbec_sdk", "libOrbbecSDK.1.10.dylib")
DEFAULT_LIB = (_LOCAL_LIB if os.path.exists(_LOCAL_LIB)
               else os.path.join(os.path.dirname(_HERE), "orbbec_sdk", "libOrbbecSDK.1.10.dylib"))
DEFAULT_MAX_AGE_S = 0.5  # config를 import하지 않음(단독 실행 유지) → 호출 쪽(run.py)이 config 값을 넘김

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
        self._closed = False
        self._started = False   # 파이프라인이 시작된 상태 (ob_pipeline_stop 호출 시 False로 되돌림)
        self._thread = None
        self._lock = threading.Lock()      # 뎁스 데이터 보호
        self._api_lock = threading.Lock()  # SDK 핸들 보호 (close와 ldp_triggered가 동시에 접근하지 않게)
        self.last_error: str | None = None
        self._depth = None
        self._t = 0.0  # time.monotonic() 기준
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
            self._started = True
            self._running = True
            p = lib("ob_pipeline_get_camera_param", self.pipe)
            ri = p.rgbIntrinsic
            # 컬러 카메라 내부 파라미터 (공장 캘리브레이션) — 크기 기반 거리 추정에도 사용
            self.color_intrinsic = (float(ri.fx), float(ri.fy), float(ri.cx), float(ri.cy),
                                    int(ri.width), int(ri.height)) if ri.width > 0 and ri.fx > 0 else None
            t = threading.Thread(target=self._loop, name="orbbec-depth", daemon=True)
            t.start()
            self._thread = t
        except Exception:
            self.close()
            raise

    @property
    def color_hfov_deg(self):
        if not self.color_intrinsic:
            return None
        fx, _, _, _, w, _ = self.color_intrinsic
        return math.degrees(2 * math.atan(w / 2 / fx))

    def is_alive(self) -> bool:
        """수신 스레드가 살아 있는지. 예외로 죽었으면 False (원인은 last_error)."""
        return self._running and self._thread is not None and self._thread.is_alive()

    def ldp_triggered(self):
        """레이저 근접 보호(LDP) 작동 여부. True면 센서 앞이 아주 가까이 막혀서 레이저가 꺼짐 → 뎁스 전부 0.
        확인 불가(닫힘 포함)면 None."""
        with self._api_lock:
            if self._closed or not self._running or self.pipe is None:
                return None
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
        try:
            self._receive()
        except Exception as e:  # 예기치 못한 오류: 스레드가 조용히 죽지 않게 원인을 남김
            self.last_error = f"{type(e).__name__}: {e}"
        finally:
            self._running = False

    def _receive(self):
        lib = self.lib
        while self._running:
            try:
                fs = lib("ob_pipeline_wait_for_frameset", self.pipe, 200)
            except OrbbecError as e:
                self.last_error = str(e)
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
                        if w > 0 and h > 0 and ptr and n >= w * h * 2:
                            d = np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(ct.c_uint16)), shape=(h, w)).copy()
                            if scale > 0 and abs(scale - 1.0) > 1e-6:
                                d = np.clip(d.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
                            with self._lock:
                                self._depth, self._t = d, time.monotonic()
                                self.frames += 1
                    finally:
                        lib("ob_delete_frame", df)
            finally:
                lib("ob_delete_frame", fs)

    def latest_with_age(self, max_age_s: float | None = DEFAULT_MAX_AGE_S) -> tuple[np.ndarray | None, float | None]:
        """(뎁스 또는 None, 마지막 프레임 이후 경과 초 또는 None).
        stale이어도 age는 돌려줌. max_age_s=None이면 stale 필터 없음. 반환 배열은 공유되니 수정 금지."""
        with self._lock:
            if self._depth is None:
                return None, None
            age = time.monotonic() - self._t
            if max_age_s is not None and age > max_age_s:
                return None, age
            return self._depth, age

    def latest(self, max_age_s: float = DEFAULT_MAX_AGE_S):
        """가장 최근 뎁스(mm, uint16). 너무 오래됐거나 아직 없으면 None."""
        return self.latest_with_age(max_age_s)[0]

    def _stop_pipeline(self):
        """파이프라인 중지 (_api_lock을 쥔 채 호출). 한 번만."""
        pipe = getattr(self, "pipe", None)
        if getattr(self, "_started", False) and pipe is not None:
            self._started = False
            try:
                self.lib("ob_pipeline_stop", pipe)
            except OrbbecError:
                pass

    def close(self):
        """멱등. 스레드 종료를 확인한 뒤에만 SDK 핸들을 해제 (해제된 핸들 접근 → segfault 방지)."""
        with self._api_lock:
            if self._closed:
                return
            self._closed = True
            self._running = False
            t = getattr(self, "_thread", None)
        # _api_lock을 쥔 채 join하면 안 됨 (스레드/ldp_triggered와 교착)
        if t is not None and t.ident is not None and t is not threading.current_thread():
            t.join(2.0)
            if t.is_alive():  # wait_for_frameset에서 막혀 있을 수 있음 → 중지로 풀어 보고 한 번 더 대기
                with self._api_lock:
                    self._stop_pipeline()
                t.join(1.0)
        with self._api_lock:
            if t is not None and t.is_alive():
                self.last_error = "뎁스 스레드가 종료되지 않아 SDK 핸들을 해제하지 않음(의도적 누수)"
                return
            self._stop_pipeline()
            for name, attr in (("ob_delete_config", "cfg"), ("ob_delete_pipeline", "pipe"),
                               ("ob_delete_context", "ctx")):
                h = getattr(self, attr, None)
                if h:
                    try:
                        self.lib(name, h)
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
