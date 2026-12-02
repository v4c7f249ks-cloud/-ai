"""카메라 실행 스크립트.

python run.py                       # 웹캠
python run.py --source road.mp4     # 영상 파일로 테스트
python run.py --weights best.pt     # 파인튜닝 모델
python run.py --no-show --json      # 화면 없이 결과만 출력 (차량 탑재용)
python run.py --no-depth            # Orbbec 뎁스 끄고 크기 기반 거리 추정만 사용
q / ESC 키(한글 입력 상태의 'ㅂ' 포함), 창 닫기, SIGINT/SIGTERM 1회: 정상 종료

뎁스: config.USE_DEPTH=True 이고 카메라 번호가 ORBBEC_COLOR_INDEX 일 때 Orbbec 뎁스로 거리 실측.
      장치가 없거나 뎁스가 안 나오면 자동으로 크기 기반 추정으로 대체 (상태 메시지는 stderr).

종료 코드:
    0    영상 EOF, 종료 키/창 닫기, SIGINT·SIGTERM 1회, stdout 소비자 종료(BrokenPipe)
    1    시작 실패 (소스 열기, 가중치 없음, 저장 경로/writer 실패, 영상 0프레임)
    2    인자 오류 (argparse, 예: --source -1)
    3    실시간 소스가 끝내 복구되지 않음 / read가 멈춰 watchdog이 강제 종료
    130  SIGINT 두 번째 (정리는 수행)

--json 출력 (stdout 전용, 한 줄에 객체 하나, 매 줄 flush). 모든 줄에 "type"이 있으므로 소비자는 type으로 분기할 것:
    {"type": "frame", "timestamp", "fps", "danger", "depth", "detections": [...],
     "unknown_front": bool, "frame_size": [w, h], "capture_ts": float|null, "depth_age_ms": float|null}
    {"type": "status", "timestamp": float,
     "state": "source_lost|reconnecting|source_recovered|source_failed|source_stalled|depth_disabled",
     "source": str|null, "outage_ms": float|null, "attempt": int|null, "detail": str|null}  (키는 항상 존재, 해당 없으면 null)
    detections[].level: "safe" | "warn" | "danger" | "unknown"(정면인데 거리 모름. danger는 아님)

--save: 결과 영상 저장 시 config.SAVE_TIMESTAMPS=True이면 프레임별 실제 시각을
        <파일명>.timestamps.csv(frame_idx,capture_ts,elapsed_s)로 함께 저장.

한계: 시그널은 블록된 cap.read()가 돌아온 뒤에 처리됨 (그동안은 watchdog이 status만 출력).
      http(s)는 원격 파일일 수도 있지만 실시간 소스로 취급(끊기면 재연결 시도).
"""
from __future__ import annotations

import os
import sys

# VS Code 등에서 다른 파이썬으로 실행돼도 프로젝트 venv 파이썬으로 다시 실행
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
_LOCAL_VENV = os.path.join(_HERE, "venv")
_VENV = _LOCAL_VENV if os.path.isfile(os.path.join(_LOCAL_VENV, "bin", "python")) else os.path.join(_PARENT, "venv")
_VENV_PY = os.path.join(_VENV, "bin", "python")


def _in_venv() -> bool:
    # 경로 문자열 비교 금지: 한글 폴더명("c사용")은 디스크엔 NFD, VS Code가 넘기는 경로는 NFC라
    # 글자는 같아도 문자열이 달라짐 → 매번 "다르다"로 판정돼 execv 무한 반복(창 안 뜨고 CPU만 먹음)
    try:
        return os.path.samefile(sys.prefix, _VENV)
    except OSError:
        return False


def _maybe_reexec_into_venv() -> None:
    # 재실행된 자식: 플래그만 지우고 끝 (루프 방지 + 손자 프로세스에 상속 안 됨)
    if os.environ.pop("CAMERA_AI_REEXEC", None):
        return
    if not (os.path.isfile(_VENV_PY) and os.access(_VENV_PY, os.X_OK)):
        return
    if _in_venv():
        return
    if sys.gettrace() is not None or "debugpy" in sys.modules or "pydevd" in sys.modules:
        print("[Run] 디버거 감지 → venv 재실행 생략", file=sys.stderr)  # execv하면 디버거가 끊김
        return
    os.environ["CAMERA_AI_REEXEC"] = "1"  # 판정이 또 틀려도 재실행은 딱 한 번만
    try:
        os.execv(_VENV_PY, [_VENV_PY, "-u", os.path.abspath(__file__)] + sys.argv[1:])
    except OSError as e:
        os.environ.pop("CAMERA_AI_REEXEC", None)
        print(f"[Run] venv 재실행 실패({e}) → 현재 파이썬으로 계속", file=sys.stderr)


if __name__ == "__main__":
    _maybe_reexec_into_venv()

import argparse
import json
import math
import re
import signal
import threading
import time
import types

import cv2
import numpy as np

import config as C

EXIT_OK, EXIT_STARTUP, EXIT_SOURCE_LOST, EXIT_FORCED = 0, 1, 3, 130
DEPTH_GRACE_S = 3.0  # 유효한 뎁스가 이 시간 넘게 안 들어오면 원인 안내
WINDOW = "camera_ai"
NETWORK_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://", "srt://")
QUIT_KEYS = frozenset({ord("q"), ord("Q"), 27, 0x3142})  # 0x3142 = 한글 입력 상태의 'ㅂ'


def log(msg):
    # 상태 메시지는 stderr로 → --json 출력(stdout)에 섞이지 않게
    print(msg, file=sys.stderr, flush=True)


def _safe(name, fn):
    """정리 단계 하나가 실패해도 나머지는 계속 진행."""
    try:
        fn()
    except Exception as e:
        log(f"[Run] {name} 정리 실패: {e}")


# ---------------------------------------------------------------- 인자 / 소스 / 가중치

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=C.CAMERA_SOURCE)
    ap.add_argument("--weights", default=C.WEIGHTS)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--json", action="store_true", help="프레임별 결과를 JSON으로 출력")
    ap.add_argument("--save", default=None, help="결과 영상 저장 경로 (예: out.mp4)")
    ap.add_argument("--no-depth", action="store_true", help="Orbbec 뎁스 사용 안 함")
    return ap


def parse_args(argv: list[str] | None = None):
    return build_parser().parse_args(argv)


def parse_source(v) -> int | str:
    """카메라 번호(int) 또는 경로/URL(str). 음수 번호와 빈 값은 ValueError."""
    if isinstance(v, bool):  # True/False는 int의 하위 타입이지만 카메라 번호가 아님
        raise ValueError("bool은 카메라 번호가 아님")
    if isinstance(v, int):
        if v < 0:
            raise ValueError("음수 카메라 번호")
        return v
    t = str(v).strip()
    if not t:
        raise ValueError("--source가 비어 있음")
    if t.isascii() and t.isdigit():  # '١' 같은 비ASCII 숫자는 파일 이름으로 취급
        return int(t)
    if re.fullmatch(r"-[0-9]+", t):  # ASCII 숫자만 (위와 대칭)
        raise ValueError("음수 카메라 번호")
    return t


def is_network_source(src) -> bool:
    return isinstance(src, str) and src.lower().startswith(NETWORK_PREFIXES)


def is_live_source(src) -> bool:
    """끊기면 재연결할 소스: 카메라 번호, 네트워크 스트림, /dev/video*."""
    return isinstance(src, int) or is_network_source(src) or str(src).startswith("/dev/video")


def resolve_weights(w: str) -> str:
    """가중치 경로 확인 (모델 로드 전에 빠르게 실패). 검색: 절대경로 → cwd → 현재 폴더 → 상위 저장소 폴더 → (허용 시) 이름 그대로."""
    if os.path.isabs(w):
        if os.path.isfile(w):
            return w
        raise SystemExit(f"가중치 파일 없음: {w}")
    if os.path.isfile(w):
        return os.path.abspath(w)
    cand = os.path.join(_HERE, w)
    if os.path.isfile(cand):
        return cand
    parent_cand = os.path.join(_PARENT, w)
    if os.path.isfile(parent_cand):
        return parent_cand
    if os.path.isdir(w) or os.path.isdir(cand) or os.path.isdir(parent_cand):  # 폴더는 가중치 파일이 아님 (다운로드 허용이어도 빠르게 실패)
        raise SystemExit(f"가중치 경로가 폴더임 (파일이어야 함): {w}")
    searched = f"{os.path.abspath(w)}, {cand}, {parent_cand}"
    is_url = "://" in w
    if is_url or os.path.dirname(w):
        raise SystemExit(f"가중치 파일 없음: {w} (검색: {searched})")
    if C.ALLOW_WEIGHTS_DOWNLOAD:
        return w  # ultralytics가 cwd로 다운로드
    raise SystemExit(f"가중치 파일 없음: {w} (검색: {searched})\n"
                     "→ 자동 다운로드는 config.ALLOW_WEIGHTS_DOWNLOAD=True로 허용 가능")


def safe_fps(raw) -> float:
    """CAP_PROP_FPS가 nan/0/inf/비정상이면 기본값."""
    try:
        fps = float(raw)
    except (TypeError, ValueError):
        return C.VIDEO_FPS_FALLBACK
    lo, hi = C.VIDEO_FPS_RANGE
    return fps if math.isfinite(fps) and lo <= fps <= hi else C.VIDEO_FPS_FALLBACK


def aspect_match(a_wh, b_wh, tol=None) -> bool:
    """(width, height) 두 쌍의 가로세로 비율이 상대 오차 tol 이내인지. (perception._aspect_ok와 같은 식)"""
    (aw, ah), (bw, bh) = a_wh, b_wh
    if min(aw, ah, bw, bh) <= 0:
        return False
    tol = C.DEPTH_ASPECT_TOL if tol is None else tol
    return abs(aw / ah - bw / bh) / (bw / bh) <= tol


# ---------------------------------------------------------------- 입력 / 종료 처리

def is_quit_key(code: int) -> bool:
    """waitKeyEx 값 판정. GTK는 수정키 상태를 <<16에 싣기 때문에 하위 16비트만 비교
    (ㅑ 0x3151, ←  0xFF51, Cocoa 화살표 0xF70x는 일치하지 않음)."""
    return code != -1 and (code & 0xFFFF) in QUIT_KEYS


class WindowCloseDetector:
    """창의 X 버튼 감지. 보인다(>=1)는 걸 한 번 확인한 뒤에만 닫힘으로 판정
    (계속 -1을 돌려주는 백엔드에서는 감지하지 않음 → 키로 종료)."""

    def __init__(self, name: str):
        self.name = name
        self._seen = False

    def closed(self) -> bool:
        try:
            v = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return self._seen
        if v >= 1:
            self._seen = True
            return False
        return self._seen


class StopFlag:
    """SIGINT/SIGTERM 첫 번째는 플래그만 세워 정상 종료, 두 번째 SIGINT/SIGTERM은 KeyboardInterrupt."""
    SIGNALS = (signal.SIGINT, signal.SIGTERM)

    def __init__(self):
        self.requested = False
        self.signum: int | None = None
        self._prev: dict = {}

    def _handle(self, signum, _frame):
        if self.requested:
            signal.signal(signum, signal.SIG_DFL)
            raise KeyboardInterrupt
        self.requested, self.signum = True, signum

    def install(self) -> None:
        for sig in self.SIGNALS:
            self._prev[sig] = signal.signal(sig, self._handle)

    def begin_cleanup(self) -> None:
        """정리(finally) 도중 추가 시그널로 남은 리소스 해제가 끊기지 않게 차단."""
        for sig in self.SIGNALS:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass

    def restore(self) -> None:
        for sig, h in self._prev.items():
            try:
                signal.signal(sig, h if h is not None else signal.SIG_DFL)
            except (ValueError, OSError):
                pass
        self._prev.clear()


# ---------------------------------------------------------------- JSON 출력

class JsonOut:
    """stdout(JSON 전용) 한 줄씩 쓰기. 소비자가 끊기면 broken=True."""

    def __init__(self, stream):
        self.stream = stream
        self.broken = False
        self._lock = threading.Lock()  # watchdog 스레드와 메인 스레드가 같이 씀

    def emit(self, obj) -> bool:
        with self._lock:
            if self.broken:
                return False
            try:
                self.stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
                self.stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                self.broken = True
                return False
            return True

    def close(self) -> None:
        with self._lock:
            self.broken = True
            try:
                self.stream.flush()
                self.stream.close()
            except Exception:
                pass


def isolate_stdout_for_json() -> JsonOut:
    """fd 1(진짜 stdout)을 JSON 전용으로 떼어내고 나머지 출력(ultralytics 로그 등)은 stderr로.
    ultralytics 로그 핸들러는 import 시점의 sys.stdout 객체를 붙잡으므로 sys.stdout 교체만으로는 부족 → fd 수준 dup2."""
    sys.stdout.flush()
    fd: int | None = None
    try:
        fd = os.dup(1)
        os.dup2(2, 1)
    except OSError:  # fd 조작 불가 → Python 수준 리디렉트로 대체
        if fd is not None:  # dup은 됐는데 dup2가 실패한 경우 fd 누수 방지
            try:
                os.close(fd)
            except OSError:
                pass
        import logging
        stream = sys.stdout
        sys.stdout = sys.stderr
        for h in logging.getLogger("ultralytics").handlers:
            if isinstance(h, logging.StreamHandler) and h.stream is stream:
                h.setStream(sys.stderr)
        return JsonOut(stream)
    stream = os.fdopen(fd, "w", buffering=1, encoding="utf-8", errors="replace")  # LANG=C여도 utf-8
    sys.stdout = sys.stderr
    return JsonOut(stream)


def emit_status(out: JsonOut | None, state: str, **fields) -> None:
    if out is None:
        return
    obj = {"type": "status", "timestamp": time.time(), "state": state,
           "source": None, "outage_ms": None, "attempt": None, "detail": None}  # 스키마의 키는 항상 출력
    obj.update(fields)
    out.emit(obj)


# ---------------------------------------------------------------- 캡처 / 재연결

def open_capture(src) -> cv2.VideoCapture:
    if isinstance(src, int):
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, C.CAPTURE_BUFFER_SIZE)
    elif is_network_source(src):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, C.NET_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, C.NET_TIMEOUT_MS])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, C.CAPTURE_BUFFER_SIZE)
    else:
        cap = cv2.VideoCapture(src)  # 파일: 버퍼 설정 안 함
    return cap


def read_frame(cap) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        return None
    return frame


class ReadWatchdog(threading.Thread):
    """read/open이 오래 블록되면 status를 내보내고, 너무 길면 프로세스를 강제 종료.
    시그널 핸들러는 블록된 cap.read() 동안 실행되지 않으므로 별도 스레드가 필요.
    cap/writer는 건드리지 않음(스레드 안전하지 않음)."""

    def __init__(self, out, src_label: str, heartbeat_s: float, hard_exit_s: float | None,
                 startup_exit_s: float | None = None):
        super().__init__(name="read-watchdog", daemon=True)
        self.out, self.src_label = out, src_label
        self.heartbeat_s, self.hard_exit_s = heartbeat_s, hard_exit_s
        self.startup_exit_s = startup_exit_s
        self._since: float | None = None   # enter() 시각 (대입은 원자적)
        self._armed = False
        self._stop_evt = threading.Event()

    def enter(self) -> None:
        self._since = time.monotonic()

    def leave(self) -> None:
        self._since = None

    def arm(self) -> None:
        """첫 프레임을 받은 뒤 호출 (카메라 워밍업을 멈춤으로 오탐하지 않게)."""
        self._armed = True

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        last_beat = -math.inf  # monotonic 기준점과 무관하게 첫 heartbeat이 바로 나가도록
        while not self._stop_evt.wait(0.25):
            since = self._since
            if since is None:
                last_beat = -math.inf
                continue
            now = time.monotonic()
            stalled = now - since
            if not self._armed:
                if self.startup_exit_s is not None and stalled > self.startup_exit_s:
                    log(f"[Run] 첫 프레임 수신이 {stalled:.0f}초째 응답 없음 → 강제 종료")
                    emit_status(self.out, "source_failed", source=self.src_label,
                                outage_ms=round(stalled * 1000, 1),
                                detail="첫 프레임 read 블록으로 watchdog 강제 종료")
                    os._exit(EXIT_SOURCE_LOST)
                continue
            if self.hard_exit_s is not None and stalled > self.hard_exit_s:
                log(f"[Run] 소스 read가 {stalled:.0f}초째 응답 없음 → 강제 종료 (저장 중인 영상이 잘릴 수 있음)")
                emit_status(self.out, "source_failed", source=self.src_label,
                            outage_ms=round(stalled * 1000, 1), detail="read 블록으로 watchdog 강제 종료")
                os._exit(EXIT_SOURCE_LOST)
            if stalled >= self.heartbeat_s and now - last_beat >= self.heartbeat_s:
                last_beat = now
                emit_status(self.out, "source_stalled", source=self.src_label,
                            outage_ms=round(stalled * 1000, 1))


def reconnect(src, cap, stop: StopFlag, out, wd):
    """끊긴 실시간 소스 복구. (cap, 첫 프레임) 반환. 시간 초과/stop이면 (None, None).
    cap의 소유권은 호출하는 순간 reconnect로 넘어옴: 어떤 종료 경로(실패/시간 초과/stop/예외/2번째 SIGINT)에서도
    열려 있는 cap은 여기서 해제하고, 성공했을 때만 열린 cap을 돌려줌 (호출자는 호출 전에 자기 쪽 참조를 비울 것)."""
    label = str(src)
    lost = time.monotonic()
    log(f"[Run] 소스 끊김: {label} → 재연결 시도")
    emit_status(out, "source_lost", source=label)
    try:
        for _ in range(C.LIVE_REREAD_TRIES):  # 일시적 실패는 같은 cap으로 다시 읽어 봄
            if stop.requested or (out is not None and out.broken):
                _safe("cap.release", cap.release)
                cap = None
                return None, None
            time.sleep(0.05)
            if stop.requested or (out is not None and out.broken):
                _safe("cap.release", cap.release)
                cap = None
                return None, None
            if wd:
                wd.enter()
            try:
                f = read_frame(cap)
            finally:
                if wd:
                    wd.leave()
            if f is not None:
                outage = time.monotonic() - lost
                log(f"[Run] 소스 복구 (재읽기, {outage:.1f}초)")
                emit_status(out, "source_recovered", source=label, outage_ms=round(outage * 1000, 1), attempt=0)
                return cap, f
        _safe("cap.release", cap.release)  # 재읽기 실패 → 대기/sleep 동안 죽은 cap을 쥐고 있지 않음
        cap = None

        delay, attempt, last_beat = C.LIVE_RETRY_BASE_S, 0, -math.inf
        while not stop.requested and not (out is not None and out.broken):
            outage = time.monotonic() - lost
            if outage > C.LIVE_LOST_TIMEOUT_S:
                if cap is not None:
                    _safe("cap.release", cap.release)
                    cap = None
                log(f"[Run] 소스가 {outage:.0f}초 안에 복구되지 않음 → 종료")
                emit_status(out, "source_failed", source=label, outage_ms=round(outage * 1000, 1), attempt=attempt)
                return None, None
            end = time.monotonic() + delay
            while not stop.requested and time.monotonic() < end:  # 0.1초 단위로 stop 확인
                time.sleep(min(0.1, max(0.0, end - time.monotonic())))
            if stop.requested:
                break
            attempt += 1
            if cap is not None:  # AVFoundation은 장치를 독점 → 먼저 해제
                _safe("cap.release", cap.release)
                cap = None
            if wd:
                wd.enter()
            try:
                cap = open_capture(src)  # 이 시점부터 cap은 우리 소유 → 예외/실패 시 아래에서 해제
                f = read_frame(cap) if cap.isOpened() else None
            finally:
                if wd:
                    wd.leave()
            outage = time.monotonic() - lost
            if f is not None:
                log(f"[Run] 소스 복구 ({attempt}번째 시도, {outage:.1f}초)")
                emit_status(out, "source_recovered", source=label, outage_ms=round(outage * 1000, 1), attempt=attempt)
                return cap, f
            _safe("cap.release", cap.release)  # 열기/읽기 실패한 cap은 즉시 해제
            cap = None
            now = time.monotonic()
            if now - last_beat >= C.STATUS_HEARTBEAT_S:
                last_beat = now
                emit_status(out, "reconnecting", source=label, outage_ms=round(outage * 1000, 1), attempt=attempt)
            delay = min(delay * 2, C.LIVE_RETRY_MAX_DELAY_S)
        return None, None  # stop 요청
    except BaseException:  # KeyboardInterrupt(2번째 SIGINT) 포함: 쥐고 있는 cap 누수 방지
        if cap is not None:
            _safe("cap.release", cap.release)
        raise


# ---------------------------------------------------------------- 뎁스

def open_depth(src, perception, cap, no_depth: bool):
    """Orbbec 뎁스 시작. 조건이 안 맞거나 실패하면 None → 크기 기반 거리 추정. 건너뛴 사유는 항상 log."""
    if no_depth:
        log("[Depth] --no-depth → 뎁스 미사용, 크기 기반 추정")
        return None
    if not C.USE_DEPTH:
        log("[Depth] config.USE_DEPTH=False → 뎁스 미사용, 크기 기반 추정")
        return None
    if not isinstance(src, int) or src != C.ORBBEC_COLOR_INDEX:
        log(f"[Depth] --source {src!r} ≠ ORBBEC_COLOR_INDEX={C.ORBBEC_COLOR_INDEX} → 뎁스 미사용, 크기 기반 추정")
        return None
    try:
        from orbbec_depth import OrbbecDepth
        cam = OrbbecDepth()
    except Exception as e:  # 장치 없음 / SDK 로드 실패 등
        log(f"[Depth] Orbbec 뎁스 시작 실패 → 크기 기반 거리 추정 사용 ({e})")
        return None
    try:
        dw, dh, fps = cam.profile
        log(f"[Depth] Orbbec 뎁스 {dw}x{dh}@{fps}fps, 하드웨어 정렬={'ON' if cam.hw_aligned else 'OFF'}")
        if not cam.hw_aligned:
            log("[Depth] 경고: 하드웨어 정렬(D2C) 미지원 → 뎁스와 컬러 시점이 어긋나 거리 오차가 생길 수 있음")
        cw, ch = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if cw > 0 and ch > 0 and not aspect_match((cw, ch), (dw, dh)):
            log(f"[Depth] 컬러 {cw}x{ch}와 뎁스 {dw}x{dh}의 비율이 달라 거리 측정 위치가 어긋남 → 뎁스 미사용"
                " (config.py FRAME_WIDTH/HEIGHT를 16:9로 맞출 것)")
            cam.close()
            return None
        if cam.color_intrinsic:  # 공장 캘리브레이션 초점거리 → 크기 기반 추정도 더 정확해짐
            fx, fy, _, _, iw, ih = cam.color_intrinsic
            if cw > 0 and ch > 0 and aspect_match((cw, ch), (iw, ih)):
                perception.set_color_intrinsic(fx, iw, fy=fy, height=ih)
            else:
                log("[Depth] 컬러 해상도 비율이 내부 파라미터와 달라 공장 초점거리 미적용 (HFOV 값 사용)")
        return cam
    except BaseException as e:
        _safe("cam.close", cam.close)
        if not isinstance(e, Exception):
            raise
        log(f"[Depth] 뎁스 초기화 실패 → 크기 기반 거리 추정 사용 ({e})")
        return None


def depth_warning(cam, reason: str, age_s: float | None) -> str:
    if reason == "no_frame":
        if age_s is None:
            msg = "[Depth] 뎁스 프레임 수신 없음"
        else:
            msg = f"[Depth] {age_s * 1000:.0f}ms째 새 뎁스 프레임 없음(USB/스트림 끊김)"
        if cam.last_error:
            msg += f" ({cam.last_error})"
        return msg + " → 크기 기반 추정 사용"
    if cam.ldp_triggered():  # 경고할 때만 호출 (매 프레임 SDK 호출 금지)
        return ("[Depth] 뎁스 값이 전부 0: 레이저 근접 보호(LDP)가 작동해서 IR 레이저가 꺼져 있음\n"
                "        → 센서 앞면 보호필름/가림막, 렌즈 바로 앞 물체를 치우고 다시 실행. 지금은 크기 기반 추정 사용")
    return (f"[Depth] 유효한 뎁스(유효 픽셀 < {C.DEPTH_MIN_VALID_PX})가 {DEPTH_GRACE_S:.0f}초 넘게 없음 → 크기 기반 추정 사용 "
            f"(측정 범위 {C.DEPTH_MIN_MM / 1000}~{C.DEPTH_MAX_MM / 1000}m 밖이거나 센서가 가려짐)")


class DepthSupervisor:
    """뎁스 품질 검사(stale / 스레드 사망 / 비율 불일치 / 유효 픽셀)와 경고. cam이 None이면 항상 (None, None)."""

    def __init__(self, cam, perception, out, src_label: str | None = None):
        self.cam, self.perception, self.out = cam, perception, out
        self.src_label = src_label
        self._ok_t = time.monotonic()      # 마지막으로 유효한 뎁스를 받은 시각
        self._warned: str | None = None    # 마지막으로 경고한 사유 (사유가 바뀔 때만 다시 경고)
        self._pair = None                  # 마지막으로 확인한 (프레임 shape, 뎁스 shape)

    def get(self, frame: np.ndarray):
        """(뎁스 또는 None, 뎁스 나이 ms 또는 None)."""
        cam = self.cam
        if cam is None:
            return None, None
        if not cam.is_alive():
            self.disable(f"뎁스 스레드 종료: {cam.last_error}")
            return None, None
        d, age = cam.latest_with_age(C.DEPTH_MAX_AGE_S)
        if d is None:
            reason = "no_frame"
        else:
            pair = (frame.shape[:2], d.shape[:2])
            if pair != self._pair:  # 해상도가 바뀐 경우(재연결 등)에만 다시 확인
                (fh, fw), (dh, dw) = pair
                if not aspect_match((fw, fh), (dw, dh)):
                    self.disable(f"컬러 {fw}x{fh}와 뎁스 {dw}x{dh}의 비율 불일치", clear_intrinsic=True)
                    return None, None
                self._pair = pair
            valid = np.count_nonzero((d >= C.DEPTH_MIN_MM) & (d <= C.DEPTH_MAX_MM))
            if valid >= C.DEPTH_MIN_VALID_PX:
                if self._warned:
                    log("[Depth] 복구: 유효한 뎁스 수신 재개")
                self._ok_t, self._warned = time.monotonic(), None
                return d, round(age * 1000, 1)
            reason = "no_valid"
        if time.monotonic() - self._ok_t > DEPTH_GRACE_S and self._warned != reason:
            self._warned = reason
            log(depth_warning(cam, reason, age))
        return None, None

    def disable(self, reason: str, clear_intrinsic: bool = False) -> None:
        """실행 중에는 영구 비활성 → 크기 기반 추정으로 계속."""
        log(f"[Depth] 뎁스 비활성: {reason} → 크기 기반 추정 사용")
        emit_status(self.out, "depth_disabled", source=self.src_label, detail=reason)
        if self.cam is not None:
            _safe("depth", self.cam.close)
            self.cam = None
        if clear_intrinsic:
            self.perception.clear_color_intrinsic()

    def close(self) -> None:
        if self.cam is not None:
            _safe("depth", self.cam.close)
            self.cam = None


def timestamp_sidecar_path(video_path: str) -> str:
    """--save 영상과 함께 남기는 프레임별 실제 시각 CSV 경로."""
    return os.path.splitext(video_path)[0] + ".timestamps.csv"


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        src = parse_source(args.source)
    except ValueError as e:
        ap.error(f"--source: {e}")  # exit 2
    weights = resolve_weights(args.weights)  # 모델 로드 전에 빠르게 실패
    if args.save:
        save_dir = os.path.dirname(os.path.abspath(args.save))
        if not os.path.isdir(save_dir):
            raise SystemExit(f"저장 경로의 폴더가 없음: {save_dir}")
    if isinstance(src, str) and not is_network_source(src) and not os.path.exists(src):
        raise SystemExit(f"영상 파일 없음: {src}")

    out = isolate_stdout_for_json() if args.json else None
    stop = StopFlag()
    stop.install()
    res = types.SimpleNamespace(cap=None, writer=None, ts_file=None, ts_t0=None,
                                size=None, depth=None, wd=None)  # 재연결로 cap이 바뀌므로 홀더 사용
    try:
        # ultralytics는 import 시점에 로그 핸들러를 만드므로 stdout 격리 이후에 import
        from perception import Perception, draw
        perception = Perception(weights)  # 카메라 열기 전에 모델 로드
        show = not args.no_show

        res.cap = open_capture(src)
        if not res.cap.isOpened():
            msg = f"카메라/영상 열기 실패: {args.source}"
            if sys.platform == "darwin" and isinstance(src, int):
                msg += ("\n→ macOS 카메라 권한 확인: 시스템 환경설정 > 보안 및 개인정보 보호 > 카메라 에서"
                        "\n  'Visual Studio Code'(또는 터미널) 체크 후 VS Code를 완전히 종료(Cmd+Q)했다가 다시 실행")
            raise SystemExit(msg)
        live = is_live_source(src)
        res.depth = DepthSupervisor(open_depth(src, perception, res.cap, args.no_depth), perception, out, str(src))
        if live:
            res.wd = ReadWatchdog(out, str(src), C.STATUS_HEARTBEAT_S, C.LIVE_STALL_EXIT_S,
                                  startup_exit_s=C.LIVE_FIRST_FRAME_TIMEOUT_S)
            res.wd.start()
        wd = res.wd
        win = WindowCloseDetector(WINDOW) if show else None

        frames = 0
        pending = None  # 재연결로 얻은 첫 프레임 (버리지 않고 처리)
        perception.reset_timing()  # 모델·카메라 초기화 시간이 첫 FPS를 끌어내리지 않게
        while not stop.requested:
            if pending is not None:
                frame, pending = pending, None
            else:
                if wd:
                    wd.enter()
                try:
                    frame = read_frame(res.cap)
                finally:
                    if wd:
                        wd.leave()
            if frame is None:
                if not live:
                    if frames == 0:
                        log(f"[Run] 영상에서 프레임을 읽지 못함: {args.source}")
                        return EXIT_STARTUP
                    total, pos = res.cap.get(cv2.CAP_PROP_FRAME_COUNT), res.cap.get(cv2.CAP_PROP_POS_FRAMES)
                    if math.isfinite(total) and math.isfinite(pos) and total > 0 and pos < total - 1:
                        log(f"[Run] 경고: 영상이 중간({pos:.0f}/{total:.0f})에 끊김 → 손상됐을 수 있음")
                    return EXIT_OK
                old_cap, res.cap = res.cap, None  # 소유권을 reconnect로 이전: 예외가 나도 finally에서 이중 release 없음
                res.cap, pending = reconnect(src, old_cap, stop, out, wd)
                if pending is None:
                    if out is not None and out.broken:
                        log("[Run] stdout 소비자 종료")
                        return EXIT_OK
                    return EXIT_OK if stop.requested else EXIT_SOURCE_LOST
                perception.reset_timing()
                continue

            capture_ts = time.time()
            frames += 1
            if wd:
                wd.arm()
            depth, age_ms = res.depth.get(frame)
            result = perception.process(frame, depth, capture_ts=capture_ts, depth_age_ms=age_ms)

            # ---- 판단/제어 파트로 넘길 지점 ----
            # 예) socket / ROS publish / 시리얼 통신 등으로 result.to_dict() 전송
            if out is not None and not out.emit(result.to_dict()):
                log("[Run] stdout 소비자 종료")
                return EXIT_OK

            if args.save or show:
                vis = draw(frame, result)
                if args.save:
                    h, w = vis.shape[:2]
                    if res.writer is None:
                        res.writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                     safe_fps(res.cap.get(cv2.CAP_PROP_FPS)), (w, h))
                        if not res.writer.isOpened():
                            raise SystemExit(f"저장 실패: 코덱/경로 확인 ({args.save})")
                        res.size = (w, h)
                        if C.SAVE_TIMESTAMPS:
                            res.ts_t0 = capture_ts
                            res.ts_file = open(timestamp_sidecar_path(args.save), "w",
                                               encoding="utf-8", newline="")
                            res.ts_file.write("frame_idx,capture_ts,elapsed_s\n")
                    if (w, h) != res.size:  # 재연결 뒤 해상도가 바뀐 경우
                        vis_w = cv2.resize(vis, res.size)
                    else:
                        vis_w = vis
                    res.writer.write(vis_w)
                    if res.ts_file is not None:
                        res.ts_file.write(f"{frames},{capture_ts:.6f},{capture_ts - res.ts_t0:.6f}\n")
                if show:
                    cv2.imshow(WINDOW, vis)
                    if is_quit_key(cv2.waitKeyEx(1)) or win.closed():
                        break
        return EXIT_OK
    except KeyboardInterrupt:
        return EXIT_FORCED
    finally:
        stop.begin_cleanup()  # 정리 도중 2번째 시그널로 남은 해제가 건너뛰어지지 않게
        if res.wd is not None:
            res.wd.leave()  # 정리 중 느린 release를 멈춤으로 오탐하지 않게
            res.wd.stop()
        if res.writer is not None:
            _safe("writer", res.writer.release)
        if res.ts_file is not None:
            _safe("timestamps", res.ts_file.close)
        if res.depth is not None:
            _safe("depth", res.depth.close)
        if res.cap is not None:
            _safe("cap", res.cap.release)
        if not args.no_show:
            _safe("window", cv2.destroyAllWindows)
        if out is not None:
            _safe("stdout", out.close)
        if stop.signum:
            log(f"[Run] 시그널 {stop.signum} 수신 → 정상 종료")
        stop.restore()


if __name__ == "__main__":
    sys.exit(main())
