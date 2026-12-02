"""YOLO 기반 카메라 인지 모듈.

다른 파트(판단/제어)에서는 이렇게 쓰면 됨:
    from perception import Perception
    p = Perception()
    result = p.process(frame)   # -> FrameResult
    result.to_dict()            # JSON 직렬화 가능
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from ultralytics import YOLO

import config as C

LEVELS = ("safe", "warn", "danger", "unknown")


def _log(msg: str) -> None:
    # 상태 메시지는 stderr로 → --json 출력(stdout)에 섞이지 않게
    print(msg, file=sys.stderr, flush=True)


def _unknown_level() -> str:
    """정면 객체의 거리를 모를 때의 레벨. 설정값이 이상하면 "unknown"."""
    return C.UNKNOWN_FRONT_LEVEL if C.UNKNOWN_FRONT_LEVEL in ("unknown", "warn", "danger") else "unknown"


def _aspect_ok(a_wh, b_wh, tol=None) -> bool:
    """두 (width, height)의 가로세로 비율이 상대 오차 tol 이내인지. (run.aspect_match와 같은 식. run.py가
    ultralytics 없이 import되도록 의도적으로 중복)"""
    (aw, ah), (bw, bh) = a_wh, b_wh
    if min(aw, ah, bw, bh) <= 0:
        return False
    tol = C.DEPTH_ASPECT_TOL if tol is None else tol
    return abs(aw / ah - bw / bh) / (bw / bh) <= tol


@dataclass
class Detection:
    track_id: int | None
    cls_name: str
    conf: float
    bbox: tuple[int, int, int, int]      # x1, y1, x2, y2 (px)
    center: tuple[int, int]
    distance_m: float | None             # 뎁스 실측값, 없으면 단안 크기 기반 추정치
    zone: str                            # "left" | "center" | "right"
    level: str                           # "safe" | "warn" | "danger" | "unknown"(정면인데 거리 모름)
    dist_src: str = "none"               # "depth"(뎁스 실측) | "size"(크기 기반 추정) | "none"


@dataclass
class FrameResult:
    timestamp: float
    fps: float
    detections: list[Detection] = field(default_factory=list)
    depth_used: bool = False
    frame_size: tuple[int, int] | None = None   # (w, h)
    capture_ts: float | None = None             # 프레임을 읽은 시각 (time.time())
    depth_age_ms: float | None = None           # 사용한 뎁스의 나이 (뎁스 미사용이면 None)

    @property
    def danger(self) -> bool:
        return any(d.level == "danger" for d in self.detections)

    @property
    def unknown_front(self) -> bool:
        """정면에 거리를 모르는 객체가 있는가 (danger가 아니라고 안전한 게 아님)."""
        return any(
            d.zone == "center" and (d.distance_m is None or not math.isfinite(d.distance_m))
            for d in self.detections
        )

    @property
    def nearest_front(self) -> Detection | None:
        front = [d for d in self.detections
                 if d.zone == "center" and d.distance_m is not None and math.isfinite(d.distance_m)]
        return min(front, key=lambda d: d.distance_m, default=None)

    def to_dict(self) -> dict:
        return {
            "type": "frame",
            "timestamp": self.timestamp,
            "fps": round(self.fps, 1),
            "danger": self.danger,
            "depth": self.depth_used,
            "detections": [asdict(d) for d in self.detections],
            "unknown_front": self.unknown_front,
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "capture_ts": self.capture_ts,
            "depth_age_ms": None if self.depth_age_ms is None else round(self.depth_age_ms, 1),
        }


def pick_device() -> str:
    if C.DEVICE:
        return C.DEVICE
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    # MPS는 Apple Silicon에서만 사용 (Intel Mac + torch 2.2.x는 nms 미지원으로 에러남)
    import platform
    if (platform.machine() == "arm64" and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()):
        return "mps"
    return "cpu"


class Perception:
    def __init__(self, weights: str = C.WEIGHTS):
        self.device = pick_device()
        self.model = YOLO(weights)
        self.names = self.model.names  # {id: name}
        if C.TARGET_CLASSES:
            self.class_ids = [i for i, n in self.names.items() if n in C.TARGET_CLASSES]
        else:
            self.class_ids = None
        self._intrinsic = None  # (fx, 기준 가로 px, fy|None, 기준 세로 px|None) — 공장 캘리브레이션값이 있으면 사용
        self._last_t = time.time()
        self._fps = 0.0
        _log(f"[Perception] weights={weights} device={self.device} "
              f"classes={[self.names[i] for i in self.class_ids] if self.class_ids else 'all'}")

    def set_color_intrinsic(self, fx: float, width: int, fy: float | None = None, height: int | None = None) -> None:
        """카메라에서 읽은 컬러 내부 파라미터로 초점거리 설정 (HFOV 대략값 대신 사용)."""
        if not math.isfinite(fx) or fx <= 0 or width <= 0:
            _log(f"[Perception] 잘못된 컬러 내부 파라미터 무시 (fx={fx}, width={width})")
            return
        if fy is not None and (not math.isfinite(fy) or fy <= 0 or not height or height <= 0):
            fy = height = None
        self._intrinsic = (fx, width, fy, height)

    def clear_color_intrinsic(self) -> None:
        self._intrinsic = None

    def reset_timing(self) -> None:
        """재연결 직후 호출: 끊긴 시간이 FPS에 섞여 급락하는 것을 막음."""
        self._last_t = time.time()
        self._fps = 0.0

    def _focal_y(self, frame_w: int, frame_h: int) -> float:
        """세로 초점거리(px). 거리 = 실제높이 * f / 박스높이 이므로 세로 기준이 필요."""
        if C.FOCAL_PX is not None and math.isfinite(C.FOCAL_PX) and C.FOCAL_PX > 0:
            return C.FOCAL_PX
        if self._intrinsic:
            fx, iw, fy, ih = self._intrinsic
            if fy is not None and ih is not None:
                if _aspect_ok((frame_w, frame_h), (iw, ih)):
                    return fy * frame_h / ih
            else:  # 구형 호출 (fx만): 정사각 픽셀이라 가정
                return fx * frame_w / iw
        # 정사각 픽셀 가정 (fx == fy)
        return (frame_w / 2) / math.tan(math.radians(C.CAMERA_HFOV_DEG / 2))

    def _focal(self, frame_w: int) -> float:
        """호환용: intrinsic 없이 HFOV 기준 초점거리. 내부에서는 쓰지 않음."""
        if C.FOCAL_PX is not None and math.isfinite(C.FOCAL_PX) and C.FOCAL_PX > 0:
            return C.FOCAL_PX
        return (frame_w / 2) / math.tan(math.radians(C.CAMERA_HFOV_DEG / 2))

    def _estimate_distance(self, cls_name: str, box_h: float, frame_w: int,
                           frame_h: int | None = None) -> float | None:
        # 핀홀 모델: 거리 = 실제높이 * 초점거리 / 픽셀높이
        real_h = C.REAL_HEIGHT_M.get(cls_name)
        if real_h is None or not math.isfinite(real_h) or real_h <= 0 or not math.isfinite(box_h) or box_h <= 1:
            return None
        f = self._focal(frame_w) if frame_h is None else self._focal_y(frame_w, frame_h)
        if not math.isfinite(f) or f <= 0:
            return None
        return round(real_h * f / box_h, 1)

    @staticmethod
    def _depth_distance(depth: np.ndarray, bbox, frame_w: int, frame_h: int) -> float | None:
        """컬러 좌표 박스 → 정렬된 뎁스 맵에서 박스 중앙부의 거리(m)."""
        dh, dw = depth.shape[:2]
        sx, sy = dw / frame_w, dh / frame_h
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * C.DEPTH_ROI / 2, (y2 - y1) * C.DEPTH_ROI / 2
        xa, xb = max(0, int((cx - hw) * sx)), min(dw, int((cx + hw) * sx) + 1)
        ya, yb = max(0, int((cy - hh) * sy)), min(dh, int((cy + hh) * sy) + 1)
        roi = depth[ya:yb, xa:xb]
        if roi.size == 0:
            return None
        v = roi[(roi >= C.DEPTH_MIN_MM) & (roi <= C.DEPTH_MAX_MM)]
        if v.size < max(5, roi.size * 0.05):  # 유효 픽셀이 너무 적으면 신뢰 불가
            return None
        return round(float(np.percentile(v, C.DEPTH_PERCENTILE)) / 1000, 2)

    @staticmethod
    def _zone(cx: int, frame_w: int) -> str:
        r = cx / frame_w
        lo, hi = C.EGO_LANE_X
        return "left" if r < lo else "right" if r > hi else "center"

    @staticmethod
    def _level(zone: str, dist: float | None) -> str:
        if zone != "center":
            return "safe"
        if dist is None or not math.isfinite(dist):
            return _unknown_level()
        if dist < C.DANGER_DIST_M:
            return "danger"
        if dist < C.WARN_DIST_M:
            return "warn"
        return "safe"

    def process(self, frame: np.ndarray, depth: np.ndarray | None = None, *,
                capture_ts: float | None = None, depth_age_ms: float | None = None) -> FrameResult:
        """depth: 컬러 시점에 정렬된 뎁스 맵(mm, uint16). 주면 거리를 뎁스로 측정. depth는 수정하지 않음."""
        h, w = frame.shape[:2]
        if depth is not None:
            dh, dw = depth.shape[:2]
            if not _aspect_ok((w, h), (dw, dh)):  # 비율이 다르면 박스 위치가 어긋남 → 뎁스 무시
                depth, depth_age_ms = None, None
        res = self.model.track(
            frame, persist=True, tracker=C.TRACKER,
            imgsz=C.IMG_SIZE, conf=C.CONF_THRES, iou=C.IOU_THRES,
            classes=self.class_ids, device=self.device, verbose=False,
        )[0]

        now = time.time()
        dt = now - self._last_t
        self._last_t = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1 / dt) if self._fps else 1 / dt

        out = FrameResult(timestamp=now, fps=self._fps, depth_used=depth is not None,
                          frame_size=(w, h), capture_ts=capture_ts,
                          depth_age_ms=depth_age_ms if depth is not None else None)
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return out

        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        for (x1, y1, x2, y2), cf, ci, tid in zip(xyxy, confs, clss, ids):
            name = self.names[int(ci)]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            dist, src = None, "none"
            if depth is not None:
                dist = self._depth_distance(depth, (x1, y1, x2, y2), w, h)
                src = "depth" if dist is not None else src
            if dist is None:  # 뎁스 없음/측정 불가 → 크기 기반 추정
                dist = self._estimate_distance(name, y2 - y1, w, h)
                src = "size" if dist is not None else "none"
            zone = self._zone(cx, w)
            out.detections.append(Detection(
                track_id=None if tid is None else int(tid),
                cls_name=name, conf=round(float(cf), 3),
                bbox=(int(x1), int(y1), int(x2), int(y2)), center=(int(cx), int(cy)),
                distance_m=dist, zone=zone, level=self._level(zone, dist), dist_src=src,
            ))
        return out


COLORS = {"safe": (0, 200, 0), "warn": (0, 200, 255), "danger": (0, 0, 255), "unknown": (255, 0, 255)}


def draw(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    """검출 결과를 그린 복사본을 반환 (원본 frame과 공유 뎁스는 건드리지 않음)."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    lo, hi = C.EGO_LANE_X
    cv2.line(vis, (int(w * lo), 0), (int(w * lo), h), (255, 255, 0), 1)
    cv2.line(vis, (int(w * hi), 0), (int(w * hi), h), (255, 255, 0), 1)

    for d in result.detections:
        x1, y1, x2, y2 = d.bbox
        color = COLORS.get(d.level, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{d.cls_name}"
        if d.track_id is not None:
            label += f"#{d.track_id}"
        if d.distance_m is not None:
            # 뎁스 실측은 그냥 "2.35m", 크기 기반 추정은 "~2.4m"
            label += f" {d.distance_m}m" if d.dist_src == "depth" else f" ~{d.distance_m}m"
        elif d.zone == "center":
            label += " ?m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = y1 - th - 6
        if top < 0:  # 박스가 화면 위에 붙어 있으면 레이블을 박스 안쪽 위로
            top = max(0, y1)
        bot = top + th + 6
        cv2.rectangle(vis, (x1, top), (x1 + tw + 4, bot), color, -1)
        cv2.putText(vis, label, (x1 + 2, bot - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(vis, f"FPS {result.fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, "DEPTH ON" if result.depth_used else "DEPTH OFF", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if result.depth_used else (160, 160, 160),
                2, cv2.LINE_AA)
    if result.danger:
        cv2.putText(vis, "DANGER - BRAKE", (w // 2 - 130, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)
    elif result.unknown_front:
        cv2.putText(vis, "FRONT DIST UNKNOWN", (w // 2 - 150, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["unknown"], 2, cv2.LINE_AA)
    return vis
