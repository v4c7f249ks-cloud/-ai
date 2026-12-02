"""YOLO 기반 카메라 인지 모듈.

다른 파트(판단/제어)에서는 이렇게 쓰면 됨:
    from perception import Perception
    p = Perception()
    result = p.process(frame)   # -> FrameResult
    result.to_dict()            # JSON 직렬화 가능
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from ultralytics import YOLO

import config as C


@dataclass
class Detection:
    track_id: int | None
    cls_name: str
    conf: float
    bbox: tuple[int, int, int, int]      # x1, y1, x2, y2 (px)
    center: tuple[int, int]
    distance_m: float | None             # 뎁스 실측값, 없으면 단안 크기 기반 추정치
    zone: str                            # "left" | "center" | "right"
    level: str                           # "safe" | "warn" | "danger"
    dist_src: str = "none"               # "depth"(뎁스 실측) | "size"(크기 기반 추정) | "none"


@dataclass
class FrameResult:
    timestamp: float
    fps: float
    detections: list[Detection] = field(default_factory=list)
    depth_used: bool = False

    @property
    def danger(self) -> bool:
        return any(d.level == "danger" for d in self.detections)

    @property
    def nearest_front(self) -> Detection | None:
        front = [d for d in self.detections
                 if d.zone == "center" and d.distance_m is not None]
        return min(front, key=lambda d: d.distance_m, default=None)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "fps": round(self.fps, 1),
            "danger": self.danger,
            "depth": self.depth_used,
            "detections": [asdict(d) for d in self.detections],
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
        self._focal_px = None
        self._intrinsic = None  # (fx, 기준 가로 px) — 카메라 공장 캘리브레이션값이 있으면 사용
        self._last_t = time.time()
        self._fps = 0.0
        print(f"[Perception] weights={weights} device={self.device} "
              f"classes={[self.names[i] for i in self.class_ids] if self.class_ids else 'all'}")

    def set_color_intrinsic(self, fx: float, width: int):
        """카메라에서 읽은 컬러 내부 파라미터로 초점거리 설정 (HFOV 대략값 대신 사용)."""
        self._intrinsic = (fx, width)
        self._focal_px = None

    def _focal(self, frame_w: int) -> float:
        if C.FOCAL_PX:
            return C.FOCAL_PX
        if self._intrinsic:
            fx, w = self._intrinsic
            return fx * frame_w / w
        if self._focal_px is None:
            self._focal_px = (frame_w / 2) / math.tan(math.radians(C.CAMERA_HFOV_DEG / 2))
        return self._focal_px

    def _estimate_distance(self, cls_name: str, box_h: float, frame_w: int) -> float | None:
        # 핀홀 모델: 거리 = 실제높이 * 초점거리 / 픽셀높이
        real_h = C.REAL_HEIGHT_M.get(cls_name)
        if real_h is None or box_h <= 1:
            return None
        return round(real_h * self._focal(frame_w) / box_h, 1)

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
        if zone != "center" or dist is None:
            return "safe"
        if dist < C.DANGER_DIST_M:
            return "danger"
        if dist < C.WARN_DIST_M:
            return "warn"
        return "safe"

    def process(self, frame: np.ndarray, depth: np.ndarray | None = None) -> FrameResult:
        """depth: 컬러 시점에 정렬된 뎁스 맵(mm, uint16). 주면 거리를 뎁스로 측정."""
        h, w = frame.shape[:2]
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

        out = FrameResult(timestamp=now, fps=self._fps, depth_used=depth is not None)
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
                dist = self._estimate_distance(name, y2 - y1, w)
                src = "size" if dist is not None else "none"
            zone = self._zone(cx, w)
            out.detections.append(Detection(
                track_id=None if tid is None else int(tid),
                cls_name=name, conf=round(float(cf), 3),
                bbox=(int(x1), int(y1), int(x2), int(y2)), center=(int(cx), int(cy)),
                distance_m=dist, zone=zone, level=self._level(zone, dist), dist_src=src,
            ))
        return out


COLORS = {"safe": (0, 200, 0), "warn": (0, 200, 255), "danger": (0, 0, 255)}


def draw(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    h, w = frame.shape[:2]
    lo, hi = C.EGO_LANE_X
    cv2.line(frame, (int(w * lo), 0), (int(w * lo), h), (255, 255, 0), 1)
    cv2.line(frame, (int(w * hi), 0), (int(w * hi), h), (255, 255, 0), 1)

    for d in result.detections:
        x1, y1, x2, y2 = d.bbox
        color = COLORS[d.level]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{d.cls_name}"
        if d.track_id is not None:
            label += f"#{d.track_id}"
        if d.distance_m is not None:
            # 뎁스 실측은 그냥 "2.35m", 크기 기반 추정은 "~2.4m"
            label += f" {d.distance_m}m" if d.dist_src == "depth" else f" ~{d.distance_m}m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(frame, f"FPS {result.fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "DEPTH ON" if result.depth_used else "DEPTH OFF", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if result.depth_used else (160, 160, 160),
                2, cv2.LINE_AA)
    if result.danger:
        cv2.putText(frame, "DANGER - BRAKE", (w // 2 - 130, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)
    return frame
