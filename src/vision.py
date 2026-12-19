from __future__ import annotations

from dataclasses import dataclass
import functools
from pathlib import Path
import sys
from typing import Any
import numpy as np

from src.config import OUT_WIDTH, SPLIT_TOP_HEIGHT

# Populated lazily on first vision call so CLI startup stays lightweight.
cv2: Any = None


def _get_cv2() -> Any:
    global cv2
    if cv2 is None:
        import cv2 as _cv2

        cv2 = _cv2
    return cv2


@dataclass(frozen=True)
class WebcamBox:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class _FaceSample:
    frame_idx: int
    x: int
    y: int
    w: int
    h: int


_CENTRAL_ZONE_MIN = 0.30
_CENTRAL_ZONE_MAX = 0.70
_PROMINENT_FACE_WIDTH_RATIO = 0.05
_LARGE_FACE_WIDTH_RATIO = 0.18
_PIP_MIN_WIDTH_RATIO = 0.04
_PIP_MAX_WIDTH_RATIO = 0.22
_PIP_EDGE_ZONE_RATIO = 0.25
_MIN_DETECTIONS = 3
_MIN_FULLSCREEN_VETO_FRAMES = 3
_MOTION_CROP_SIZE = (64, 64)
# Haar boxes are stable on posters; real webcam faces move more than this.
_STATIC_MOTION_THRESHOLD = 2.5


def _even(value: int) -> int:
    return max(2, (int(value) // 2) * 2)


def _even_coord(value: int) -> int:
    return max(0, (int(value) // 2) * 2)


@functools.lru_cache(maxsize=1)
def _load_face_cascade() -> Any:
    cv = _get_cv2()
    cascade_path = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv.CascadeClassifier(cascade_path)


def _is_full_screen_face(x: int, y: int, w: int, h: int, vid_w: int, vid_h: int) -> bool:
    width_ratio = w / vid_w
    cx_ratio = (x + w / 2) / vid_w
    cy_ratio = (y + h / 2) / vid_h
    in_central_zone = (
        _CENTRAL_ZONE_MIN <= cx_ratio <= _CENTRAL_ZONE_MAX
        and _CENTRAL_ZONE_MIN <= cy_ratio <= _CENTRAL_ZONE_MAX
    )
    return width_ratio > _LARGE_FACE_WIDTH_RATIO or (
        width_ratio >= _PROMINENT_FACE_WIDTH_RATIO and in_central_zone
    )


def _is_pip_candidate(x: int, y: int, w: int, h: int, vid_w: int, vid_h: int) -> bool:
    width_ratio = w / vid_w
    cx_ratio = (x + w / 2) / vid_w
    cy_ratio = (y + h / 2) / vid_h
    in_edge_zone = (
        cx_ratio <= _PIP_EDGE_ZONE_RATIO
        or cx_ratio >= 1.0 - _PIP_EDGE_ZONE_RATIO
        or cy_ratio <= _PIP_EDGE_ZONE_RATIO
        or cy_ratio >= 1.0 - _PIP_EDGE_ZONE_RATIO
    )
    return _PIP_MIN_WIDTH_RATIO <= width_ratio <= _PIP_MAX_WIDTH_RATIO and in_edge_zone


def _normalized_crop(gray: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    frame_h, frame_w = gray.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(frame_w, x + w)
    y1 = min(frame_h, y + h)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((_MOTION_CROP_SIZE[1], _MOTION_CROP_SIZE[0]), dtype=np.uint8)
    cv = _get_cv2()
    return cv.resize(crop, _MOTION_CROP_SIZE, interpolation=cv.INTER_AREA)


def _has_motion(crops: list[np.ndarray]) -> bool:
    if len(crops) < 2:
        return False
    cv = _get_cv2()
    diffs = [float(np.mean(cv.absdiff(prev, curr))) for prev, curr in zip(crops, crops[1:])]
    return float(np.mean(diffs)) >= _STATIC_MOTION_THRESHOLD


def detect_streamer_webcam(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    samples: int = 7,
    target_aspect: float = OUT_WIDTH / SPLIT_TOP_HEIGHT,
    cap: Any = None,
) -> WebcamBox | None:
    """Detect a moving PiP streamer webcam box with even pixel coordinates, or None."""
    cv = _get_cv2()
    owns_cap = cap is None
    if cap is None:
        cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        if owns_cap:
            cap.release()
        return None

    try:
        vid_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        if vid_w < 2 or vid_h < 2:
            return None

        face_cascade = _load_face_cascade()
        if getattr(face_cascade, "empty", lambda: False)():
            print(
                "Warning: OpenCV Haar face cascade failed to load; disabling webcam detection.",
                file=sys.stderr,
            )
            return None

        timestamps = np.linspace(start_sec + 0.5, max(start_sec + 0.6, end_sec - 0.5), samples)
        detections: list[_FaceSample] = []
        sampled_frames: list[np.ndarray] = []
        fullscreen_frames = 0

        for ts in timestamps:
            cap.set(cv.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            frame_idx = len(sampled_frames)
            sampled_frames.append(gray)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(int(vid_w * 0.035), int(vid_h * 0.05)),
            )

            frame_has_fullscreen = False
            for (fx, fy, fw, fh) in faces:
                fx, fy, fw, fh = int(fx), int(fy), int(fw), int(fh)
                if _is_full_screen_face(fx, fy, fw, fh, vid_w, vid_h):
                    frame_has_fullscreen = True
                elif _is_pip_candidate(fx, fy, fw, fh, vid_w, vid_h):
                    detections.append(_FaceSample(frame_idx, fx, fy, fw, fh))
            if frame_has_fullscreen:
                fullscreen_frames += 1
                if fullscreen_frames >= _MIN_FULLSCREEN_VETO_FRAMES:
                    return None
    finally:
        if owns_cap:
            cap.release()
    if len(detections) < _MIN_DETECTIONS:
        return None

    arr = np.array([(d.x, d.y, d.w, d.h) for d in detections], dtype=np.float32)
    med_x, med_y, _, _ = np.median(arr, axis=0)
    consistent = [
        d for d in detections
        if abs(d.x - med_x) < vid_w * 0.08 and abs(d.y - med_y) < vid_h * 0.08
    ]
    if len(consistent) < _MIN_DETECTIONS:
        return None

    fx, fy, fw, fh = np.median(
        np.array([(d.x, d.y, d.w, d.h) for d in consistent], dtype=np.float32), axis=0
    )

    frame_indices = sorted({d.frame_idx for d in consistent})
    motion_crops = [
        _normalized_crop(sampled_frames[i], int(fx), int(fy), int(fw), int(fh))
        for i in frame_indices
    ]
    if len(motion_crops) >= 2 and not _has_motion(motion_crops):
        return None

    box_w = fw * 3.1
    box_h = box_w / target_aspect
    cx = fx + fw / 2.0
    cy = fy + fh * 0.62

    max_w = _even(vid_w)
    max_h = _even(vid_h)
    w = min(_even(int(round(min(box_w, vid_w)))), max_w)
    h = min(_even(int(round(min(box_h, vid_h)))), max_h)
    x = max(0, min(int(round(cx - w / 2.0)), vid_w - w))
    y = max(0, min(int(round(cy - h / 2.0)), vid_h - h))
    return WebcamBox(x=_even_coord(x), y=_even_coord(y), w=w, h=h)
