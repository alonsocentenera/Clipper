from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass(frozen=True)
class WebcamBox:
    x: int
    y: int
    w: int
    h: int


def _even(value: int) -> int:
    return max(2, (int(value) // 2) * 2)


def detect_streamer_webcam(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    samples: int = 7,
    target_aspect: float = 1080 / 960,
) -> WebcamBox | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if vid_w <= 0 or vid_h <= 0:
        cap.release()
        return None

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    timestamps = np.linspace(start_sec + 0.5, max(start_sec + 0.6, end_sec - 0.5), samples)
    detections: list[tuple[int, int, int, int]] = []

    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(int(vid_w * 0.035), int(vid_h * 0.05)),
        )

        for (fx, fy, fw, fh) in faces:
            width_ratio = fw / vid_w
            cx_ratio = (fx + fw / 2) / vid_w
            cy_ratio = (fy + fh / 2) / vid_h

            is_pip_size = 0.04 <= width_ratio <= 0.22
            is_edge_zone = (cx_ratio <= 0.35 or cx_ratio >= 0.65) or (cy_ratio <= 0.35 or cy_ratio >= 0.65)
            if is_pip_size and is_edge_zone:
                detections.append((int(fx), int(fy), int(fw), int(fh)))

    cap.release()
    if len(detections) < 3:
        return None

    arr = np.array(detections, dtype=np.float32)
    med_x, med_y, _, _ = np.median(arr, axis=0)
    consistent = [
        d for d in detections
        if abs(d[0] - med_x) < vid_w * 0.08 and abs(d[1] - med_y) < vid_h * 0.08
    ]
    if len(consistent) < 3:
        return None

    fx, fy, fw, fh = np.median(np.array(consistent, dtype=np.float32), axis=0)

    box_w = fw * 3.1
    box_h = box_w / target_aspect
    cx = fx + fw / 2.0
    cy = fy + fh * 0.62

    x = int(round(cx - box_w / 2.0))
    y = int(round(cy - box_h / 2.0))
    w = int(round(min(box_w, vid_w)))
    h = int(round(min(box_h, vid_h)))

    x = max(0, min(x, vid_w - w))
    y = max(0, min(y, vid_h - h))
    return WebcamBox(x=_even(x), y=_even(y), w=_even(w), h=_even(h))