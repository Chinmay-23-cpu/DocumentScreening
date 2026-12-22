"""Shared OpenCV portrait detection helpers (Haar cascade and contour fallback)."""

from __future__ import annotations

import os

import cv2
import numpy as np

from .schemas import BBox

_HAAR_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE: cv2.CascadeClassifier | None = None


def get_face_cascade() -> cv2.CascadeClassifier | None:
    """Lazy-load OpenCV's bundled Haar frontal face cascade (offline)."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None and os.path.isfile(_HAAR_PATH):
        clf = cv2.CascadeClassifier(_HAAR_PATH)
        if not clf.empty():
            _FACE_CASCADE = clf
    return _FACE_CASCADE


def expand_bbox(
    bbox: BBox, shape: tuple[int, int], pad_x: float = 0.25, pad_y: float = 0.35
) -> BBox:
    """Expand a detected face box with margins clamped to image dimensions."""
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    return (
        max(0, int(round(x1 - bw * pad_x))),
        max(0, int(round(y1 - bh * pad_y * 0.8))),
        min(w, int(round(x2 + bw * pad_x))),
        min(h, int(round(y2 + bh * pad_y))),
    )


def detect_portrait_contour(image: np.ndarray) -> BBox | None:
    """Fallback contour heuristic for rectangular portrait boxes on the left half of a card."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    card_area = float(h * w)
    best_bbox: BBox | None = None
    best_score = 0.0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        ratio = area / card_area
        aspect = bw / float(max(1, bh))
        cx = x + bw / 2.0
        if not (0.025 <= ratio <= 0.30 and 0.55 <= aspect <= 1.10 and cx < w * 0.5):
            continue
        roi = gray[y : y + bh, x : x + bw]
        variance = float(np.std(roi))
        if variance < 16.0:
            continue
        rect_extent = cv2.contourArea(cnt) / max(1.0, area)
        score = 0.5 * rect_extent + 0.5 * min(1.0, variance / 64.0)
        if score > best_score:
            best_score = score
            best_bbox = (int(x), int(y), int(x + bw), int(y + bh))
    return best_bbox
