"""Local portrait crop extraction and visual similarity comparison (card vs QR photo)."""

from __future__ import annotations

import base64
import os
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .schemas import BBox

_MATCH_THRESHOLD = 65.0
_REVIEW_THRESHOLD = 45.0
_HAAR_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    """Lazy-load OpenCV's bundled Haar frontal face cascade (offline)."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None and os.path.isfile(_HAAR_PATH):
        clf = cv2.CascadeClassifier(_HAAR_PATH)
        if not clf.empty():
            _FACE_CASCADE = clf
    return _FACE_CASCADE


def _detect_largest_face(image: np.ndarray, *, left_bias: bool = False) -> BBox | None:
    """Detect the primary face bbox in an image, optionally favoring the left portrait area."""
    cascade = _get_face_cascade()
    if cascade is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.equalizeHist(gray)
    min_dim = max(24, int(min(gray.shape[:2]) * 0.08))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(min_dim, min_dim),
    )
    if len(faces) == 0:
        return None

    h, w = gray.shape[:2]
    if left_bias:
        left_faces = [f for f in faces if (f[0] + f[2] / 2.0) < w * 0.55]
        if left_faces:
            faces = left_faces
    best = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    x, y, fw, fh = (int(v) for v in best)
    return (
        max(0, x),
        max(0, y),
        min(w, x + fw),
        min(h, y + fh),
    )


def _expand_bbox(bbox: BBox, shape: tuple[int, int], pad_x: float = 0.25, pad_y: float = 0.35) -> BBox:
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


def _detect_portrait_contour(image: np.ndarray) -> BBox | None:
    """Fallback contour heuristic for rectangular portrait boxes on the left half of Aadhaar."""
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


def extract_card_photo(card_image: np.ndarray) -> tuple[np.ndarray | None, BBox | None]:
    """Locate and crop the holder portrait photo on the front Aadhaar card image."""
    face_box = _detect_largest_face(card_image, left_bias=True)
    if face_box is not None:
        bbox = _expand_bbox(face_box, card_image.shape[:2])
        crop = card_image[bbox[1] : bbox[3], bbox[0] : bbox[2]].copy()
        if crop.size > 0:
            return crop, bbox

    contour_box = _detect_portrait_contour(card_image)
    if contour_box is not None:
        crop = card_image[
            contour_box[1] : contour_box[3], contour_box[0] : contour_box[2]
        ].copy()
        if crop.size > 0:
            return crop, contour_box
    return None, None


def _align_for_compare(crop: np.ndarray, size: int = 128) -> np.ndarray:
    """Focus on the inner face region if detected, resize, and normalize lighting."""
    face_box = _detect_largest_face(crop, left_bias=False)
    target = crop[face_box[1] : face_box[3], face_box[0] : face_box[2]] if face_box else crop
    if target.size == 0:
        target = crop
    return cv2.resize(target, (size, size), interpolation=cv2.INTER_AREA)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    av = a.astype(np.float64).ravel()
    bv = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(av, bv) / denom, 0.0, 1.0))


def _encode_thumbnail_data_url(image: np.ndarray | None, max_side: int = 180) -> str | None:
    """Encode an image crop as an in-memory base64 JPEG data URL for UI display."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    thumb = (
        cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image
    )
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def compare_photos(
    card_image: np.ndarray,
    qr_photo: np.ndarray | None,
) -> dict[str, Any]:
    """Compare the front card portrait against the embedded QR portrait using local metrics."""
    card_crop, card_bbox = extract_card_photo(card_image)
    card_url = _encode_thumbnail_data_url(card_crop)
    qr_url = _encode_thumbnail_data_url(qr_photo)
    note = "Local visual similarity (not biometric face recognition)."

    if qr_photo is None or qr_photo.size == 0:
        return {
            "status": "UNAVAILABLE",
            "reason": "NO_QR_PHOTO",
            "score": None,
            "metrics": None,
            "card_bbox": list(card_bbox) if card_bbox else None,
            "card_photo": card_url,
            "qr_photo": None,
            "note": note,
        }
    if card_crop is None or card_crop.size == 0:
        return {
            "status": "UNAVAILABLE",
            "reason": "NO_CARD_PHOTO",
            "score": None,
            "metrics": None,
            "card_bbox": None,
            "card_photo": None,
            "qr_photo": qr_url,
            "note": note,
        }

    c_bgr = _align_for_compare(card_crop, 128)
    q_bgr = _align_for_compare(qr_photo, 128)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    c_gray = clahe.apply(cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY))
    q_gray = clahe.apply(cv2.cvtColor(q_bgr, cv2.COLOR_BGR2GRAY))

    # 1. Structural similarity on CLAHE-normalized grayscale face crops.
    ssim_raw = float(structural_similarity(c_gray, q_gray, data_range=255))
    ssim_score = max(0.0, min(1.0, (ssim_raw + 1.0) / 2.0 if ssim_raw < 0 else ssim_raw))

    # 2. Edge-magnitude cosine similarity (robust to brightness/color print shifts).
    c_blur = cv2.GaussianBlur(c_gray, (3, 3), 0)
    q_blur = cv2.GaussianBlur(q_gray, (3, 3), 0)
    c_edge = cv2.magnitude(
        cv2.Sobel(c_blur, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(c_blur, cv2.CV_32F, 0, 1, ksize=3),
    )
    q_edge = cv2.magnitude(
        cv2.Sobel(q_blur, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(q_blur, cv2.CV_32F, 0, 1, ksize=3),
    )
    edge_score = _cosine(c_edge, q_edge)

    # 3. Grayscale intensity histogram correlation.
    c_hist = cv2.calcHist([c_gray], [0], None, [64], [0, 256])
    q_hist = cv2.calcHist([q_gray], [0], None, [64], [0, 256])
    cv2.normalize(c_hist, c_hist, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(q_hist, q_hist, 0, 1, cv2.NORM_MINMAX)
    hist_raw = float(cv2.compareHist(c_hist, q_hist, cv2.HISTCMP_CORREL))
    hist_score = max(0.0, min(1.0, (hist_raw + 1.0) / 2.0))

    combined = 100.0 * (0.50 * ssim_score + 0.35 * edge_score + 0.15 * hist_score)
    score = round(max(0.0, min(100.0, combined)), 1)

    if score >= _MATCH_THRESHOLD:
        status = "MATCH"
    elif score >= _REVIEW_THRESHOLD:
        status = "REVIEW"
    else:
        status = "MISMATCH"

    return {
        "status": status,
        "reason": None,
        "score": score,
        "metrics": {
            "ssim": round(ssim_score, 3),
            "edge": round(edge_score, 3),
            "hist": round(hist_score, 3),
        },
        "card_bbox": list(card_bbox) if card_bbox else None,
        "card_photo": card_url,
        "qr_photo": qr_url,
        "note": note,
    }
