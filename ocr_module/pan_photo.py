"""PAN card portrait detection, QR photo decoding, signature ink crop, and face comparison."""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from . import face_compare
from .portrait_detect import detect_portrait_contour, expand_bbox, get_face_cascade
from .schemas import BBox

logger = logging.getLogger(__name__)


def _boxes_overlap(a: BBox | None, b: BBox | None) -> bool:
    if a is None or b is None:
        return False
    inter_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter_w * inter_h > 0


def detect_pan_card_photo(image_bgr: np.ndarray) -> tuple[np.ndarray | None, BBox | None]:
    """Detect the primary portrait photo in the top-left region of a PAN card.

    Uses the shared OpenCV Haar cascade from portrait_detect, filters to the left
    half (ignoring holograms/ghost portraits on the right), and selects the
    largest valid face. Falls back to the left-half portrait contour heuristic
    for synthetic/no-face placeholder cards.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None, None

    h, w = image_bgr.shape[:2]
    cascade = get_face_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        gray_eq = cv2.equalizeHist(gray)
        min_dim = max(24, int(min(h, w) * 0.08))
        faces = cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_dim, min_dim),
        )
        if len(faces) > 0:
            # Restrict to top-left / left portrait zone to ignore hologram/ghost faces.
            top_left = [
                f
                for f in faces
                if (f[0] + f[2] / 2.0) < w * 0.55 and (f[1] + f[3] / 2.0) < h * 0.72
            ]
            if top_left:
                # Filter out tiny ghost detections (< 40% of largest face area).
                max_area = max(int(f[2]) * int(f[3]) for f in top_left)
                strong = [f for f in top_left if (int(f[2]) * int(f[3])) >= max_area * 0.4]
                best = max(strong, key=lambda f: int(f[2]) * int(f[3]))
                x, y, fw, fh = (int(v) for v in best)
                raw_box: BBox = (max(0, x), max(0, y), min(w, x + fw), min(h, y + fh))
                bbox = expand_bbox(raw_box, (h, w))
                crop = image_bgr[bbox[1] : bbox[3], bbox[0] : bbox[2]].copy()
                if crop.size > 0:
                    return crop, bbox

    contour_box = detect_portrait_contour(image_bgr)
    if contour_box is not None:
        crop = image_bgr[
            contour_box[1] : contour_box[3], contour_box[0] : contour_box[2]
        ].copy()
        if crop.size > 0:
            return crop, contour_box
    return None, None


def decode_qr_photo_bytes(
    photo_bytes: bytes | None,
) -> tuple[np.ndarray | None, list[int] | None]:
    """Decode PNG/image bytes from pan_qr_adapter preserving aspect ratio."""
    if not photo_bytes:
        return None, None
    arr = np.frombuffer(photo_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, None
    h, w = img.shape[:2]
    return img, [int(w), int(h)]


def detect_signature_bbox(
    image_bgr: np.ndarray,
    card_photo_bbox: BBox | None = None,
    qr_bbox: BBox | None = None,
) -> BBox | None:
    """Locate PAN card signature region via ink-density contours (no OCR)."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    card_area = float(h * w)

    # First pass: framed rectangular signature box (classic layout).
    edges = cv2.Canny(gray, 40, 120)
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, rect_kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_bbox: BBox | None = None
    best_score = 0.0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if y < int(h * 0.55):
            continue
        area = float(bw * bh)
        ratio = area / card_area
        aspect = bw / float(max(1, bh))
        if not (0.015 <= ratio <= 0.18 and aspect >= 2.2):
            continue
        cand: BBox = (int(x), int(y), int(x + bw), int(y + bh))
        if _boxes_overlap(cand, card_photo_bbox) or _boxes_overlap(cand, qr_bbox):
            continue
        roi = gray[y : y + bh, x : x + bw]
        ink = float(np.mean(roi < 140))
        if not (0.01 <= ink <= 0.40):
            continue
        score = min(1.0, 0.6 + 0.4 * (1.0 - abs(ink - 0.10) / 0.30))
        if score > best_score:
            best_score = score
            best_bbox = cand

    if best_bbox is not None:
        return best_bbox

    # Second pass: unframed cursive ink-density contours in the lower-centre band.
    band_y1 = int(h * 0.58)
    band_y2 = int(h * 0.94)
    band_x1 = int(w * 0.08)
    band_x2 = int(w * 0.68) if qr_bbox is not None else int(w * 0.85)
    roi_band = gray[band_y1:band_y2, band_x1:band_x2]
    if roi_band.size == 0:
        return None

    ink_mask = cv2.adaptiveThreshold(
        roi_band,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        12,
    )
    wide_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
    grouped = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, wide_kernel)
    g_contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in g_contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        ratio = area / card_area
        aspect = bw / float(max(1, bh))
        if not (0.008 <= ratio <= 0.18 and 1.8 <= aspect <= 8.0):
            continue
        cand = (
            int(band_x1 + x),
            int(band_y1 + y),
            int(band_x1 + x + bw),
            int(band_y1 + y + bh),
        )
        if _boxes_overlap(cand, card_photo_bbox) or _boxes_overlap(cand, qr_bbox):
            continue
        ink_density = float(np.mean(ink_mask[y : y + bh, x : x + bw] > 0))
        if not (0.02 <= ink_density <= 0.45):
            continue
        score = ratio * (1.0 - abs(ink_density - 0.14) / 0.35)
        if score > best_score:
            best_score = score
            best_bbox = cand

    return best_bbox


def analyze_pan_media(
    card_image: np.ndarray,
    qr_photo_bytes: bytes | None,
    qr_photo_size: tuple[int, int] | list[int] | None = None,
    *,
    qr_bbox: BBox | list[int] | None = None,
    debug_qr: bool | None = None,
) -> dict[str, Any]:
    """Extract card photo, QR photo, signature crop, and run unchanged face_compare."""
    warnings: list[str] = []
    qr_bbox_tuple: BBox | None = (
        (int(qr_bbox[0]), int(qr_bbox[1]), int(qr_bbox[2]), int(qr_bbox[3]))
        if qr_bbox is not None and len(qr_bbox) == 4
        else None
    )

    try:
        card_crop, card_photo_bbox = detect_pan_card_photo(card_image)
    except Exception as exc:
        logger.warning("PAN card photo detection failed: %s", type(exc).__name__)
        card_crop, card_photo_bbox = None, None
        warnings.append("CARD_PHOTO_DETECTION_FAILED")

    try:
        qr_crop, decoded_size = decode_qr_photo_bytes(qr_photo_bytes)
    except Exception as exc:
        logger.warning("PAN QR photo decode failed: %s", type(exc).__name__)
        qr_crop, decoded_size = None, None
        warnings.append("QR_PHOTO_DECODE_FAILED")

    effective_qr_size: list[int] | None = decoded_size
    if effective_qr_size is None and qr_photo_size is not None and len(qr_photo_size) == 2:
        effective_qr_size = [int(qr_photo_size[0]), int(qr_photo_size[1])]

    try:
        sig_bbox = detect_signature_bbox(
            card_image, card_photo_bbox=card_photo_bbox, qr_bbox=qr_bbox_tuple
        )
    except Exception as exc:
        logger.warning("PAN signature detection failed: %s", type(exc).__name__)
        sig_bbox = None
        warnings.append("SIGNATURE_DETECTION_FAILED")

    face_match: dict[str, Any] | None = None
    face_match_reason: str | None = None
    qr_photo_available = qr_crop is not None and qr_crop.size > 0

    if not qr_photo_available:
        face_match_reason = "QR_PHOTO_MISSING"
    else:
        try:
            source = card_crop if (card_crop is not None and card_crop.size > 0) else card_image
            raw_fc = face_compare.compare_faces(source, qr_crop, debug_qr=debug_qr)
            if (
                raw_fc.get("status") == "PHOTO_NOT_FOUND"
                and "CARD_FACE_NOT_FOUND" in (raw_fc.get("quality_flags") or [])
                and source is not card_image
            ):
                # Retry SCRFD directly on the full card when the Haar crop missed the face.
                fallback_fc = face_compare.compare_faces(
                    card_image, qr_crop, debug_qr=debug_qr
                )
                if fallback_fc.get("combined") is not None:
                    raw_fc = fallback_fc
                    if card_photo_bbox is None and raw_fc.get("card_bbox"):
                        card_photo_bbox = tuple(int(v) for v in raw_fc["card_bbox"])
            face_match = dict(raw_fc)
            face_match["qr_photo_size"] = effective_qr_size
        except Exception as exc:
            logger.warning("PAN face_compare failed: %s", type(exc).__name__)
            face_match = None
            face_match_reason = f"FACE_COMPARE_ERROR: {type(exc).__name__}"
            warnings.append("FACE_COMPARE_FAILED")

    return {
        "card_photo_bbox": list(card_photo_bbox) if card_photo_bbox is not None else None,
        "qr_photo_available": qr_photo_available,
        "qr_photo_size": effective_qr_size,
        "face_match": face_match,
        "face_match_reason": face_match_reason,
        "signature_bbox": list(sig_bbox) if sig_bbox is not None else None,
        "warnings": warnings,
    }
