"""PAN QR detection, multi-decoder preprocessing ladder, and format classification.

Privacy invariant: never log or persist the raw decoded QR string (length only).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_TIME_BUDGET_S = 8.0
_V2_MIN_DIGITS = 501
_DIGITS_ONLY_RE = re.compile(r"^[0-9]+$")
_KV_PAIR_RE = re.compile(r"[A-Za-z][A-Za-z0-9 _'./-]{0,30}\s*[:=]\s*[^\r\n,;|]+")


@dataclass
class QrDecodeResult:
    """Result of locating and decoding a QR code from a PAN card image."""

    status: str  # OK | QR_NOT_PRESENT | QR_NOT_FOUND | QR_DECODE_FAILED | QR_FORMAT_UNSUPPORTED | LIBRARY_ERROR
    payload: str | None = None
    payload_length: int = 0
    version: str | None = None  # v1 | v2 | None
    decoder: str | None = None
    variant: str | None = None
    region: str | None = None
    bbox: tuple[int, int, int, int] | None = None
    elapsed_s: float = 0.0
    attempts: list[str] = field(default_factory=list)
    message: str | None = None


def classify_qr_string(raw: str | None) -> str:
    """Classify decoded QR payload string as 'v2', 'v1', or 'UNKNOWN'."""
    if not raw:
        return "UNKNOWN"
    stripped = raw.strip()
    if not stripped:
        return "UNKNOWN"
    if _DIGITS_ONLY_RE.match(stripped) and len(stripped) >= _V2_MIN_DIGITS:
        return "v2"
    # Printable key-value text (v1 legacy unsigned PAN QR).
    printable_ratio = sum(
        ch.isprintable() or ch in "\r\n\t" for ch in stripped
    ) / float(len(stripped))
    if printable_ratio >= 0.95:
        matches = _KV_PAIR_RE.findall(stripped)
        if len(matches) >= 2:
            return "v1"
    return "UNKNOWN"


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _add_white_border(image: np.ndarray, border_px: int) -> np.ndarray:
    color = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(
        image,
        border_px,
        border_px,
        border_px,
        border_px,
        borderType=cv2.BORDER_CONSTANT,
        value=color,
    )


def _estimate_module_border_px(image: np.ndarray) -> int:
    """Approximate a 4-module white quiet zone from image dimensions."""
    min_dim = min(image.shape[:2])
    return max(12, int(round(min_dim * 0.08)))


def _rotate_with_white_border(image: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round((h * sin) + (w * cos)))
    new_h = int(round((h * cos) + (w * sin)))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _unsharp(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
    return cv2.addWeighted(image, 1.6, blurred, -0.6, 0)


def _clahe(image: np.ndarray) -> np.ndarray:
    gray = _to_gray(image)
    return cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)


def _otsu(image: np.ndarray) -> np.ndarray:
    gray = _to_gray(image)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _adaptive_thresh(image: np.ndarray) -> np.ndarray:
    gray = _to_gray(image)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        7,
    )


def _upscale(image: np.ndarray, factor: int) -> np.ndarray:
    h, w = image.shape[:2]
    # Guard against excessive allocations on already-large crops.
    max_side = 2600
    if max(h, w) * factor > max_side:
        scale = max(1.0, max_side / float(max(h, w)))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(image, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)


def _build_variants(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate preprocessing variants in ladder order."""
    crop_2x = _upscale(crop, 2)
    border_px = _estimate_module_border_px(crop)
    return [
        ("crop_2x", crop_2x),
        ("crop_3x", _upscale(crop, 3)),
        ("crop_4x", _upscale(crop, 4)),
        ("unsharp", _unsharp(crop_2x)),
        ("clahe", _clahe(crop_2x)),
        ("otsu", _otsu(crop_2x)),
        ("adaptive_thresh", _adaptive_thresh(crop_2x)),
        ("rotate_+2", _rotate_with_white_border(crop_2x, 2.0)),
        ("rotate_-2", _rotate_with_white_border(crop_2x, -2.0)),
        ("rotate_+4", _rotate_with_white_border(crop_2x, 4.0)),
        ("rotate_-4", _rotate_with_white_border(crop_2x, -4.0)),
        ("white_border_4mod", _add_white_border(crop_2x, border_px)),
    ]


def _decode_with_zxing(image: np.ndarray) -> str | None:
    try:
        import zxingcpp  # type: ignore
    except ImportError:
        return None
    try:
        results = zxingcpp.read_barcodes(
            image, formats=zxingcpp.BarcodeFormat.QRCode
        )
    except Exception:
        return None
    for item in results:
        text = getattr(item, "text", None)
        if text:
            return text
    return None


def _decode_with_pyzbar(image: np.ndarray) -> str | None:
    try:
        from pyzbar import pyzbar  # type: ignore
    except Exception:
        return None
    try:
        results = pyzbar.decode(image, symbols=[pyzbar.ZBarSymbol.QRCODE])
    except Exception:
        return None
    for item in results:
        raw = getattr(item, "data", b"")
        if raw:
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw.decode("latin-1", errors="replace")
    return None


_WECHAT_INSTANCE: object | None = None
_WECHAT_TRIED = False


def _get_wechat_detector() -> object | None:
    global _WECHAT_INSTANCE, _WECHAT_TRIED
    if not _WECHAT_TRIED:
        _WECHAT_TRIED = True
        creator = getattr(cv2, "wechat_qrcode_WeChatQRCode", None)
        if creator is None:
            return None
        try:
            _WECHAT_INSTANCE = creator()
        except Exception:
            _WECHAT_INSTANCE = None
    return _WECHAT_INSTANCE


def _decode_with_wechat(image: np.ndarray) -> str | None:
    detector = _get_wechat_detector()
    if detector is None:
        return None
    try:
        texts, _points = detector.detectAndDecode(image)  # type: ignore[attr-defined]
    except Exception:
        return None
    for text in texts or ():
        if text:
            return text
    return None


def _points_to_bbox(
    points: np.ndarray | None,
    offset_x: int,
    offset_y: int,
    full_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    if points is None:
        return None
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 4:
        return None
    h, w = full_shape
    x1 = max(0, min(w, int(np.floor(arr[:, 0].min())) + offset_x))
    y1 = max(0, min(h, int(np.floor(arr[:, 1].min())) + offset_y))
    x2 = max(x1, min(w, int(np.ceil(arr[:, 0].max())) + offset_x))
    y2 = max(y1, min(h, int(np.ceil(arr[:, 1].max())) + offset_y))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return (x1, y1, x2, y2)


def _pad_bbox(
    bbox: tuple[int, int, int, int], full_shape: tuple[int, int], frac: float = 0.12
) -> tuple[int, int, int, int]:
    h, w = full_shape
    x1, y1, x2, y2 = bbox
    pad_x = max(8, int(round((x2 - x1) * frac)))
    pad_y = max(8, int(round((y2 - y1) * frac)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    )


def _has_qr_finder_pattern(region: np.ndarray) -> bool:
    """Fast heuristic check for dense/blurred QR-like nested finder squares."""
    if region.size == 0:
        return False
    gray = _to_gray(region)
    # Otsu + nested hierarchy catches standard & slightly blurred QR finder patterns.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) < 3:
        return False
    hier = hierarchy[0]
    nested_squares = 0
    for idx, cnt in enumerate(contours):
        child = int(hier[idx][2])
        if child < 0:
            continue
        grandchild = int(hier[child][2])
        if grandchild < 0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 8 or bh < 8:
            continue
        aspect = bw / float(max(1, bh))
        if 0.65 <= aspect <= 1.5:
            nested_squares += 1
            if nested_squares >= 2:
                return True
    # Secondary heuristic for heavily blurred/downscaled dense QR blocks:
    # high density of alternating transitions in a roughly square compact patch.
    edges = cv2.Canny(gray, 60, 180)
    edge_density = float(np.mean(edges > 0))
    if edge_density >= 0.14:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        econts, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        rh, rw = gray.shape[:2]
        min_area = float(rh * rw) * 0.08
        for cnt in econts:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = float(bw * bh)
            if area < min_area:
                continue
            aspect = bw / float(max(1, bh))
            if 0.72 <= aspect <= 1.38:
                patch_density = float(np.mean(edges[y : y + bh, x : x + bw] > 0))
                if patch_density >= 0.18:
                    return True
    return False


def _detect_qr_regions(
    image: np.ndarray,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Detect QR candidate bboxes via QRCodeDetector then WeChatQRCode.

    Checks the right third (v2) first, then the left third (v1), then full image.
    """
    h, w = image.shape[:2]
    right_x1 = int(round(w * 0.60))
    left_x2 = int(round(w * 0.40))
    search_slices: list[tuple[str, int, int]] = [
        ("right_third", right_x1, w),
        ("left_third", 0, left_x2),
        ("full", 0, w),
    ]

    found: list[tuple[str, tuple[int, int, int, int]]] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    cv_det = cv2.QRCodeDetector()

    for label, x1, x2 in search_slices:
        crop = image[:, x1:x2]
        if crop.size == 0:
            continue
        try:
            ok, pts = cv_det.detect(crop)
        except Exception:
            ok, pts = False, None
        if ok and pts is not None:
            box = _points_to_bbox(pts, x1, 0, (h, w))
            if box is not None and box not in seen_boxes:
                seen_boxes.add(box)
                found.append((label, box))

    if not found:
        wechat = _get_wechat_detector()
        if wechat is not None:
            for label, x1, x2 in search_slices:
                crop = image[:, x1:x2]
                if crop.size == 0:
                    continue
                try:
                    _texts, pts_list = wechat.detectAndDecode(crop)  # type: ignore[attr-defined]
                except Exception:
                    pts_list = None
                if pts_list:
                    for pts in pts_list:
                        box = _points_to_bbox(pts, x1, 0, (h, w))
                        if box is not None and box not in seen_boxes:
                            seen_boxes.add(box)
                            found.append((label, box))

    return found


def _finalize_decoded(
    raw: str,
    *,
    decoder: str,
    variant: str,
    region: str,
    bbox: tuple[int, int, int, int] | None,
    elapsed_s: float,
    attempts: list[str],
) -> QrDecodeResult:
    """Classify decoded payload and log metadata (NEVER the raw string)."""
    cleaned = raw.strip()
    version = classify_qr_string(cleaned)
    length = len(cleaned)
    logger.info(
        "PAN QR decoded: decoder=%s variant=%s region=%s version=%s length=%d elapsed=%.3fs",
        decoder,
        variant,
        region,
        version,
        length,
        elapsed_s,
    )
    if version == "UNKNOWN":
        return QrDecodeResult(
            status="QR_FORMAT_UNSUPPORTED",
            payload=cleaned,
            payload_length=length,
            version=None,
            decoder=decoder,
            variant=variant,
            region=region,
            bbox=bbox,
            elapsed_s=elapsed_s,
            attempts=attempts,
            message=f"Decoded QR payload (length={length}) does not match v1 or v2 PAN format.",
        )
    return QrDecodeResult(
        status="OK",
        payload=cleaned,
        payload_length=length,
        version=version,
        decoder=decoder,
        variant=variant,
        region=region,
        bbox=bbox,
        elapsed_s=elapsed_s,
        attempts=attempts,
    )


def decode_qr_image(
    image_bgr: np.ndarray,
    *,
    time_budget_s: float = DEFAULT_TIME_BUDGET_S,
) -> QrDecodeResult:
    """Locate and decode a PAN card QR code from a BGR/grayscale image.

    Strategy:
    1. FIRST attempt: plain zxing-cpp read on the original image.
    2. Detect QR presence using cv2.QRCodeDetector then WeChatQRCode checking
       right third (v2) and left third (v1). If nothing looks like a QR,
       return QR_NOT_PRESENT (old no-QR layout).
    3. Otherwise run the preprocessing ladder (stopping at first success)
       across decoders zxing-cpp -> pyzbar -> WeChat within time_budget_s.
    """
    if image_bgr is None or image_bgr.size == 0:
        return QrDecodeResult(
            status="QR_NOT_PRESENT",
            message="Empty image supplied for QR decoding.",
        )

    start = time.monotonic()
    deadline = start + max(0.5, float(time_budget_s))
    attempts: list[str] = []
    h, w = image_bgr.shape[:2]

    # Step 1: Plain zxing-cpp on the original image (no preprocessing).
    attempts.append("zxing-cpp:original")
    raw = _decode_with_zxing(image_bgr)
    if raw:
        return _finalize_decoded(
            raw,
            decoder="zxing-cpp",
            variant="original",
            region="full",
            bbox=None,
            elapsed_s=time.monotonic() - start,
            attempts=attempts,
        )

    # Step 2: Detect QR candidate regions (right third v2, left third v1, full).
    detected = _detect_qr_regions(image_bgr)
    candidate_crops: list[tuple[str, tuple[int, int, int, int] | None, np.ndarray]] = []
    has_square_detection = False
    if detected:
        for label, box in detected:
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bh > 0 and 0.72 <= (bw / float(bh)) <= 1.38:
                has_square_detection = True
            padded = _pad_bbox(box, (h, w), frac=0.14)
            crop = image_bgr[padded[1] : padded[3], padded[0] : padded[2]]
            if crop.size > 0:
                candidate_crops.append((label, box, crop))
    if not detected or not has_square_detection:
        # Check fast finder/dense-block heuristic so blurred/rotated QRs (or partial
        # non-square detector boxes) still scan the standard right/left thirds, while
        # old no-QR PAN cards quickly return QR_NOT_PRESENT.
        right_x1 = int(round(w * 0.60))
        left_x2 = int(round(w * 0.40))
        right_crop = image_bgr[:, right_x1:w]
        left_crop = image_bgr[:, 0:left_x2]
        has_right = _has_qr_finder_pattern(right_crop)
        has_left = _has_qr_finder_pattern(left_crop)
        has_full = (
            _has_qr_finder_pattern(image_bgr) if not (has_right or has_left) else False
        )
        if not detected and not (has_right or has_left or has_full):
            elapsed = time.monotonic() - start
            logger.info("PAN QR not present (no QR detected in %.3fs)", elapsed)
            return QrDecodeResult(
                status="QR_NOT_PRESENT",
                elapsed_s=elapsed,
                attempts=attempts,
                message="No QR code detected on PAN card (legacy no-QR layout).",
            )
        if has_right or (detected and not has_square_detection):
            candidate_crops.append(("right_third", (right_x1, 0, w, h), right_crop))
        if has_left:
            candidate_crops.append(("left_third", (0, 0, left_x2, h), left_crop))
        if has_full or not candidate_crops:
            candidate_crops.append(("full", None, image_bgr))

    # Step 3: Ladder — zxing-cpp -> pyzbar -> WeChat across variants within time budget.
    decoders: Sequence[tuple[str, Callable[[np.ndarray], str | None]]] = (
        ("zxing-cpp", _decode_with_zxing),
        ("pyzbar", _decode_with_pyzbar),
        ("WeChat", _decode_with_wechat),
    )

    for region_label, region_bbox, crop in candidate_crops:
        if time.monotonic() >= deadline:
            break
        variants = _build_variants(crop)
        for decoder_name, decoder_fn in decoders:
            if time.monotonic() >= deadline:
                break
            for variant_name, variant_img in variants:
                if time.monotonic() >= deadline:
                    break
                attempt_key = f"{decoder_name}:{variant_name}"
                attempts.append(attempt_key)
                raw = decoder_fn(variant_img)
                if raw:
                    return _finalize_decoded(
                        raw,
                        decoder=decoder_name,
                        variant=variant_name,
                        region=region_label,
                        bbox=region_bbox,
                        elapsed_s=time.monotonic() - start,
                        attempts=attempts,
                    )

    elapsed = time.monotonic() - start
    logger.info(
        "PAN QR decode failed after %d attempts in %.3fs",
        len(attempts),
        elapsed,
    )
    return QrDecodeResult(
        status="QR_DECODE_FAILED",
        elapsed_s=elapsed,
        attempts=attempts,
        bbox=candidate_crops[0][1] if candidate_crops else None,
        region=candidate_crops[0][0] if candidate_crops else None,
        message=f"QR region detected but could not be decoded within {time_budget_s:.1f}s.",
    )
