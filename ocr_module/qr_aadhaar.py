"""Aadhaar Secure QR / legacy XML QR decoder and OCR cross-field matcher."""

from __future__ import annotations

import logging
import re
import sys
import xml.etree.ElementTree as ET
import zlib
from datetime import date
from typing import Mapping

import cv2
import numpy as np
from rapidfuzz import fuzz

from .schemas import (
    ExtractedField,
    QRFieldMatch,
    QRMatchResult,
    QRMismatchEntry,
    normalize_gender,
    normalize_name,
    parse_dob,
)

logger = logging.getLogger(__name__)

_DELIMITER = 0xFF
_SIGNATURE_LEN = 256
_VERSION_RE = re.compile(r"^V\d+$")
_VALID_EMAIL_MOBILE_FLAGS = {"0", "1", "2", "3"}

# Verified against UIDAI Secure QR specification (User_manulal_QR_Code_15032019.pdf)
# and pyaadhaar.decode.AadhaarSecureQr:
# - Standard layout (16 fields): email_mobile_status at index 0, referenceid at 1,
#   name at 2, dob at 3, gender at 4, followed by 11 address parts ending at vtc (15).
# - Versioned Vx layout (e.g., V2/V3/V5): version marker ('V2', ...) at index 0,
#   shifting email_mobile_status..vtc right by 1 (17 required fields through vtc).
_BASE_SECURE_FIELDS: tuple[str, ...] = (
    "email_mobile_status",
    "reference_id",
    "name",
    "dob",
    "gender",
    "careof",
    "district",
    "landmark",
    "house",
    "location",
    "pincode",
    "postoffice",
    "state",
    "street",
    "subdistrict",
    "vtc",
)


class SecureQRFormatError(ValueError):
    """Raised when a Secure QR payload violates the expected UIDAI binary layout."""


def _bounded_decode(compressed):
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    data = stream.decompress(compressed, 1024 * 1024)
    if not stream.eof:
        raise zlib.error("Invalid or oversized QR data")
    return data


def _zxing_bbox(barcode: object, w: int, h: int, pad: int = 0) -> list[int] | None:
    pos = getattr(barcode, "position", None)
    if pos is None:
        return None
    corners = (
        getattr(pos, "top_left", None),
        getattr(pos, "top_right", None),
        getattr(pos, "bottom_right", None),
        getattr(pos, "bottom_left", None),
    )
    if not all(c is not None for c in corners):
        return None
    xs = [float(c.x) - pad for c in corners]
    ys = [float(c.y) - pad for c in corners]
    return _clamp_bbox(min(xs), min(ys), max(xs), max(ys), w, h)


def _decode_with_zxing_bbox(image: np.ndarray) -> tuple[str | None, list[int] | None]:
    """Attempt decoding using zxing-cpp and return (text, bbox)."""
    try:
        import zxingcpp  # type: ignore[import-not-found]
    except Exception:
        return None, None
    try:
        barcodes = zxingcpp.read_barcodes(
            image,
            formats=zxingcpp.BarcodeFormat.QRCode,
            try_rotate=True,
            try_downscale=True,
            try_invert=True,
        )
    except Exception:
        return None, None
    h, w = image.shape[:2]
    for bc in barcodes:
        if bc.text:
            return bc.text.strip(), _zxing_bbox(bc, w, h)
    return None, None


def _decode_with_zxing(image: np.ndarray) -> str | None:
    """Attempt decoding using zxing-cpp (handles dense rotated Aadhaar QRs without libzbar)."""
    return _decode_with_zxing_bbox(image)[0]


def _decode_with_pyzbar_bbox(image: np.ndarray) -> tuple[str | None, list[int] | None]:
    """Attempt decoding using pyzbar if installed and libzbar is available."""
    try:
        from pyzbar.pyzbar import decode as zbar_decode  # type: ignore[import-not-found]
    except Exception:
        return None, None
    try:
        symbols = zbar_decode(image)
    except Exception:
        return None, None
    h, w = image.shape[:2]
    for sym in symbols:
        if sym.type == "QRCODE" and sym.data:
            box: list[int] | None = None
            polygon = getattr(sym, "polygon", None)
            if polygon:
                xs = [float(p.x) for p in polygon]
                ys = [float(p.y) for p in polygon]
                box = _clamp_bbox(min(xs), min(ys), max(xs), max(ys), w, h)
            elif getattr(sym, "rect", None) is not None:
                rect = sym.rect
                box = _clamp_bbox(
                    float(rect.left),
                    float(rect.top),
                    float(rect.left + rect.width),
                    float(rect.top + rect.height),
                    w,
                    h,
                )
            return sym.data.decode("utf-8", errors="replace").strip(), box
    return None, None


def _decode_with_pyzbar(image: np.ndarray) -> str | None:
    """Attempt decoding using pyzbar if installed and libzbar is available."""
    return _decode_with_pyzbar_bbox(image)[0]


def _decode_with_opencv_bbox(
    image: np.ndarray, detector: cv2.QRCodeDetector
) -> tuple[str | None, list[int] | None]:
    """Attempt decoding using OpenCV's QRCodeDetector and return (text, bbox)."""
    try:
        data, pts, _straight = detector.detectAndDecode(image)
        if data:
            box: list[int] | None = None
            if pts is not None:
                arr = pts.reshape(-1, 2)
                h, w = image.shape[:2]
                box = _clamp_bbox(
                    float(arr[:, 0].min()),
                    float(arr[:, 1].min()),
                    float(arr[:, 0].max()),
                    float(arr[:, 1].max()),
                    w,
                    h,
                )
            return data.strip(), box
    except (cv2.error, UnicodeDecodeError):
        return None, None
    return None, None


def _decode_with_opencv(image: np.ndarray, detector: cv2.QRCodeDetector) -> str | None:
    """Attempt decoding using OpenCV's QRCodeDetector."""
    return _decode_with_opencv_bbox(image, detector)[0]


def _decode_any_with_bbox(
    image: np.ndarray, detector: cv2.QRCodeDetector
) -> tuple[str | None, list[int] | None]:
    """Try zxing-cpp, then pyzbar (if libzbar installed), then OpenCV."""
    for fn in (
        lambda im: _decode_with_zxing_bbox(im),
        lambda im: _decode_with_pyzbar_bbox(im),
        lambda im: _decode_with_opencv_bbox(im, detector),
    ):
        text, box = fn(image)
        if text:
            return text, box
    return None, None


def _decode_any(image: np.ndarray, detector: cv2.QRCodeDetector) -> str | None:
    """Try zxing-cpp, then pyzbar (if libzbar installed), then OpenCV."""
    return _decode_any_with_bbox(image, detector)[0]


def _add_quiet_zone(image: np.ndarray, pad: int = 24) -> np.ndarray:
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _crop_qr_candidates(gray: np.ndarray) -> list[np.ndarray]:
    """Generate likely Aadhaar QR crops (contour squares + right/left/lower halves)."""
    h, w = gray.shape[:2]
    crops: list[np.ndarray] = [
        gray[int(h * 0.30) :, int(w * 0.45) :],  # typical bottom-right e-Aadhaar QR
        gray[:, int(w * 0.45) :],  # right half (physical Aadhaar back)
        gray[:, : int(w * 0.55)],  # left half (rotated / flipped Aadhaar back)
        gray[int(h * 0.25) :, :],  # lower area
    ]

    # Run contour search on a downscaled copy for speed.
    scale = min(1.0, 800.0 / float(max(h, w)))
    small = (
        cv2.resize(
            gray,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else gray
    )
    binary = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sh, sw = small.shape[:2]
    card_area = float(sh * sw)
    inv_scale = 1.0 / scale
    found = 0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if found >= 4:
            break
        sx, sy, sbw, sbh = cv2.boundingRect(cnt)
        aspect = sbw / float(max(1, sbh))
        area_ratio = float(sbw * sbh) / card_area
        if 0.72 <= aspect <= 1.38 and 0.03 <= area_ratio <= 0.60:
            x = int(sx * inv_scale)
            y = int(sy * inv_scale)
            bw = int(sbw * inv_scale)
            bh = int(sbh * inv_scale)
            margin = max(12, int(min(bw, bh) * 0.12))
            crops.insert(
                0,
                gray[
                    max(0, y - margin) : min(h, y + bh + margin),
                    max(0, x - margin) : min(w, x + bw + margin),
                ],
            )
            found += 1
    return crops


def _preprocess_variants(gray: np.ndarray) -> list[np.ndarray]:
    """Produce bounded-resolution upscale, CLAHE, sharpen, and threshold variants for QR retry."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    # Cap variant size to avoid slow multi-megapixel retries on phone photos.
    if max_side > 1600:
        s = 1600.0 / float(max_side)
        base = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    else:
        base = gray

    padded = _add_quiet_zone(base, pad=20)
    variants: list[np.ndarray] = [padded]

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
    variants.append(clahe)

    sharp_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    variants.append(cv2.filter2D(padded, -1, sharp_kernel))

    if max(padded.shape[:2]) < 1000:
        up = cv2.resize(padded, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        variants.append(up)
        variants.append(cv2.filter2D(up, -1, sharp_kernel))

    adapt = cv2.adaptiveThreshold(
        padded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    variants.append(adapt)
    otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    variants.append(otsu)
    return variants


def detect_and_decode_qr_with_bbox(
    image: np.ndarray,
) -> tuple[str | None, list[int] | None]:
    """Decode QR text and return (payload, bbox) in original image coordinates."""
    detector = cv2.QRCodeDetector()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]

    # 1. Original image fast pass (zxing-cpp / pyzbar / OpenCV).
    decoded, box = _decode_any_with_bbox(gray, detector)
    if decoded:
        return decoded, box
    if image.ndim == 3:
        decoded, box = _decode_any_with_bbox(image, detector)
        if decoded:
            return decoded, box

    # Rectify detected corners before retrying dense, skewed codes.
    try:
        found, corners = detector.detect(gray)
        if found and corners is not None:
            pts = corners.reshape(-1, 2).astype(np.float32)
            det_box = _clamp_bbox(
                float(pts[:, 0].min()),
                float(pts[:, 1].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].max()),
                w,
                h,
            )
            square = np.float32([[0, 0], [599, 0], [599, 599], [0, 599]])
            matrix = cv2.getPerspectiveTransform(pts, square)
            for interpolation in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
                crop = cv2.warpPerspective(gray, matrix, (600, 600), flags=interpolation)
                decoded = _decode_with_zxing(_add_quiet_zone(crop, 40))
                if decoded:
                    return decoded, det_box
    except cv2.error:
        pass

    # 2. Cropped candidate regions first (dense back-side QRs decode much better when cropped).
    sharp_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    clahe_op = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    for crop in _crop_qr_candidates(gray):
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            continue
        padded = _add_quiet_zone(crop, pad=20)
        decoded = _decode_any(padded, detector)
        if decoded:
            return decoded, None
        # Enhanced crop retries across all available decoders.
        crop_clahe = clahe_op.apply(padded)
        crop_variants = [
            crop_clahe,
            cv2.filter2D(padded, -1, sharp_kernel),
            cv2.adaptiveThreshold(
                padded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
            ),
            cv2.threshold(crop_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        ]
        if max(padded.shape[:2]) < 700:
            crop_up = cv2.resize(
                padded, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
            )
            crop_variants.insert(0, crop_up)
            crop_variants.insert(1, cv2.filter2D(crop_up, -1, sharp_kernel))
        for variant in crop_variants:
            decoded = _decode_any(variant, detector)
            if decoded:
                return decoded, None

    # 3. Full-image enhanced variants (bounded resolution).
    for variant in _preprocess_variants(gray):
        decoded = _decode_any(variant, detector)
        if decoded:
            return decoded, None

    return None, None


def detect_and_decode_qr(image: np.ndarray) -> str | None:
    """Decode QR text from the original image, retrying crops and enhancement variants."""
    return detect_and_decode_qr_with_bbox(image)[0]


def _clamp_bbox(
    x1: float, y1: float, x2: float, y2: float, w: int, h: int
) -> list[int] | None:
    cx1 = max(0, min(w, int(round(min(x1, x2)))))
    cy1 = max(0, min(h, int(round(min(y1, y2)))))
    cx2 = max(0, min(w, int(round(max(x1, x2)))))
    cy2 = max(0, min(h, int(round(max(y1, y2)))))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return [cx1, cy1, cx2, cy2]


def _detect_bbox_single(gray: np.ndarray, pad: int = 0) -> list[int] | None:
    h, w = gray.shape[:2]
    src = _add_quiet_zone(gray, pad) if pad > 0 else gray
    try:
        detector = cv2.QRCodeDetector()
        ok, points = detector.detect(src)
        if ok and points is not None:
            pts = points.reshape(-1, 2)
            box = _clamp_bbox(
                float(pts[:, 0].min()) - pad,
                float(pts[:, 1].min()) - pad,
                float(pts[:, 0].max()) - pad,
                float(pts[:, 1].max()) - pad,
                w,
                h,
            )
            if box is not None:
                return box
    except cv2.error:
        pass
    try:
        import zxingcpp  # type: ignore[import-not-found]

        barcodes = zxingcpp.read_barcodes(
            src,
            formats=zxingcpp.BarcodeFormat.QRCode,
            try_rotate=True,
            try_downscale=True,
            try_invert=True,
        )
        for bc in barcodes:
            pos = getattr(bc, "position", None)
            if pos is None:
                continue
            corners = (
                getattr(pos, "top_left", None),
                getattr(pos, "top_right", None),
                getattr(pos, "bottom_right", None),
                getattr(pos, "bottom_left", None),
            )
            if all(c is not None for c in corners):
                xs = [float(c.x) - pad for c in corners]
                ys = [float(c.y) - pad for c in corners]
                box = _clamp_bbox(min(xs), min(ys), max(xs), max(ys), w, h)
                if box is not None:
                    return box
    except Exception:
        pass
    try:
        from pyzbar.pyzbar import decode as zbar_decode  # type: ignore[import-not-found]

        for sym in zbar_decode(src):
            if sym.type != "QRCODE":
                continue
            polygon = getattr(sym, "polygon", None)
            if polygon:
                xs = [float(p.x) - pad for p in polygon]
                ys = [float(p.y) - pad for p in polygon]
                box = _clamp_bbox(min(xs), min(ys), max(xs), max(ys), w, h)
                if box is not None:
                    return box
            rect = getattr(sym, "rect", None)
            if rect is not None:
                box = _clamp_bbox(
                    float(rect.left) - pad,
                    float(rect.top) - pad,
                    float(rect.left + rect.width) - pad,
                    float(rect.top + rect.height) - pad,
                    w,
                    h,
                )
                if box is not None:
                    return box
    except Exception:
        pass
    return None


def detect_qr_bbox(image: np.ndarray) -> list[int] | None:
    """Locate an Aadhaar QR bounding box [x1, y1, x2, y2] in original image coordinates."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    box = _detect_bbox_single(gray, pad=0)
    if box is not None:
        return box
    # Retry common Aadhaar QR regions so dense/small codes still map back to image coords.
    regions = (
        (int(w * 0.45), int(h * 0.30), w, h),
        (int(w * 0.45), 0, w, h),
        (0, 0, int(w * 0.55), h),
        (0, int(h * 0.25), w, h),
    )
    for x0, y0, x1, y1 in regions:
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            continue
        sub = _detect_bbox_single(crop, pad=20)
        if sub is not None:
            mapped = _clamp_bbox(sub[0] + x0, sub[1] + y0, sub[2] + x0, sub[3] + y0, w, h)
            if mapped is not None:
                return mapped
    return None


def _split_first_n_fields(buffer: bytes, count: int) -> list[bytes]:
    """Split only the first `count` 0xFF-delimited fields so photo bytes are untouched."""
    fields: list[bytes] = []
    start = 0
    limit = len(buffer)
    for idx in range(count):
        delim_pos = buffer.find(bytes([_DELIMITER]), start, limit)
        if delim_pos == -1:
            raise SecureQRFormatError(
                f"Expected {count} text fields delimited by 0xFF before photo/signature, "
                f"but delimiter #{idx + 1} was missing (payload length={len(buffer)} bytes)."
            )
        fields.append(buffer[start:delim_pos])
        start = delim_pos + 1
    return fields


_MAX_QR_DECIMAL_DIGITS = 20000


def _decimal_qr_to_bytes(cleaned: str) -> bytes:
    """Convert a large base-10 Secure QR payload to big-endian bytes.

    Real UIDAI Secure QRs with embedded JPEG2000 photos commonly exceed Python's
    default 4300-digit int() limit, so we temporarily raise the cap up to a safe bound.
    """
    if len(cleaned) > _MAX_QR_DECIMAL_DIGITS:
        raise SecureQRFormatError(
            f"Secure QR decimal payload too large ({len(cleaned)} digits > {_MAX_QR_DECIMAL_DIGITS})."
        )
    old_limit = sys.get_int_max_str_digits()
    try:
        if old_limit != 0 and len(cleaned) > old_limit:
            sys.set_int_max_str_digits(max(old_limit, len(cleaned) + 64))
        big_int = int(cleaned)
    finally:
        if sys.get_int_max_str_digits() != old_limit:
            sys.set_int_max_str_digits(old_limit)
    byte_len = max(1, (big_int.bit_length() + 7) // 8)
    return big_int.to_bytes(byte_len, byteorder="big")


def parse_secure_qr(
    payload: str, *, today: date | None = None
) -> dict[str, str | None]:
    """Decode and parse a UIDAI Aadhaar Secure QR decimal-integer payload.

    Extracts only matching fields (name, dob, gender, reference_id, last4, postal PIN) and ignores
    embedded photo bytes and trailing signature bytes.
    """
    cleaned = payload.strip()
    if not cleaned.isdigit():
        raise SecureQRFormatError("Secure QR payload must be a base-10 integer string.")

    compressed = _decimal_qr_to_bytes(cleaned)

    try:
        decompressed = _bounded_decode(compressed)
    except zlib.error as exc:
        raise SecureQRFormatError(
            f"Failed to gzip-decompress Secure QR payload: {exc}"
        ) from exc

    if len(decompressed) <= _SIGNATURE_LEN:
        raise SecureQRFormatError(
            f"Decompressed Secure QR payload is too short ({len(decompressed)} bytes); "
            f"expected > {_SIGNATURE_LEN} bytes including RSA signature."
        )

    # Exclude trailing 256-byte RSA-2048 signature from text-field parsing.
    # TODO: Verify trailing 256-byte RSA-2048 signature against UIDAI public certificate
    # (SHA256withRSA) over decompressed[:-256].
    body = decompressed[:-_SIGNATURE_LEN]

    first_delim = body.find(bytes([_DELIMITER]))
    if first_delim == -1:
        raise SecureQRFormatError("Secure QR payload contains no 0xFF delimiters.")

    first_token = body[:first_delim].decode("ISO-8859-1", errors="strict")
    if _VERSION_RE.match(first_token):
        schema_fields = ("version",) + _BASE_SECURE_FIELDS
    else:
        schema_fields = _BASE_SECURE_FIELDS

    raw_parts = _split_first_n_fields(body, len(schema_fields))
    decoded_map = {
        key: part.decode("ISO-8859-1").strip()
        for key, part in zip(schema_fields, raw_parts)
    }

    flag = decoded_map.get("email_mobile_status", "")
    if flag not in _VALID_EMAIL_MOBILE_FLAGS:
        raise SecureQRFormatError(
            f"Unexpected Secure QR email/mobile indicator {flag!r}; expected one of "
            f"{sorted(_VALID_EMAIL_MOBILE_FLAGS)}. Layout may not match UIDAI specification."
        )

    reference_id = decoded_map.get("reference_id", "")
    if len(reference_id) < 4 or not reference_id[:4].isdigit():
        raise SecureQRFormatError(
            f"Unexpected Secure QR reference_id {reference_id!r}; expected first 4 chars "
            "to be digits representing the last 4 digits of Aadhaar."
        )

    raw_gender = decoded_map.get("gender", "")
    norm_gender = normalize_gender(raw_gender) if raw_gender else None
    if raw_gender and norm_gender is None:
        raise SecureQRFormatError(f"Unexpected Secure QR gender value {raw_gender!r}.")

    raw_dob = decoded_map.get("dob", "")
    if raw_dob:
        _dt, _yr, _canon, ok = parse_dob(
            raw_dob, allow_ymd=True, allow_year_only=True, today=today
        )
        if not ok:
            raise SecureQRFormatError(
                f"Unexpected Secure QR dob value {raw_dob!r}; failed calendar date check."
            )

    return {
        "name": decoded_map.get("name") or None,
        "dob": raw_dob or None,
        "gender": norm_gender,
        "reference_id": reference_id,
        "last4": reference_id[:4],
        "pincode": decoded_map.get("pincode") or None,
    }


def _try_decode_image_bytes(blob: bytes) -> np.ndarray | None:
    """Decode JPEG2000/JPEG bytes into BGR ndarray, or return None on failure."""
    if len(blob) < 16:
        return None
    try:
        from io import BytesIO
        from PIL import Image

        with Image.open(BytesIO(blob)) as pil_img:
            if max(pil_img.size) > 2048:
                return None
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _looks_like_image_header(blob: bytes) -> bool:
    """Check JPEG2000 (JP2/J2K) or JPEG magic signatures."""
    return (
        blob.startswith(b"\x00\x00\x00\x0cjP  ")
        or blob.startswith(b"\xff\x4f\xff\x51")
        or blob.startswith(b"\xff\xd8\xff")
    )


def extract_secure_qr_photo(payload: str) -> np.ndarray | None:
    """Extract the embedded portrait photo from a UIDAI Secure QR payload.

    Returns a BGR numpy array if a valid JPEG2000/JPEG image is embedded, else None.
    Never logs raw photo bytes or signature bytes.
    """
    cleaned = payload.strip()
    if not cleaned.isdigit():
        return None

    try:
        compressed = _decimal_qr_to_bytes(cleaned)
        decompressed = _bounded_decode(compressed)
    except (SecureQRFormatError, zlib.error):
        return None

    if len(decompressed) <= _SIGNATURE_LEN:
        return None

    body = decompressed[:-_SIGNATURE_LEN]
    first_delim = body.find(bytes([_DELIMITER]))
    if first_delim == -1:
        return None

    first_token = body[:first_delim].decode("ISO-8859-1", errors="ignore")
    is_versioned = bool(_VERSION_RE.match(first_token))
    schema_fields = (
        ("version",) + _BASE_SECURE_FIELDS if is_versioned else _BASE_SECURE_FIELDS
    )

    # Walk past the required text fields strictly (never split the whole buffer on 0xFF).
    start = 0
    raw_parts: list[bytes] = []
    for _ in range(len(schema_fields)):
        delim_pos = body.find(bytes([_DELIMITER]), start)
        if delim_pos == -1:
            return None
        raw_parts.append(body[start:delim_pos])
        start = delim_pos + 1

    # Versioned Vx payloads often include one extra short text field (last 4 mobile digits)
    # before the photo stream. Advance only if bytes don't already start with an image header.
    if is_versioned and not _looks_like_image_header(body[start : start + 12]):
        next_delim = body.find(bytes([_DELIMITER]), start, min(len(body), start + 24))
        if next_delim != -1:
            start = next_delim + 1

    flag_idx = 1 if is_versioned else 0
    flag = raw_parts[flag_idx].decode("ISO-8859-1", errors="ignore").strip()
    hash_tail = 0
    if not is_versioned:
        hash_tail = 64 if flag == "3" else (32 if flag in {"1", "2"} else 0)

    candidate_slices = [body[start : len(body) - hash_tail if hash_tail else len(body)]]
    if hash_tail:
        candidate_slices.append(body[start:])

    for blob in candidate_slices:
        # Also handle optional small marker bytes before JP2/J2K/JPEG magic header.
        decoded = _try_decode_image_bytes(blob)
        if decoded is not None:
            return decoded
        for magic in (b"\x00\x00\x00\x0cjP  ", b"\xff\x4f\xff\x51", b"\xff\xd8\xff"):
            idx = blob.find(magic, 0, min(len(blob), 64))
            if idx != -1:
                decoded = _try_decode_image_bytes(blob[idx:])
                if decoded is not None:
                    return decoded
    return None


def _xml_attributes(payload: str) -> dict[str, str]:
    """Parse legacy UIDAI XML QR (<PrintLetterBarcodeData ... />)."""
    cleaned = payload.strip()
    upper = cleaned.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise SecureQRFormatError(
            "Rejected unsafe XML QR containing DTD/ENTITY declaration."
        )
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError as exc:
        raise SecureQRFormatError(f"Malformed legacy XML QR: {exc}") from exc

    return {k.lower(): v.strip() for k, v in root.attrib.items()}


def parse_legacy_xml_qr(payload: str) -> dict[str, str | None]:
    attrs = _xml_attributes(payload)
    uid_raw = attrs.get("uid", "")
    uid_digits = re.sub(r"\D", "", uid_raw)
    last4 = uid_digits[-4:] if len(uid_digits) >= 4 else None
    dob_val = attrs.get("dob") or attrs.get("yob") or None
    gender_val = normalize_gender(attrs.get("gender"))

    return {
        "name": attrs.get("name") or None,
        "dob": dob_val,
        "gender": gender_val,
        "reference_id": None,
        "last4": last4,
        "pincode": attrs.get("pc") or attrs.get("pincode") or None,
    }


def parse_aadhaar_qr_payload(
    payload: str, *, today: date | None = None
) -> tuple[str, dict[str, str | None]]:
    """Detect QR format (SECURE_QR vs XML_QR) and extract matching fields."""
    stripped = payload.strip()
    if stripped.startswith("<"):
        return "XML_QR", parse_legacy_xml_qr(stripped)
    if stripped.isdigit():
        return "SECURE_QR", parse_secure_qr(stripped, today=today)
    raise SecureQRFormatError(
        "QR payload is neither numeric Secure QR nor legacy XML QR."
    )


def _match_name(ocr_name: str | None, qr_name: str | None) -> QRFieldMatch:
    if not qr_name:
        return QRFieldMatch(ocr=ocr_name, qr=None, status="MISSING", score=None)
    if not ocr_name:
        return QRFieldMatch(ocr=None, qr=qr_name, status="MISSING", score=None)

    ocr_norm = normalize_name(ocr_name)
    qr_norm = normalize_name(qr_name)
    if not ocr_norm or not qr_norm:
        return QRFieldMatch(ocr=ocr_name, qr=qr_name, status="INVALID", score=None)
    if ocr_norm == qr_norm:
        return QRFieldMatch(ocr=ocr_name, qr=qr_name, status="MATCH", score=100.0)

    score = float(fuzz.ratio(ocr_norm, qr_norm))
    rounded = round(score, 2)
    status = "MISMATCH"
    return QRFieldMatch(ocr=ocr_name, qr=qr_name, status=status, score=rounded)


def _match_dob(
    ocr_dob: str | None,
    ocr_yob: str | None,
    qr_dob: str | None,
    *,
    today: date | None = None,
) -> QRFieldMatch:
    ocr_display = ocr_dob or ocr_yob
    if not qr_dob:
        return QRFieldMatch(ocr=ocr_display, qr=None, status="MISSING", score=None)
    if not ocr_display:
        return QRFieldMatch(ocr=None, qr=qr_dob, status="MISSING", score=None)

    ocr_date, ocr_year, _oc, ocr_ok = parse_dob(
        ocr_display, allow_ymd=True, allow_year_only=True, today=today
    )
    qr_date, qr_year, _qc, qr_ok = parse_dob(
        qr_dob, allow_ymd=True, allow_year_only=True, today=today
    )
    if not (ocr_ok and qr_ok):
        return QRFieldMatch(ocr=ocr_display, qr=qr_dob, status="INVALID", score=None)

    if ocr_date is not None and qr_date is not None:
        matched = ocr_date == qr_date
        return QRFieldMatch(
            ocr=ocr_display,
            qr=qr_dob,
            status="MATCH" if matched else "MISMATCH",
            score=100.0 if matched else 0.0,
        )

    # One or both sides carry only a year -> compare years.
    eff_ocr_year = ocr_date.year if ocr_date is not None else ocr_year
    eff_qr_year = qr_date.year if qr_date is not None else qr_year
    matched = eff_ocr_year is not None and eff_ocr_year == eff_qr_year
    return QRFieldMatch(
        ocr=ocr_display,
        qr=qr_dob,
        status="MATCH" if matched else "MISMATCH",
        score=100.0 if matched else 0.0,
    )


def _match_gender(ocr_gender: str | None, qr_gender: str | None) -> QRFieldMatch:
    if not qr_gender:
        return QRFieldMatch(ocr=ocr_gender, qr=None, status="MISSING", score=None)
    if not ocr_gender:
        return QRFieldMatch(ocr=None, qr=qr_gender, status="MISSING", score=None)
    norm_ocr = normalize_gender(ocr_gender)
    norm_qr = normalize_gender(qr_gender)
    if not norm_ocr or not norm_qr:
        return QRFieldMatch(ocr=ocr_gender, qr=qr_gender, status="INVALID", score=None)
    matched = norm_ocr == norm_qr
    return QRFieldMatch(
        ocr=norm_ocr or ocr_gender,
        qr=norm_qr or qr_gender,
        status="MATCH" if matched else "MISMATCH",
        score=100.0 if matched else 0.0,
    )


def _match_last4(ocr_uid: str | None, qr_last4: str | None) -> QRFieldMatch:
    ocr_digits = re.sub(r"\D", "", ocr_uid or "")
    ocr_last4 = ocr_digits[-4:] if len(ocr_digits) >= 4 else None
    if not qr_last4:
        return QRFieldMatch(ocr=ocr_last4, qr=None, status="MISSING", score=None)
    if not ocr_last4:
        return QRFieldMatch(ocr=None, qr=qr_last4, status="MISSING", score=None)
    if not re.fullmatch(r"[0-9]{4}", qr_last4):
        return QRFieldMatch(ocr=ocr_last4, qr=None, status="INVALID", score=None)
    matched = ocr_last4 == qr_last4
    return QRFieldMatch(
        ocr=ocr_last4,
        qr=qr_last4,
        status="MATCH" if matched else "MISMATCH",
        score=100.0 if matched else 0.0,
    )


def match_qr_against_ocr(
    qr_fields: Mapping[str, str | None],
    ocr_fields: Mapping[str, ExtractedField],
    *,
    qr_format: str,
    xml_payload: str | None = None,
    today: date | None = None,
    debug_qr: bool | None = None,
) -> QRMatchResult:
    """Compare decoded QR fields against OCR ExtractedFields."""
    name_field = ocr_fields.get("name")
    dob_field = ocr_fields.get("dob")
    yob_field = ocr_fields.get("year_of_birth")
    gender_field = ocr_fields.get("gender")
    uid_field = ocr_fields.get("aadhaar_number")

    ocr_name = str(name_field.value) if name_field and name_field.value else None
    ocr_dob = str(dob_field.value) if dob_field and dob_field.value else None
    ocr_yob = str(yob_field.value) if yob_field and yob_field.value else None
    ocr_gender = (
        str(gender_field.value) if gender_field and gender_field.value else None
    )
    ocr_uid = str(uid_field.value) if uid_field and uid_field.value else None

    matches: dict[str, QRFieldMatch] = {
        "name": _match_name(ocr_name, qr_fields.get("name")),
        "dob": _match_dob(ocr_dob, ocr_yob, qr_fields.get("dob"), today=today),
        "gender": _match_gender(ocr_gender, qr_fields.get("gender")),
        "last4": _match_last4(ocr_uid, qr_fields.get("last4")),
    }

    # Legacy XML may carry the complete number. Only the endings leave this function.
    if qr_format == "XML_QR" and xml_payload and ocr_uid:
        printed = re.sub(r"\s", "", ocr_uid)
        encoded = re.sub(r"\s", "", _xml_attributes(xml_payload).get("uid", ""))
        if all(re.fullmatch(r"[0-9]{12}", n) for n in (printed, encoded)):
            matches["last4"].full_uid_compared = True
            matches["last4"].status = "MATCH" if printed == encoded else "MISMATCH"
            matches["last4"].score = 100.0 if printed == encoded else 0.0

    # Require an unambiguous six-digit PIN from the extracted address.
    address = ocr_fields.get("address")
    pin = qr_fields.get("pincode") or ""
    if address and address.value and re.fullmatch(r"[1-9][0-9]{5}", pin):
        codes = set(re.findall(r"(?<![0-9])[1-9][0-9]{5}(?![0-9])", str(address.value)))
        if len(codes) == 1:
            code = codes.pop()
            matches["pincode"] = QRFieldMatch(
                ocr=code, qr=pin, status="MATCH" if code == pin else "MISMATCH"
            )

    bbox_lookup = {
        "pincode": address.bbox if address else None,
        "name": name_field.bbox if name_field else None,
        "dob": (
            dob_field.bbox
            if dob_field and dob_field.bbox
            else (yob_field.bbox if yob_field else None)
        ),
        "gender": gender_field.bbox if gender_field else None,
        "last4": uid_field.bbox if uid_field else None,
    }

    mismatched: list[QRMismatchEntry] = []
    for key, fm in matches.items():
        if fm.status == "MISMATCH":
            mismatched.append(
                QRMismatchEntry(
                    field=key,
                    ocr=fm.ocr,
                    qr=fm.qr,
                    bbox=bbox_lookup.get(key),
                    score=fm.score,
                )
            )

    has_compared = any(fm.status in {"MATCH", "MISMATCH"} for fm in matches.values())
    if mismatched:
        overall = "MISMATCH"
        reason = None
    elif all(m.status == "MATCH" for m in matches.values()):
        overall = "ALL_MATCH"
        reason = None
    elif has_compared:
        overall, reason = "PARTIAL", "INCOMPLETE_FIELDS"
    else:
        overall = "QR_UNAVAILABLE"
        reason = "QR_FIELDS_EMPTY"

    # TODO: Populate signature_verified once UIDAI public-key RSA verification is implemented.
    result = QRMatchResult(
        qr_decoded=True,
        qr_format=qr_format,
        signature_verified=None,
        reason=reason,
        fields=matches,
        overall=overall,
        mismatched_fields=mismatched,
    )
    return result


def verify_aadhaar_qr(
    image: np.ndarray,
    ocr_fields: Mapping[str, ExtractedField],
    *,
    today: date | None = None,
    debug_qr: bool | None = None,
) -> QRMatchResult:
    """Detect, decode, parse Aadhaar QR from image and compare against OCR fields."""
    raw_payload = detect_and_decode_qr(image)
    if not raw_payload:
        return QRMatchResult(
            qr_decoded=False,
            signature_verified=None,
            reason="QR_NOT_FOUND",
            overall="QR_UNAVAILABLE",
        )

    try:
        qr_format, qr_fields = parse_aadhaar_qr_payload(raw_payload, today=today)
    except SecureQRFormatError as exc:
        logger.warning("Aadhaar QR decode failed.")
        return QRMatchResult(
            qr_decoded=False,
            signature_verified=None,
            reason=f"QR_PARSE_ERROR: {exc}",
            overall="QR_UNAVAILABLE",
        )

    return match_qr_against_ocr(
        qr_fields,
        ocr_fields,
        qr_format=qr_format,
        xml_payload=raw_payload if qr_format == "XML_QR" else None,
        today=today,
        debug_qr=debug_qr,
    )
