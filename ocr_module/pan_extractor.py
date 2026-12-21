"""PAN card field extraction, validation, and photo/signature region detection."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Sequence

import cv2
import numpy as np

from .pan_debug import mask_pan_for_log
from .schemas import (
    BBox,
    ExtractedField,
    OCRToken,
    ReasonCode,
    fix_ocr_digits,
    not_found_field,
    parse_dob,
)

logger = logging.getLogger(__name__)

PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")

ENTITY_TYPES: dict[str, str] = {
    "P": "Individual",
    "C": "Company",
    "H": "Hindu Undivided Family",
    "F": "Firm",
    "A": "Association of Persons",
    "T": "Trust",
    "B": "Body of Individuals",
    "L": "Local Authority",
    "J": "Artificial Juridical Person",
    "G": "Government",
}

_TO_LETTER_MAP = str.maketrans({
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
})
_TO_DIGIT_MAP = str.maketrans({
    "O": "0",
    "o": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "l": "1",
    "Z": "2",
    "S": "5",
    "s": "5",
    "G": "6",
    "B": "8",
})

_PAN_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z0-9]{10})(?![A-Za-z0-9])")
_PAN_CONTEXT_RE = re.compile(r"\b(?:pan|permanent\s+account\s+number|account\s+number)\b", re.I)
_FATHER_LABEL_RE = re.compile(r"father'?s?\s*name|पिता\s*का\s*नाम", re.I)
_NAME_LABEL_RE = re.compile(r"\bname\b|नाम", re.I)
_DOB_LABEL_RE = re.compile(r"date\s+of\s+(?:birth|incorporation)|\bdob\b|\bdoi\b|जन्म\s*तिथि", re.I)
_DATE_RAW_RE = re.compile(r"(?<!\d)([0-9OolISsB]{2}[/\-][0-9OolISsB]{2}[/\-][0-9OolISsB]{4})(?!\d)")
_UPPER_NAME_RE = re.compile(r"^[A-Z][A-Z.]*(?: [A-Z.]+)*$")
_STOP_LABEL_RE = re.compile(
    r"\b(?:income\s+tax|department|govt|government|india|permanent|account|"
    r"number|signature|date\s+of\s+birth|date\s+of\s+incorporation|dob|doi|"
    r"father'?s?\s*name|name)\b",
    re.I,
)
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_pan_candidate(raw: str) -> str:
    """Apply positional OCR fixes: positions 1-5 and 10 -> letters, 6-9 -> digits."""
    compact = re.sub(r"[\s\-]+", "", raw.upper())
    if len(compact) != 10:
        return compact
    prefix = compact[:5].translate(_TO_LETTER_MAP)
    middle = compact[5:9].translate(_TO_DIGIT_MAP)
    suffix = compact[9].translate(_TO_LETTER_MAP)
    return f"{prefix}{middle}{suffix}"


def validate_pan_number(pan: str) -> dict[str, Any]:
    """Validate PAN regex and 4th-char holder type (no checksum verification)."""
    format_ok = bool(PAN_REGEX.match(pan))
    entity_type = pan[3] if len(pan) == 10 else None
    entity_valid = format_ok and entity_type in ENTITY_TYPES
    return {
        "pan_format_ok": format_ok,
        "entity_type": entity_type if entity_valid else None,
        "entity_type_valid": entity_valid,
    }


def check_pan_char5_matches_surname(
    pan: str | None, entity_type: str | None, name: str | None
) -> bool | None:
    """For Individual ('P') PANs, verify 5th char matches the surname initial (soft signal)."""
    if not pan or len(pan) != 10 or entity_type != "P" or not name:
        return None
    words = [w.strip(".") for w in name.strip().upper().split() if w.strip(".")]
    if not words:
        return None
    surname = words[-1]
    if not surname:
        return None
    return pan[4] == surname[0]


def _looks_like_pan_shape(candidate: str, has_context: bool) -> bool:
    """Prevent ordinary 10-letter words like 'DEPARTMENT' from matching PAN."""
    middle = candidate[5:9]
    digit_count = sum(ch.isdigit() for ch in middle)
    if digit_count >= 2:
        return True
    if has_context and digit_count >= 1:
        return True
    return False


def _extract_pan_number(
    tokens: Sequence[OCRToken], min_conf: float
) -> tuple[ExtractedField, dict[str, Any]]:
    invalid_candidate: tuple[float, BBox] | None = None

    for idx, tok in enumerate(tokens):
        has_context = bool(_PAN_CONTEXT_RE.search(tok.text))
        if not has_context and idx > 0:
            has_context = bool(_PAN_CONTEXT_RE.search(tokens[idx - 1].text))

        # Check compact token text (handles OCR spaces like 'ABCDE 1234 F').
        compact_text = re.sub(r"[\s\-]+", "", tok.text)
        search_targets = [tok.text]
        if len(compact_text) == 10 and compact_text != tok.text:
            search_targets.append(compact_text)

        for target in search_targets:
            for match in _PAN_CANDIDATE_RE.finditer(target):
                raw = match.group(1).upper()
                if not _looks_like_pan_shape(raw, has_context):
                    continue
                fixed = normalize_pan_candidate(raw)
                checks = validate_pan_number(fixed)
                if not checks["pan_format_ok"]:
                    invalid_candidate = (tok.conf, tok.bbox)
                    continue
                if tok.conf < min_conf:
                    return (
                        ExtractedField(
                            value=None,
                            conf=tok.conf,
                            bbox=tok.bbox,
                            reason_code=ReasonCode.LOW_CONFIDENCE,
                        ),
                        checks,
                    )
                logger.info("Extracted PAN: %s", mask_pan_for_log(fixed))
                return ExtractedField(value=fixed, conf=tok.conf, bbox=tok.bbox), checks

    if invalid_candidate is not None:
        conf, bbox = invalid_candidate
        return (
            ExtractedField(
                value=None, conf=conf, bbox=bbox, reason_code=ReasonCode.FORMAT_INVALID
            ),
            {"pan_format_ok": False, "entity_type": None, "entity_type_valid": False},
        )
    return (
        not_found_field(),
        {"pan_format_ok": False, "entity_type": None, "entity_type_valid": False},
    )


def _clean_pan_name(raw: str) -> str:
    """Clean extracted PAN name text (letters, spaces, dots) without coercing case."""
    text = re.sub(r"[^A-Za-z.\s]", " ", raw)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def _find_value_for_label(
    tokens: Sequence[OCRToken],
    label_idx: int,
    label_re: re.Pattern[str],
    min_conf: float,
) -> tuple[ExtractedField, bool | None]:
    """Extract value on the same line after label, or on the nearest line below."""
    label_tok = tokens[label_idx]
    matches = list(label_re.finditer(label_tok.text))
    if matches:
        # Take text strictly AFTER the last label match so noisy OCR of the
        # Hindi prefix (e.g. "नाम / Name" misread as "I / Name") is never
        # treated as the cardholder's name.
        inline = label_tok.text[matches[-1].end() :]
        inline = re.sub(r"^[\s:/\-]+", "", inline).strip()
        inline_clean = _clean_pan_name(inline)
        if (
            sum(ch.isalpha() for ch in inline_clean) >= 2
            and not _STOP_LABEL_RE.search(inline_clean)
        ):
            return _finalize_name_field(
                inline_clean, label_tok.conf, label_tok.bbox, min_conf
            )

    label_h = max(1, label_tok.bbox[3] - label_tok.bbox[1])
    candidates: list[tuple[float, OCRToken, str]] = []
    for idx, tok in enumerate(tokens):
        if idx == label_idx:
            continue
        if _STOP_LABEL_RE.search(tok.text) or _DATE_RAW_RE.search(tok.text):
            continue
        if tok.bbox[1] < label_tok.bbox[1] + label_h * 0.2:
            continue
        gap = tok.bbox[1] - label_tok.bbox[3]
        if gap > label_h * 3.5:
            continue
        overlap = max(0, min(tok.bbox[2], label_tok.bbox[2]) - max(tok.bbox[0], label_tok.bbox[0]))
        left_aligned = abs(tok.bbox[0] - label_tok.bbox[0]) <= max(80, label_h * 4)
        if overlap == 0 and not left_aligned:
            continue
        cleaned = _clean_pan_name(tok.text)
        if sum(ch.isalpha() for ch in cleaned) < 2:
            continue
        candidates.append((max(0.0, float(gap)), tok, cleaned))

    if not candidates:
        return not_found_field(), None

    candidates.sort(key=lambda item: item[0])
    _, best_tok, best_text = candidates[0]
    return _finalize_name_field(best_text, best_tok.conf, best_tok.bbox, min_conf)


def _finalize_name_field(
    cleaned_text: str, conf: float, bbox: BBox, min_conf: float
) -> tuple[ExtractedField, bool]:
    """Validate uppercase-letters-and-spaces rule and confidence threshold."""
    if conf < min_conf:
        return (
            ExtractedField(
                value=None,
                conf=conf,
                bbox=bbox,
                reason_code=ReasonCode.LOW_CONFIDENCE,
            ),
            False,
        )
    if not _UPPER_NAME_RE.match(cleaned_text):
        return (
            ExtractedField(
                value=None,
                conf=conf,
                bbox=bbox,
                reason_code=ReasonCode.FORMAT_INVALID,
            ),
            False,
        )
    return ExtractedField(value=cleaned_text, conf=conf, bbox=bbox), True


def _extract_names(
    tokens: Sequence[OCRToken], min_conf: float
) -> tuple[ExtractedField, ExtractedField, bool | None, bool | None]:
    father_idx: int | None = None
    name_idx: int | None = None

    for idx, tok in enumerate(tokens):
        if _FATHER_LABEL_RE.search(tok.text):
            father_idx = idx
            break

    for idx, tok in enumerate(tokens):
        if idx == father_idx or _FATHER_LABEL_RE.search(tok.text) or "पिता" in tok.text:
            continue
        if _NAME_LABEL_RE.search(tok.text):
            name_idx = idx
            break

    name_field, name_ok = (
        _find_value_for_label(tokens, name_idx, _NAME_LABEL_RE, min_conf)
        if name_idx is not None
        else (not_found_field(), None)
    )
    father_field, father_ok = (
        _find_value_for_label(tokens, father_idx, _FATHER_LABEL_RE, min_conf)
        if father_idx is not None
        else (not_found_field(), None)
    )
    return name_field, father_field, name_ok, father_ok


def _extract_dob(
    tokens: Sequence[OCRToken], min_conf: float, today: date | None
) -> tuple[ExtractedField, bool]:
    # Prefer tokens carrying a DOB/DOI label (inline or on previous line).
    ordered: list[OCRToken] = []
    fallback: list[OCRToken] = []
    for idx, tok in enumerate(tokens):
        if not _DATE_RAW_RE.search(tok.text):
            continue
        has_label = bool(_DOB_LABEL_RE.search(tok.text)) or (
            idx > 0 and bool(_DOB_LABEL_RE.search(tokens[idx - 1].text))
        )
        if has_label:
            ordered.append(tok)
        else:
            fallback.append(tok)
    ordered.extend(fallback)

    for tok in ordered:
        match = _DATE_RAW_RE.search(tok.text)
        if not match:
            continue
        fixed = fix_ocr_digits(match.group(1))
        _, _, canonical, valid = parse_dob(fixed, today=today)
        if tok.conf < min_conf:
            return (
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.LOW_CONFIDENCE,
                ),
                False,
            )
        if valid and canonical:
            return ExtractedField(value=canonical, conf=tok.conf, bbox=tok.bbox), True
        return (
            ExtractedField(
                value=None,
                conf=tok.conf,
                bbox=tok.bbox,
                reason_code=ReasonCode.FORMAT_INVALID,
            ),
            False,
        )
    return not_found_field(), False


def _detect_photo_region(image: np.ndarray) -> ExtractedField:
    """Detect rectangular portrait photo region on a PAN card without OCR."""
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
        if not (0.04 <= ratio <= 0.25 and 0.65 <= aspect <= 1.05):
            continue
        # Photo region typically lies in the middle/lower band, away from top header.
        if y < int(h * 0.15):
            continue
        roi = gray[y : y + bh, x : x + bw]
        variance = float(np.std(roi))
        if variance < 18.0:
            continue
        rect_extent = cv2.contourArea(cnt) / max(1.0, area)
        score = min(1.0, 0.5 * rect_extent + 0.5 * min(1.0, variance / 64.0))
        if score > best_score:
            best_score = score
            best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

    if best_bbox is None:
        return not_found_field()
    return ExtractedField(value="DETECTED", conf=best_score, bbox=best_bbox)


def _detect_signature_region(image: np.ndarray, photo_bbox: BBox | None) -> ExtractedField:
    """Detect wide low-density ink signature box on the lower portion of a PAN card."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    card_area = float(h * w)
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
        if photo_bbox is not None:
            inter_w = max(0, min(x + bw, photo_bbox[2]) - max(x, photo_bbox[0]))
            inter_h = max(0, min(y + bh, photo_bbox[3]) - max(y, photo_bbox[1]))
            if inter_w * inter_h > 0:
                continue
        roi = gray[y : y + bh, x : x + bw]
        ink = float(np.mean(roi < 140))
        if not (0.01 <= ink <= 0.40):
            continue
        score = min(1.0, 0.6 + 0.4 * (1.0 - abs(ink - 0.10) / 0.30))
        if score > best_score:
            best_score = score
            best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

    if best_bbox is None:
        return not_found_field()
    return ExtractedField(value="DETECTED", conf=best_score, bbox=best_bbox)


def extract_pan(
    tokens: Sequence[OCRToken],
    image: np.ndarray | None = None,
    *,
    min_conf: float = 0.5,
    today: date | None = None,
) -> tuple[dict[str, ExtractedField], dict[str, Any], list[str]]:
    """Extract PAN card fields, validate standards, and locate photo/signature regions."""
    warnings: list[str] = []
    pan_field, pan_checks = _extract_pan_number(tokens, min_conf)
    name_field, father_field, name_ok, father_ok = _extract_names(tokens, min_conf)
    dob_field, dob_valid = _extract_dob(tokens, min_conf, today)

    pan_value = str(pan_field.value) if isinstance(pan_field.value, str) else None
    name_value = str(name_field.value) if isinstance(name_field.value, str) else None
    char5_match = check_pan_char5_matches_surname(
        pan_value, pan_checks["entity_type"], name_value
    )
    if char5_match is False:
        warnings.append("PAN_CHAR5_SURNAME_MISMATCH")

    if image is not None:
        photo_field = _detect_photo_region(image)
        sig_field = _detect_signature_region(image, photo_field.bbox)
    else:
        photo_field = not_found_field()
        sig_field = not_found_field()

    fields: dict[str, ExtractedField] = {
        "pan_number": pan_field,
        "name": name_field,
        "parent_name": father_field,
        "father_name": father_field,
        "dob": dob_field,
        "photo_region": photo_field,
        "signature_region": sig_field,
    }
    validation: dict[str, Any] = {
        "pan_format_ok": pan_checks["pan_format_ok"],
        "entity_type": pan_checks["entity_type"],
        "entity_type_valid": pan_checks["entity_type_valid"],
        "pan_char5_matches_name": char5_match,
        "dob_valid": dob_valid,
        "name_format_ok": name_ok,
        "parent_name_format_ok": father_ok,
        "father_name_format_ok": father_ok,
    }
    return fields, validation, warnings
