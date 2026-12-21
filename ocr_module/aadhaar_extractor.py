"""Aadhaar field extraction and standards validation."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Sequence

import numpy as np

from .schemas import (
    BBox,
    ExtractedField,
    OCRToken,
    ReasonCode,
    fix_ocr_digits,
    mask_aadhaar,
    normalize_gender,
    not_found_field,
    parse_dob,
    union_bbox,
)

logger = logging.getLogger(__name__)

# Dihedral group D5 multiplication table for Verhoeff checksum.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_DIGIT_CHAR_CLASS = r"[0-9OolISsB]"
_MASKED_UID_RE = re.compile(
    rf"(?<![A-Za-z0-9])[Xx*]{{4}}[\s\-]*[Xx*]{{4}}[\s\-]*({_DIGIT_CHAR_CLASS}{{4}})(?![A-Za-z0-9])"
)
_VID_16_RE = re.compile(
    rf"(?<![A-Za-z0-9])({_DIGIT_CHAR_CLASS}{{4}}[\s\-]*{_DIGIT_CHAR_CLASS}{{4}}"
    rf"[\s\-]*{_DIGIT_CHAR_CLASS}{{4}}[\s\-]*{_DIGIT_CHAR_CLASS}{{4}})(?![A-Za-z0-9])"
)
_UID_12_RE = re.compile(
    rf"(?<![A-Za-z0-9])({_DIGIT_CHAR_CLASS}{{4}}[\s\-]*{_DIGIT_CHAR_CLASS}{{4}}"
    rf"[\s\-]*{_DIGIT_CHAR_CLASS}{{4}})(?![A-Za-z0-9])"
)
_DOB_LABEL_RE = re.compile(r"\b(?:d\.?\s*o\.?\s*b\.?|date\s+of\s+birth)\b|जन्म\s*तिथि", re.I)
_YOB_LABEL_RE = re.compile(r"\b(?:year\s+of\s+birth|y\.?\s*o\.?\s*b\.?)\b|जन्म\s*वर्ष", re.I)
_DATE_RAW_RE = re.compile(
    rf"(?<!\d)({_DIGIT_CHAR_CLASS}{{2}}[/\-]{_DIGIT_CHAR_CLASS}{{2}}[/\-]{_DIGIT_CHAR_CLASS}{{4}})(?!\d)"
)
_YEAR_RAW_RE = re.compile(rf"(?<!\d)({_DIGIT_CHAR_CLASS}{{4}})(?!\d)")
_NON_DATE_CONTEXT_RE = re.compile(r"\b(?:issue|issued|download|downloaded|generated|print)\b", re.I)
_GENDER_RE = re.compile(
    r"\b(?:transgender|female|male)\b|ट्रांसजेंडर|किन्नर|महिला|पुरुष",
    re.I,
)
_ADDRESS_LABEL_RE = re.compile(r"\baddress\b|पता", re.I)
_ADDRESS_STOP_RE = re.compile(
    r"\b(?:vid|1947|help@|www\.|uidai|enrollment|enrolment|mera\s+aadha{1,2}r)\b", re.I
)
_NAME_EXCLUDE_RE = re.compile(
    r"\b(?:government|govt|india|unique|identification|authority|aadha{1,2}r|"
    r"mera|pehchan|vid|dob|d\.o\.b|date\s+of\s+birth|year\s+of\s+birth|yob|"
    r"male|female|transgender|address|issue|download|generated|enrollment|"
    r"enrolment|help@|www\.|to|father|mother|husband|wife)\b",
    re.I,
)
_GUARDIAN_PREFIX_RE = re.compile(r"^\s*(?:[CSDW]\s*/\s*O|care\s+of)\b", re.I)
_HONORIFIC_PREFIX_RE = re.compile(
    r"^(?:(?:mr|mrs|ms|miss|shri|smt|kumari|km|dr|prof|late)\.?\s+)+", re.I
)
_NON_LATIN_RE = re.compile(r"[^A-Za-z\s.'-]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def verhoeff_validate(number: str) -> bool:
    """Validate a digit string using the Verhoeff checksum algorithm."""
    cleaned = re.sub(r"\s+", "", number)
    if not cleaned or not cleaned.isdigit():
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(cleaned)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def verhoeff_checksum_digit(prefix: str) -> str:
    """Compute the Verhoeff check digit for a numeric prefix."""
    cleaned = re.sub(r"\s+", "", prefix)
    if not cleaned or not cleaned.isdigit():
        raise ValueError("Verhoeff prefix must contain digits only.")
    checksum = 0
    for idx, ch in enumerate(reversed(cleaned)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[checksum])


def _group_digits(digits: str, size: int = 4) -> str:
    """Format digits into space-separated groups of fixed size."""
    return " ".join(digits[i : i + size] for i in range(0, len(digits), size))


def _bbox_center(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _horizontal_overlap_ratio(a: BBox, b: BBox) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1, min(a[2] - a[0], b[2] - b[0]))
    return inter / float(denom)


def _extract_vid(
    tokens: Sequence[OCRToken], min_conf: float
) -> tuple[ExtractedField, set[int]]:
    """Extract optional 16-digit VID and return token indices used."""
    used: set[int] = set()
    for idx, tok in enumerate(tokens):
        match = _VID_16_RE.search(tok.text)
        if not match:
            continue
        has_vid_label = "vid" in tok.text.lower()
        raw_fixed = fix_ocr_digits(re.sub(r"[\s\-]+", "", match.group(1)))
        if len(raw_fixed) != 16 or not raw_fixed.isdigit():
            continue
        # Only claim an unlabeled 16-digit sequence if digits are strongly present.
        raw_compact = re.sub(r"[\s\-]+", "", match.group(1))
        digit_ratio = sum(ch.isdigit() for ch in raw_compact) / 16.0
        if not has_vid_label and digit_ratio < 0.75:
            continue
        used.add(idx)
        if tok.conf < min_conf:
            return (
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.LOW_CONFIDENCE,
                ),
                used,
            )
        return (
            ExtractedField(
                value=_group_digits(raw_fixed, 4),
                conf=tok.conf,
                bbox=tok.bbox,
            ),
            used,
        )
    return not_found_field(), used


def _extract_aadhaar_number(
    tokens: Sequence[OCRToken], vid_indices: set[int], min_conf: float
) -> tuple[ExtractedField, dict[str, bool | None]]:
    """Extract 12-digit or masked Aadhaar UID while excluding 16-digit VID tokens."""
    invalid_candidate: tuple[float, BBox] | None = None

    for idx, tok in enumerate(tokens):
        if idx in vid_indices or "vid" in tok.text.lower():
            continue

        # Check masked Aadhaar format first (XXXX XXXX 1234).
        masked_match = _MASKED_UID_RE.search(tok.text)
        if masked_match:
            last4 = fix_ocr_digits(masked_match.group(1))
            last4_ok = len(last4) == 4 and last4.isdigit()
            if tok.conf < min_conf:
                return (
                    ExtractedField(
                        value=None,
                        conf=tok.conf,
                        bbox=tok.bbox,
                        reason_code=ReasonCode.LOW_CONFIDENCE,
                        masked=True,
                    ),
                    {
                        "uid_format_ok": last4_ok,
                        "uid_first_digit_ok": None,
                        "uid_verhoeff_ok": None,
                        "masked": True,
                        "last4_ok": last4_ok,
                    },
                )
            if not last4_ok:
                invalid_candidate = (tok.conf, tok.bbox)
                continue
            value = f"XXXX XXXX {last4}"
            logger.info("Extracted masked Aadhaar UID: %s", mask_aadhaar(value))
            return (
                ExtractedField(value=value, conf=tok.conf, bbox=tok.bbox, masked=True),
                {
                    "uid_format_ok": True,
                    "uid_first_digit_ok": None,
                    "uid_verhoeff_ok": None,
                    "masked": True,
                    "last4_ok": True,
                },
            )

        # Explicitly reject 16-digit sequences on the line.
        if _VID_16_RE.search(tok.text):
            continue

        uid_match = _UID_12_RE.search(tok.text)
        if not uid_match:
            continue

        raw_compact = re.sub(r"[\s\-]+", "", uid_match.group(1))
        # Guard against matching ordinary 12-letter English words.
        if sum(ch.isdigit() for ch in raw_compact) < 8:
            continue

        fixed = fix_ocr_digits(raw_compact)
        if len(fixed) != 12 or not fixed.isdigit():
            invalid_candidate = (tok.conf, tok.bbox)
            continue

        if tok.conf < min_conf:
            return (
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.LOW_CONFIDENCE,
                    masked=False,
                ),
                {
                    "uid_format_ok": True,
                    "uid_first_digit_ok": fixed[0] in "23456789",
                    "uid_verhoeff_ok": verhoeff_validate(fixed),
                    "masked": False,
                    "last4_ok": True,
                },
            )

        formatted = _group_digits(fixed, 4)
        first_ok = fixed[0] in "23456789"
        verhoeff_ok = verhoeff_validate(fixed)
        logger.info("Extracted Aadhaar UID: %s", mask_aadhaar(formatted))
        return (
            ExtractedField(value=formatted, conf=tok.conf, bbox=tok.bbox, masked=False),
            {
                "uid_format_ok": True,
                "uid_first_digit_ok": first_ok,
                "uid_verhoeff_ok": verhoeff_ok,
                "masked": False,
                "last4_ok": True,
            },
        )

    if invalid_candidate is not None:
        conf, bbox = invalid_candidate
        return (
            ExtractedField(
                value=None, conf=conf, bbox=bbox, reason_code=ReasonCode.FORMAT_INVALID
            ),
            {
                "uid_format_ok": False,
                "uid_first_digit_ok": False,
                "uid_verhoeff_ok": False,
                "masked": False,
                "last4_ok": False,
            },
        )

    return (
        not_found_field(),
        {
            "uid_format_ok": False,
            "uid_first_digit_ok": False,
            "uid_verhoeff_ok": False,
            "masked": False,
            "last4_ok": False,
        },
    )


def _extract_dob_or_yob(
    tokens: Sequence[OCRToken], min_conf: float, today: date | None
) -> tuple[ExtractedField, ExtractedField, bool | None]:
    """Extract DOB or Year of Birth from Aadhaar OCR tokens."""
    # Pass 1: explicit DOB or YOB labeled lines.
    for tok in tokens:
        text = tok.text
        is_yob = bool(_YOB_LABEL_RE.search(text))
        is_dob = bool(_DOB_LABEL_RE.search(text))
        if not (is_yob or is_dob):
            continue

        date_match = _DATE_RAW_RE.search(text)
        if date_match and not is_yob:
            fixed_date = fix_ocr_digits(date_match.group(1))
            _, _, canonical, valid = parse_dob(fixed_date, today=today)
            if tok.conf < min_conf:
                return (
                    ExtractedField(
                        value=None,
                        conf=tok.conf,
                        bbox=tok.bbox,
                        reason_code=ReasonCode.LOW_CONFIDENCE,
                    ),
                    not_found_field(),
                    None,
                )
            if valid and canonical:
                return (
                    ExtractedField(value=canonical, conf=tok.conf, bbox=tok.bbox),
                    not_found_field(),
                    True,
                )
            return (
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.FORMAT_INVALID,
                ),
                not_found_field(),
                False,
            )

        # Year of birth line (or DOB line carrying only a 4-digit year).
        tail = text
        label_match = _YOB_LABEL_RE.search(text) or _DOB_LABEL_RE.search(text)
        if label_match:
            tail = text[label_match.end() :]
        year_match = _YEAR_RAW_RE.search(tail)
        if year_match:
            fixed_year = fix_ocr_digits(year_match.group(1))
            _, _, canonical, valid = parse_dob(
                fixed_year, allow_year_only=True, today=today
            )
            if tok.conf < min_conf:
                return (
                    not_found_field(),
                    ExtractedField(
                        value=None,
                        conf=tok.conf,
                        bbox=tok.bbox,
                        reason_code=ReasonCode.LOW_CONFIDENCE,
                    ),
                    None,
                )
            if valid and canonical:
                return (
                    not_found_field(),
                    ExtractedField(value=canonical, conf=tok.conf, bbox=tok.bbox),
                    True,
                )
            return (
                not_found_field(),
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.FORMAT_INVALID,
                ),
                False,
            )

    # Pass 2: unlabeled full date fallback (excluding print/issue/download dates).
    for tok in tokens:
        if _NON_DATE_CONTEXT_RE.search(tok.text):
            continue
        date_match = _DATE_RAW_RE.search(tok.text)
        if not date_match:
            continue
        fixed_date = fix_ocr_digits(date_match.group(1))
        _, _, canonical, valid = parse_dob(fixed_date, today=today)
        if tok.conf < min_conf:
            return (
                ExtractedField(
                    value=None,
                    conf=tok.conf,
                    bbox=tok.bbox,
                    reason_code=ReasonCode.LOW_CONFIDENCE,
                ),
                not_found_field(),
                None,
            )
        if valid and canonical:
            return (
                ExtractedField(value=canonical, conf=tok.conf, bbox=tok.bbox),
                not_found_field(),
                True,
            )
        return (
            ExtractedField(
                value=None,
                conf=tok.conf,
                bbox=tok.bbox,
                reason_code=ReasonCode.FORMAT_INVALID,
            ),
            not_found_field(),
            False,
        )

    return not_found_field(), not_found_field(), False


def _extract_gender(
    tokens: Sequence[OCRToken], min_conf: float
) -> tuple[ExtractedField, bool]:
    """Extract and normalize gender to MALE, FEMALE, or TRANSGENDER."""
    # Prefer English labels if present on bilingual lines.
    for tok in tokens:
        if not _GENDER_RE.search(tok.text):
            continue
        normalized = normalize_gender(tok.text)
        if normalized is None:
            continue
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
        return ExtractedField(value=normalized, conf=tok.conf, bbox=tok.bbox), True
    return not_found_field(), False


def _clean_latin_name(raw_text: str) -> str:
    """Strip non-Latin scripts, honorific prefixes, and stray punctuation."""
    latin = _NON_LATIN_RE.sub(" ", raw_text)
    latin = _MULTI_SPACE_RE.sub(" ", latin).strip(" .-'")
    latin = _HONORIFIC_PREFIX_RE.sub("", latin).strip(" .-'")
    return _MULTI_SPACE_RE.sub(" ", latin).strip()


def _extract_name(
    tokens: Sequence[OCRToken],
    anchor_bbox: BBox | None,
    min_conf: float,
) -> ExtractedField:
    """Select the holder name line nearest above the DOB/YOB (or gender) bbox."""
    if anchor_bbox is None:
        return not_found_field()

    anchor_cx, anchor_cy = _bbox_center(anchor_bbox)
    anchor_h = max(1, anchor_bbox[3] - anchor_bbox[1])

    candidates: list[tuple[float, OCRToken, str]] = []
    for tok in tokens:
        text = tok.text.strip()
        if not text:
            continue
        if _GUARDIAN_PREFIX_RE.match(text) or _NAME_EXCLUDE_RE.search(text):
            continue
        if any(ch.isdigit() for ch in text):
            continue

        cx, cy = _bbox_center(tok.bbox)
        # Must sit above the DOB/YOB anchor line.
        if cy >= anchor_cy - anchor_h * 0.15:
            continue
        vertical_gap = anchor_bbox[1] - tok.bbox[3]
        if vertical_gap < -anchor_h * 0.5:
            continue

        cleaned = _clean_latin_name(text)
        alpha_chars = sum(ch.isalpha() for ch in cleaned)
        if alpha_chars < 2:
            continue

        # Favor lines vertically nearest above the anchor in the same column.
        overlap = _horizontal_overlap_ratio(tok.bbox, anchor_bbox)
        horiz_penalty = 0.0 if overlap >= 0.25 else abs(cx - anchor_cx) * 0.5
        score = max(0.0, float(vertical_gap)) + horiz_penalty
        candidates.append((score, tok, cleaned))

    if not candidates:
        return not_found_field()

    candidates.sort(key=lambda item: item[0])
    _, best_tok, best_name = candidates[0]
    if best_tok.conf < min_conf:
        return ExtractedField(
            value=None,
            conf=best_tok.conf,
            bbox=best_tok.bbox,
            reason_code=ReasonCode.LOW_CONFIDENCE,
        )
    return ExtractedField(value=best_name, conf=best_tok.conf, bbox=best_tok.bbox)


def _extract_address(tokens: Sequence[OCRToken], min_conf: float) -> ExtractedField:
    """Extract optional back-side address block anchored at the 'Address' label."""
    label_tok: OCRToken | None = None
    for tok in tokens:
        if _ADDRESS_LABEL_RE.search(tok.text):
            label_tok = tok
            break
    if label_tok is None:
        return not_found_field()

    lines: list[OCRToken] = []
    inline = re.sub(r"^.*?(?:\baddress\b|पता)\s*[:\-]?\s*", "", label_tok.text, flags=re.I).strip()
    label_h = max(1, label_tok.bbox[3] - label_tok.bbox[1])

    below = [
        tok
        for tok in tokens
        if tok.bbox[1] > label_tok.bbox[1] + label_h * 0.3
        and tok.bbox[0] <= label_tok.bbox[2] + 200
        and tok.bbox[2] >= label_tok.bbox[0] - 80
    ]
    below.sort(key=lambda t: (t.bbox[1], t.bbox[0]))

    prev_y2 = label_tok.bbox[3]
    for tok in below:
        if _ADDRESS_STOP_RE.search(tok.text) or _UID_12_RE.search(tok.text):
            break
        if tok.bbox[1] - prev_y2 > label_h * 3.0:
            break
        lines.append(tok)
        prev_y2 = tok.bbox[3]

    parts: list[str] = []
    if inline:
        parts.append(inline)
    parts.extend(tok.text.strip() for tok in lines if tok.text.strip())
    if not parts:
        return not_found_field()

    all_tokens = ([label_tok] if inline else []) + lines
    avg_conf = sum(tok.conf for tok in all_tokens) / float(len(all_tokens))
    bbox = union_bbox([tok.bbox for tok in all_tokens])
    address = _MULTI_SPACE_RE.sub(" ", ", ".join(parts)).strip(" ,")
    if avg_conf < min_conf:
        return ExtractedField(
            value=None,
            conf=avg_conf,
            bbox=bbox,
            reason_code=ReasonCode.LOW_CONFIDENCE,
        )
    return ExtractedField(value=address, conf=avg_conf, bbox=bbox)


def extract_aadhaar(
    tokens: Sequence[OCRToken],
    image: np.ndarray | None = None,
    *,
    min_conf: float = 0.5,
    today: date | None = None,
) -> tuple[dict[str, ExtractedField], dict[str, Any], list[str]]:
    """Extract Aadhaar fields and run standards validation.

    Returns (fields, validation, warnings).
    """
    del image  # Reserved for optional layout refinements in future steps.
    warnings: list[str] = []

    vid_field, vid_indices = _extract_vid(tokens, min_conf)
    uid_field, uid_checks = _extract_aadhaar_number(tokens, vid_indices, min_conf)
    dob_field, yob_field, dob_valid = _extract_dob_or_yob(tokens, min_conf, today)
    gender_field, gender_valid = _extract_gender(tokens, min_conf)

    name_anchor = dob_field.bbox or yob_field.bbox or gender_field.bbox
    name_field = _extract_name(tokens, name_anchor, min_conf)
    address_field = _extract_address(tokens, min_conf)

    if uid_checks.get("uid_verhoeff_ok") is False and uid_field.value is not None:
        warnings.append("AADHAAR_VERHOEFF_FAILED")
    if uid_checks.get("uid_first_digit_ok") is False and uid_field.value is not None:
        warnings.append("AADHAAR_FIRST_DIGIT_INVALID")

    fields: dict[str, ExtractedField] = {
        "aadhaar_number": uid_field,
        "name": name_field,
        "dob": dob_field,
        "year_of_birth": yob_field,
        "gender": gender_field,
        "vid": vid_field,
        "address": address_field,
    }
    validation: dict[str, Any] = {
        "uid_format_ok": uid_checks["uid_format_ok"],
        "uid_first_digit_ok": uid_checks["uid_first_digit_ok"],
        "uid_verhoeff_ok": uid_checks["uid_verhoeff_ok"],
        "dob_valid": bool(dob_valid) if dob_valid is not None else False,
        "gender_valid": gender_valid,
        "masked": bool(uid_checks["masked"]),
        "last4_ok": uid_checks["last4_ok"],
    }
    return fields, validation, warnings
