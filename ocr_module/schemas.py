"""Pydantic output schemas and shared normalization/masking helpers."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

BBox = tuple[int, int, int, int]

_OCR_DIGIT_MAP = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "S": "5",
    "s": "5",
    "B": "8",
})

_NON_ALNUM_SPACE_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")
_DOB_DMY_RE = re.compile(r"^(\d{2})[/\-](\d{2})[/\-](\d{4})$")
_DOB_YMD_RE = re.compile(r"^(\d{4})[/\-](\d{2})[/\-](\d{2})$")
_YEAR_RE = re.compile(r"^(\d{4})$")


class DocType(StrEnum):
    """Supported identity document types."""

    AADHAAR = "AADHAAR"
    PAN = "PAN"
    UNKNOWN = "UNKNOWN"


class ReasonCode(StrEnum):
    """Reason codes returned when a field value is null."""

    NOT_FOUND = "NOT_FOUND"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    FORMAT_INVALID = "FORMAT_INVALID"


class OCRToken(BaseModel):
    """Single recognized text segment in image coordinates."""

    text: str
    conf: float
    bbox: BBox
    polygon: list[tuple[float, float]] | None = None


class TransformMeta(BaseModel):
    """Geometry transform applied during preprocessing for bbox inversion."""

    original_shape: tuple[int, int]  # (height, width)
    processed_shape: tuple[int, int]  # (height, width)
    scale: float
    rotation_deg: float
    rotation_matrix: list[list[float]]  # 2x3 deskew matrix
    forward_matrix: list[list[float]]  # 2x3 deskew + scale matrix
    inverse_matrix: list[list[float]]  # 2x3 inverse matrix (processed -> original)

    def map_points_to_original(
        self, points: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Map points from processed-image coordinates back to original-image coordinates."""
        if not points:
            return []
        inv = np.asarray(self.inverse_matrix, dtype=np.float64)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        mapped = cv2.transform(pts, inv).reshape(-1, 2)
        return [(float(x), float(y)) for x, y in mapped]

    def map_bbox_to_original(
        self,
        bbox: BBox | tuple[float, float, float, float],
        polygon: list[tuple[float, float]] | None = None,
    ) -> BBox:
        """Map a processed-image box (or quad polygon) back to clamped original bbox."""
        orig_h, orig_w = self.original_shape
        if polygon and len(polygon) >= 4:
            pts = polygon
        else:
            x1, y1, x2, y2 = bbox
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        mapped = self.map_points_to_original(pts)
        xs = [p[0] for p in mapped]
        ys = [p[1] for p in mapped]
        ix1 = max(0, min(orig_w, int(round(min(xs)))))
        iy1 = max(0, min(orig_h, int(round(min(ys)))))
        ix2 = max(ix1, min(orig_w, int(round(max(xs)))))
        iy2 = max(iy1, min(orig_h, int(round(max(ys)))))
        return (ix1, iy1, ix2, iy2)


class ExtractedField(BaseModel):
    """Extracted document field with confidence, original-image bbox, and null reason."""

    value: str | int | bool | None = None
    conf: float | None = None
    bbox: BBox | None = None
    reason_code: ReasonCode | None = None
    masked: bool | None = None

    def model_dump_compact(self) -> dict[str, Any]:
        """Serialize field while keeping value, conf, bbox, and reason_code explicit."""
        data: dict[str, Any] = {
            "value": self.value,
            "conf": round(self.conf, 4) if self.conf is not None else None,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "reason_code": self.reason_code.value if self.reason_code else None,
        }
        if self.masked is not None:
            data["masked"] = self.masked
        return data


class QRFieldMatch(BaseModel):
    """Comparison result for a single Aadhaar field between OCR and QR payload."""

    ocr: str | None = None
    qr: str | None = None
    status: str  # MATCH | MISMATCH | MISSING | INVALID
    full_uid_compared: bool = False
    score: float | None = None


class QRMismatchEntry(BaseModel):
    """Details of a mismatched Aadhaar field including its OCR bounding box."""

    field: str
    ocr: str | None = None
    qr: str | None = None
    bbox: BBox | None = None
    score: float | None = None


class QRMatchResult(BaseModel):
    """Summary of Aadhaar QR decoding and cross-field matching against OCR."""

    qr_decoded: bool
    qr_format: str | None = None  # SECURE_QR | XML_QR | None
    signature_verified: bool | None = None
    reason: str | None = None
    fields: dict[str, QRFieldMatch] = Field(default_factory=dict)
    overall: str  # ALL_MATCH | MISMATCH | QR_UNAVAILABLE
    mismatched_fields: list[QRMismatchEntry] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Top-level result returned by pipeline.extract()."""

    doc_type: DocType
    fields: dict[str, ExtractedField] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    qr_match: QRMatchResult | None = None
    warnings: list[str] = Field(default_factory=list)

    def to_result_dict(self) -> dict[str, Any]:
        """Serialize pipeline output as plain JSON-compatible dict."""
        payload: dict[str, Any] = {
            "doc_type": self.doc_type.value,
            "fields": {
                name: field.model_dump_compact() for name, field in self.fields.items()
            },
            "validation": self.validation,
            "warnings": self.warnings,
        }
        if self.doc_type == DocType.AADHAAR and self.qr_match is not None:
            qr_dict = self.qr_match.model_dump()
            for entry in qr_dict.get("mismatched_fields", []):
                if entry.get("bbox") is not None:
                    entry["bbox"] = list(entry["bbox"])
            payload["qr_match"] = qr_dict
        return payload


def fix_ocr_digits(text: str) -> str:
    """Apply common OCR character-to-digit fixes (O->0, I/l->1, S->5, B->8)."""
    return text.translate(_OCR_DIGIT_MAP)


def mask_aadhaar(uid: str | None) -> str:
    """Mask an Aadhaar number as 'XXXX XXXX 1234' for safe logging."""
    if not uid:
        return "XXXX XXXX XXXX"
    digits = re.sub(r"\D", "", uid)
    if len(digits) >= 4:
        return f"XXXX XXXX {digits[-4:]}"
    return "XXXX XXXX XXXX"


def mask_pan(pan: str | None) -> str:
    """Mask a PAN identifier as 'ABCDE****F' for safe logging."""
    if not pan:
        return "**********"
    cleaned = re.sub(r"\s+", "", pan.upper())
    if len(cleaned) == 10:
        return f"{cleaned[:5]}****{cleaned[9]}"
    return "**********"


def normalize_name(name: str | None) -> str:
    """Normalize a person name for matching: casefold, strip punctuation and extra spaces."""
    if not name:
        return ""
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", name.casefold())
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_gender(raw: str | None) -> str | None:
    """Normalize English or Hindi gender tokens to MALE, FEMALE, or TRANSGENDER."""
    if not raw:
        return None
    text = raw.strip()
    upper = text.upper()
    if re.search(r"\bTRANSGENDER\b|\bTRANS\b", upper) or any(
        term in text for term in ("ट्रांसजेंडर", "अन्य", "किन्नर")
    ):
        return "TRANSGENDER"
    if re.search(r"\bFEMALE\b", upper) or "महिला" in text or "स्त्री" in text:
        return "FEMALE"
    if re.search(r"\bMALE\b", upper) or "पुरुष" in text:
        return "MALE"
    token = re.sub(r"[^A-Z]", "", upper)
    return {"M": "MALE", "F": "FEMALE", "T": "TRANSGENDER"}.get(token)


def parse_dob(
    raw: str | None,
    *,
    allow_ymd: bool = False,
    allow_year_only: bool = False,
    today: date | None = None,
) -> tuple[date | None, int | None, str | None, bool]:
    """Parse a date or year string and validate it is a real non-future calendar date.

    Returns (parsed_date, year_only, canonical_str, is_valid).
    """
    if not raw:
        return None, None, None, False
    cleaned = raw.strip()
    ref_today = today or date.today()

    dmy = _DOB_DMY_RE.match(cleaned)
    if dmy:
        day, month, year = int(dmy.group(1)), int(dmy.group(2)), int(dmy.group(3))
        return _validate_date_parts(year, month, day, ref_today)

    if allow_ymd:
        ymd = _DOB_YMD_RE.match(cleaned)
        if ymd:
            year, month, day = int(ymd.group(1)), int(ymd.group(2)), int(ymd.group(3))
            return _validate_date_parts(year, month, day, ref_today)

    if allow_year_only:
        ym = _YEAR_RE.match(cleaned)
        if ym:
            year = int(ym.group(1))
            if 1900 <= year <= ref_today.year:
                return None, year, f"{year:04d}", True
            return None, year, None, False

    return None, None, None, False


def _validate_date_parts(
    year: int, month: int, day: int, ref_today: date
) -> tuple[date | None, int | None, str | None, bool]:
    """Validate calendar parts and ensure the date is in [1900-01-01, ref_today]."""
    try:
        parsed = date(year, month, day)
    except ValueError:
        return None, None, None, False
    if parsed.year < 1900 or parsed > ref_today:
        return parsed, None, None, False
    return parsed, None, parsed.strftime("%d/%m/%Y"), True


def union_bbox(bboxes: list[BBox]) -> BBox | None:
    """Compute the enclosing axis-aligned bbox for a non-empty list of bboxes."""
    if not bboxes:
        return None
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def not_found_field() -> ExtractedField:
    """Build a standard missing-field placeholder."""
    return ExtractedField(
        value=None, conf=None, bbox=None, reason_code=ReasonCode.NOT_FOUND
    )
