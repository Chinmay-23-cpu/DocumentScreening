"""Cross-field comparison between PAN OCR fields and decoded QR payload."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from rapidfuzz import fuzz

from .pan_qr_adapter import PanQrResult
from .schemas import ExtractedField, normalize_name, parse_dob

_FUZZY_THRESHOLD = 90.0
_UNAVAILABLE_STATUSES = {
    "QR_NOT_PRESENT",
    "QR_NOT_FOUND",
    "QR_DECODE_FAILED",
    "LIBRARY_ERROR",
}


def _field_val_bbox(
    ocr_fields: dict[str, ExtractedField], *keys: str
) -> tuple[str | None, list[int] | None]:
    for key in keys:
        field = ocr_fields.get(key)
        if field is None:
            continue
        val = str(field.value).strip() if isinstance(field.value, str) and field.value.strip() else None
        bbox = list(field.bbox) if field.bbox is not None else None
        if val is not None or bbox is not None:
            return val, bbox
    return None, None


def _compare_pan(
    ocr_val: str | None, qr_val: str | None, ocr_bbox: list[int] | None
) -> dict[str, Any]:
    if not ocr_val or not qr_val:
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MISSING",
            "score": None,
            "ocr_bbox": ocr_bbox,
        }
    clean_ocr = re.sub(r"[\s\-]+", "", ocr_val).upper()
    clean_qr = re.sub(r"[\s\-]+", "", qr_val).upper()
    if clean_ocr == clean_qr:
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MATCH",
            "score": 100.0,
            "ocr_bbox": ocr_bbox,
        }
    return {
        "ocr": ocr_val,
        "qr": qr_val,
        "status": "MISMATCH",
        "score": 0.0,
        "ocr_bbox": ocr_bbox,
    }


def _compare_name(
    ocr_val: str | None, qr_val: str | None, ocr_bbox: list[int] | None
) -> dict[str, Any]:
    if not ocr_val or not qr_val:
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MISSING",
            "score": None,
            "ocr_bbox": ocr_bbox,
        }
    norm_ocr = normalize_name(ocr_val)
    norm_qr = normalize_name(qr_val)
    if norm_ocr and norm_ocr == norm_qr:
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MATCH",
            "score": 100.0,
            "ocr_bbox": ocr_bbox,
        }
    score = round(float(fuzz.ratio(norm_ocr, norm_qr)), 1)
    status = "FUZZY_MATCH" if score >= _FUZZY_THRESHOLD else "MISMATCH"
    return {
        "ocr": ocr_val,
        "qr": qr_val,
        "status": status,
        "score": score,
        "ocr_bbox": ocr_bbox,
    }


def _compare_dob(
    ocr_val: str | None,
    qr_val: str | None,
    ocr_bbox: list[int] | None,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    if not ocr_val or not qr_val:
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MISSING",
            "score": None,
            "ocr_bbox": ocr_bbox,
        }
    ocr_dt, _, _, ocr_ok = parse_dob(ocr_val, allow_ymd=True, today=today)
    qr_dt, _, _, qr_ok = parse_dob(qr_val, allow_ymd=True, today=today)
    if ocr_ok and qr_ok and ocr_dt is not None and qr_dt is not None:
        if ocr_dt == qr_dt:
            return {
                "ocr": ocr_val,
                "qr": qr_val,
                "status": "MATCH",
                "score": 100.0,
                "ocr_bbox": ocr_bbox,
            }
        return {
            "ocr": ocr_val,
            "qr": qr_val,
            "status": "MISMATCH",
            "score": 0.0,
            "ocr_bbox": ocr_bbox,
        }
    return {
        "ocr": ocr_val,
        "qr": qr_val,
        "status": "MISSING",
        "score": None,
        "ocr_bbox": ocr_bbox,
    }


def _build_summary_and_warnings(
    overall: str,
    qr_result: PanQrResult,
    mismatched_names: list[str],
) -> tuple[str, list[str]]:
    """Build exact truthfulness-safe wording. Never say 'authenticated' unless verified True."""
    warnings: list[str] = []
    if qr_result.version == "v1":
        warnings.append("QR_V1_UNSIGNED")

    if qr_result.signature_verified is False:
        warnings.append("SIGNATURE_INVALID")
        if overall == "MISMATCH":
            return (
                f"SIGNATURE_INVALID: QR signature verification failed and fields disagree ({', '.join(mismatched_names)}).",
                warnings,
            )
        if overall == "ALL_MATCH":
            return (
                "SIGNATURE_INVALID: QR signature verification failed; QR data matches card text but is NOT trustworthy.",
                warnings,
            )
        return (
            "SIGNATURE_INVALID: QR signature verification failed.",
            warnings,
        )

    if qr_result.signature_verified is True:
        if overall == "ALL_MATCH":
            return (
                "QR authenticated: card text agrees with signed data.",
                warnings,
            )
        if overall == "MISMATCH":
            return (
                f"QR authenticated, but card text disagrees with signed data ({', '.join(mismatched_names)}).",
                warnings,
            )
        if overall == "PARTIAL":
            return (
                "QR authenticated, but some fields were unavailable for comparison.",
                warnings,
            )
        return ("QR authenticated.", warnings)

    # signature_verified is None -> never use the word "authenticated".
    if overall in {"QR_UNAVAILABLE", "QR_FORMAT_UNSUPPORTED"}:
        if overall == "QR_FORMAT_UNSUPPORTED":
            msg = "QR format is unsupported; QR data could not be verified."
        else:
            msg = f"QR unavailable ({qr_result.status}); card text could not be compared."
        return msg, warnings

    warnings.append("SIGNATURE_NOT_CHECKED")
    if overall == "ALL_MATCH":
        if qr_result.version == "v1":
            return (
                "QR data matched (SIGNATURE_NOT_CHECKED, QR_V1_UNSIGNED).",
                warnings,
            )
        return (
            "QR data matched (SIGNATURE_NOT_CHECKED).",
            warnings,
        )
    if overall == "MISMATCH":
        return (
            f"QR data mismatch ({', '.join(mismatched_names)}) (SIGNATURE_NOT_CHECKED).",
            warnings,
        )
    return (
        "QR data partially compared (SIGNATURE_NOT_CHECKED).",
        warnings,
    )


def match_pan_qr(
    ocr_fields: dict[str, ExtractedField],
    qr_result: PanQrResult,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Compare PAN OCR fields against decoded QR fields and produce verdict + warnings."""
    if qr_result.status == "QR_FORMAT_UNSUPPORTED":
        summary, warnings = _build_summary_and_warnings(
            "QR_FORMAT_UNSUPPORTED", qr_result, []
        )
        return {
            "overall": "QR_FORMAT_UNSUPPORTED",
            "fields": {},
            "fields_matched": [],
            "mismatched_fields": [],
            "summary": summary,
            "warnings": warnings,
        }

    if qr_result.status in _UNAVAILABLE_STATUSES:
        summary, warnings = _build_summary_and_warnings(
            "QR_UNAVAILABLE", qr_result, []
        )
        return {
            "overall": "QR_UNAVAILABLE",
            "fields": {},
            "fields_matched": [],
            "mismatched_fields": [],
            "summary": summary,
            "warnings": warnings,
        }

    qr_fields = qr_result.fields or {}
    pan_ocr, pan_bbox = _field_val_bbox(ocr_fields, "pan_number", "pan")
    name_ocr, name_bbox = _field_val_bbox(ocr_fields, "name")
    parent_ocr, parent_bbox = _field_val_bbox(ocr_fields, "parent_name", "father_name")
    dob_ocr, dob_bbox = _field_val_bbox(ocr_fields, "dob", "dob_or_doi")

    compared: dict[str, dict[str, Any]] = {
        "pan": _compare_pan(pan_ocr, qr_fields.get("pan"), pan_bbox),
        "name": _compare_name(name_ocr, qr_fields.get("name"), name_bbox),
        "parent_name": _compare_name(
            parent_ocr, qr_fields.get("parent_name"), parent_bbox
        ),
        "dob_or_doi": _compare_dob(
            dob_ocr, qr_fields.get("dob_or_doi"), dob_bbox, today=today
        ),
    }

    fields_matched: list[str] = []
    mismatched_fields: list[dict[str, Any]] = []
    missing_fields: list[str] = []

    for name, info in compared.items():
        st = info["status"]
        if st in {"MATCH", "FUZZY_MATCH"}:
            fields_matched.append(name)
        elif st == "MISMATCH":
            mismatched_fields.append(
                {
                    "field": name,
                    "ocr": info["ocr"],
                    "qr": info["qr"],
                    "score": info["score"],
                    "ocr_bbox": info["ocr_bbox"],
                }
            )
        else:
            missing_fields.append(name)

    if mismatched_fields:
        overall = "MISMATCH"
    elif len(fields_matched) == len(compared):
        overall = "ALL_MATCH"
    else:
        overall = "PARTIAL"

    mismatched_names = [entry["field"] for entry in mismatched_fields]
    summary, warnings = _build_summary_and_warnings(
        overall, qr_result, mismatched_names
    )

    return {
        "overall": overall,
        "fields": compared,
        "fields_matched": fields_matched,
        "mismatched_fields": mismatched_fields,
        "summary": summary,
        "warnings": warnings,
    }
