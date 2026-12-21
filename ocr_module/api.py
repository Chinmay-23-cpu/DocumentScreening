"""Local FastAPI service to upload Aadhaar front/back (or PAN) and compare OCR vs QR."""

from __future__ import annotations

import importlib.util
import logging
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from .aadhaar_extractor import extract_aadhaar
from .doc_classifier import classify_document
from .face_compare import compare_faces
from .ocr_engine import OCRBackend, run_ocr
from .pipeline import extract
from .preprocess import preprocess_image
from .qr_aadhaar import (
    SecureQRFormatError,
    detect_and_decode_qr,
    extract_secure_qr_photo,
    match_qr_against_ocr,
    parse_aadhaar_qr_payload,
)
from .schemas import DocType, ExtractedField, QRMatchResult

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB per uploaded image
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
_SAFE_QR_KEYS = ("name", "dob", "gender", "last4")
_AADHAAR_FRONT_PRIORITY = (
    "aadhaar_number",
    "name",
    "dob",
    "year_of_birth",
    "gender",
    "vid",
)
_AADHAAR_BACK_PRIORITY = ("address",)
_ALL_AADHAAR_FIELDS = _AADHAAR_FRONT_PRIORITY + _AADHAAR_BACK_PRIORITY


def _sniff_image_format(raw: bytes) -> str | None:
    """Detect PNG or JPEG from magic bytes so renamed non-PNG/JPEG files are rejected."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    return None


def _detect_available_backends() -> dict[str, Any]:
    """Check installed OCR/QR libraries without loading heavy model weights."""
    has_paddle = importlib.util.find_spec("paddleocr") is not None
    has_easy = importlib.util.find_spec("easyocr") is not None
    has_pyzbar = importlib.util.find_spec("pyzbar") is not None

    if has_paddle:
        ocr_backend = "paddleocr"
    elif has_easy:
        ocr_backend = "easyocr"
    else:
        ocr_backend = "unavailable"

    return {
        "ocr_backend": ocr_backend,
        "paddleocr_installed": has_paddle,
        "easyocr_installed": has_easy,
        "qr_decoder": "pyzbar+opencv" if has_pyzbar else "opencv",
    }


def _decode_uploaded_image(
    raw: bytes, filename: str | None, *, label: str = "file"
) -> tuple[np.ndarray, str]:
    """Validate upload size, PNG/JPG/JPEG type, magic bytes, and image decodability."""
    if not raw:
        raise HTTPException(status_code=400, detail=f"Uploaded '{label}' file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Uploaded '{label}' file exceeds the "
                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit."
            ),
        )

    suffix = Path(filename or "").suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {suffix!r} for '{label}'. "
                "Upload PNG, JPG, or JPEG."
            ),
        )
    sniffed = _sniff_image_format(raw)
    if sniffed is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported or unreadable image format for '{label}'. "
                "Upload PNG, JPG, or JPEG."
            ),
        )

    buf = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(
            status_code=400, detail=f"Unable to decode uploaded '{label}' image."
        )
    return image, sniffed


def _find_qr_across_images(
    candidates: list[tuple[str, np.ndarray]],
) -> tuple[str | None, str | None, dict[str, str | None] | None, str | None, str | None]:
    """Search for and parse an Aadhaar QR across images in priority order.

    Returns (qr_source, qr_format, qr_fields, raw_payload, error_reason).
    """
    parse_error: str | None = None
    for side, image in candidates:
        raw_payload = detect_and_decode_qr(image)
        if not raw_payload:
            continue
        try:
            qr_format, qr_fields = parse_aadhaar_qr_payload(raw_payload)
            return side, qr_format, qr_fields, raw_payload, None
        except SecureQRFormatError as exc:
            logger.warning("Aadhaar QR parse failed on %s image: %s", side, exc)
            parse_error = f"QR_PARSE_ERROR ({side}): {exc}"

    return None, None, None, None, parse_error or "QR_NOT_FOUND"


def _compact_ocr_main(fields: dict[str, ExtractedField]) -> dict[str, Any]:
    """Return only the main extracted OCR fields for side-by-side QR review."""
    uid_val = fields["aadhaar_number"].value if "aadhaar_number" in fields else None
    uid_digits = "".join(ch for ch in str(uid_val) if ch.isdigit()) if uid_val else ""
    last4 = uid_digits[-4:] if len(uid_digits) >= 4 else None
    dob_val = fields["dob"].value if "dob" in fields else None
    if dob_val is None and "year_of_birth" in fields:
        dob_val = fields["year_of_birth"].value
    return {
        "name": fields["name"].value if "name" in fields else None,
        "dob": dob_val,
        "gender": fields["gender"].value if "gender" in fields else None,
        "last4": last4,
        "aadhaar_number": uid_val,
        "address": fields["address"].value if "address" in fields else None,
    }


def _safe_qr_summary(qr_fields: dict[str, str | None] | None) -> dict[str, str | None] | None:
    if qr_fields is None:
        return None
    return {key: qr_fields.get(key) for key in _SAFE_QR_KEYS}


def _merge_aadhaar_fields(
    front_fields: dict[str, ExtractedField],
    back_fields: dict[str, ExtractedField] | None,
) -> tuple[dict[str, ExtractedField], dict[str, str | None]]:
    """Merge front and back extracted fields, preferring front for identity and back for address."""
    if back_fields is None:
        sources = {
            name: ("front" if field.value is not None else None)
            for name, field in front_fields.items()
        }
        return dict(front_fields), sources

    merged: dict[str, ExtractedField] = {}
    sources: dict[str, str | None] = {}

    for name in _ALL_AADHAAR_FIELDS:
        primary, secondary, p_label, s_label = (
            (back_fields, front_fields, "back", "front")
            if name in _AADHAAR_BACK_PRIORITY
            else (front_fields, back_fields, "front", "back")
        )
        p_field = primary[name]
        s_field = secondary[name]
        if p_field.value is not None:
            merged[name] = p_field
            sources[name] = p_label
        elif s_field.value is not None:
            merged[name] = s_field
            sources[name] = s_label
        elif p_field.bbox is not None:
            # Prefer LOW_CONFIDENCE / FORMAT_INVALID diagnostics over NOT_FOUND.
            merged[name] = p_field
            sources[name] = p_label
        elif s_field.bbox is not None:
            merged[name] = s_field
            sources[name] = s_label
        else:
            merged[name] = p_field
            sources[name] = None

    return merged, sources


def _merge_validation(
    front_val: dict[str, Any],
    back_val: dict[str, Any] | None,
    sources: dict[str, str | None],
) -> dict[str, Any]:
    """Select validation flags from whichever side supplied each validated field."""
    if back_val is None:
        return {
            "uid_format_ok": front_val["uid_format_ok"],
            "uid_first_digit_ok": front_val["uid_first_digit_ok"],
            "uid_verhoeff_ok": front_val["uid_verhoeff_ok"],
            "dob_valid": front_val["dob_valid"],
            "gender_valid": front_val["gender_valid"],
        }
    uid_src = back_val if sources.get("aadhaar_number") == "back" else front_val
    dob_src = (
        back_val
        if sources.get("dob") == "back" or sources.get("year_of_birth") == "back"
        else front_val
    )
    gender_src = back_val if sources.get("gender") == "back" else front_val
    return {
        "uid_format_ok": uid_src["uid_format_ok"],
        "uid_first_digit_ok": uid_src["uid_first_digit_ok"],
        "uid_verhoeff_ok": uid_src["uid_verhoeff_ok"],
        "dob_valid": dob_src["dob_valid"],
        "gender_valid": gender_src["gender_valid"],
    }


def _run_aadhaar_side_ocr(
    image: np.ndarray,
    *,
    ocr_backend: OCRBackend | None,
) -> tuple[DocType, dict[str, ExtractedField], dict[str, Any], list[str]]:
    """Preprocess, run OCR, classify, and extract Aadhaar fields for one image side."""
    processed, transform = preprocess_image(image)
    tokens, warnings = run_ocr(processed, transform, backend=ocr_backend)
    doc_type, _score, cls_warnings = classify_document(tokens)
    warnings.extend(cls_warnings)
    fields, validation, ext_warnings = extract_aadhaar(tokens, image)
    warnings.extend(ext_warnings)
    return doc_type, fields, validation, warnings


def _verify_aadhaar_images(
    front_image: np.ndarray,
    back_image: np.ndarray | None,
    *,
    ocr_backend: OCRBackend | None,
    debug_qr: bool | None,
) -> dict[str, Any]:
    """Run Aadhaar OCR on front (and optional back), decode QR (back first), and compare."""
    qr_candidates: list[tuple[str, np.ndarray]] = []
    if back_image is not None:
        qr_candidates.append(("back", back_image))
    qr_candidates.append(("front", front_image))

    warnings: list[str] = []
    try:
        front_type, front_fields, front_val, front_warn = _run_aadhaar_side_ocr(
            front_image, ocr_backend=ocr_backend
        )
        front_complete = (
            front_type == DocType.AADHAAR
            and front_fields["name"].value is not None
            and (
                front_fields["dob"].value is not None
                or front_fields["year_of_birth"].value is not None
            )
            and front_fields["gender"].value is not None
            and front_fields["aadhaar_number"].value is not None
        )
        back_result = (
            _run_aadhaar_side_ocr(back_image, ocr_backend=ocr_backend)
            if back_image is not None and not front_complete
            else None
        )
    except RuntimeError as exc:
        logger.warning("Local OCR backend unavailable; returning QR-only result.")
        qr_source, qr_format, qr_fields, raw_qr, qr_err = _find_qr_across_images(qr_candidates)
        qr_photo = (
            extract_secure_qr_photo(raw_qr)
            if raw_qr is not None and qr_format == "SECURE_QR"
            else None
        )
        photo_target = (
            back_image if qr_source == "front" and back_image is not None else front_image
        )
        return {
            "ocr": None,
            "qr": _safe_qr_summary(qr_fields),
            "validation": {},
            "match": {
                "overall": "OCR_UNAVAILABLE" if qr_fields is not None else "QR_UNAVAILABLE",
                "qr_decoded": qr_fields is not None,
                "qr_format": qr_format if qr_fields is not None else None,
                "qr_source": qr_source,
                "signature_verified": None,
                "reason": "OCR_BACKEND_UNAVAILABLE" if qr_fields is not None else qr_err,
                "fields": {},
                "mismatched_fields": [],
            },
            "photo_match": compare_faces(photo_target, qr_photo, debug_qr=debug_qr),
            "warnings": [f"OCR_BACKEND_UNAVAILABLE: {exc}"],
        }

    back_type, back_fields, back_val, back_warn = (
        back_result if back_result is not None else (None, None, None, [])
    )

    if front_type == DocType.PAN or back_type == DocType.PAN:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected Aadhaar image(s), got front={front_type.value}"
                + (f", back={back_type.value}" if back_type is not None else "")
                + "."
            ),
        )
    if front_type != DocType.AADHAAR and back_type != DocType.AADHAAR:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected Aadhaar image(s), got front={front_type.value}"
                + (f", back={back_type.value}" if back_type is not None else "")
                + "."
            ),
        )

    warnings.extend(f"[front] {w}" for w in front_warn)
    warnings.extend(f"[back] {w}" for w in back_warn)

    merged_fields, field_sources = _merge_aadhaar_fields(front_fields, back_fields)
    merged_validation = _merge_validation(front_val, back_val, field_sources)

    qr_source, qr_format, qr_fields, raw_qr, qr_err = _find_qr_across_images(qr_candidates)
    if qr_fields is None or qr_format is None:
        qr_match = QRMatchResult(
            qr_decoded=False,
            signature_verified=None,
            reason=qr_err or "QR_NOT_FOUND",
            overall="QR_UNAVAILABLE",
        )
        warnings.append(qr_err or "QR_NOT_FOUND")
        qr_photo = None
    else:
        qr_match = match_qr_against_ocr(
            qr_fields,
            merged_fields,
            qr_format=qr_format,
            debug_qr=debug_qr,
        )
        qr_photo = (
            extract_secure_qr_photo(raw_qr)
            if raw_qr is not None and qr_format == "SECURE_QR"
            else None
        )

    card_photo_source = (
        back_image
        if back_image is not None and field_sources.get("name") == "back"
        else front_image
    )
    photo_match = compare_faces(card_photo_source, qr_photo, debug_qr=debug_qr)

    match_dict = qr_match.model_dump()
    match_dict["qr_source"] = qr_source
    for entry in match_dict.get("mismatched_fields", []):
        if entry.get("bbox") is not None:
            entry["bbox"] = list(entry["bbox"])
        source_key = (
            "year_of_birth"
            if entry["field"] == "dob"
            and merged_fields["dob"].value is None
            and merged_fields["year_of_birth"].value is not None
            else ("aadhaar_number" if entry["field"] == "last4" else entry["field"])
        )
        entry["source"] = field_sources.get(source_key)

    return {
        "ocr": _compact_ocr_main(merged_fields),
        "qr": _safe_qr_summary(qr_fields),
        "validation": merged_validation,
        "match": match_dict,
        "photo_match": photo_match,
        "warnings": warnings,
    }


def _run_single_extract(
    raw: bytes,
    filename: str | None,
    *,
    ocr_backend: OCRBackend | None,
    debug_qr: bool | None,
) -> dict[str, Any]:
    """Run single-image extraction (Aadhaar or PAN) with ephemeral temp storage."""
    image, suffix = _decode_uploaded_image(raw, filename, label="file")
    try:
        with tempfile.TemporaryDirectory(prefix="ocr_upload_") as tmp_dir:
            tmp_path = Path(tmp_dir) / f"upload{suffix}"
            tmp_path.write_bytes(raw)
            result = extract(tmp_path, ocr_backend=ocr_backend, debug_qr=debug_qr)
    except RuntimeError as exc:
        logger.warning("Local OCR backend unavailable; returning QR-only result.")
        qr_source, qr_format, qr_fields, _raw_qr, qr_err = _find_qr_across_images([("file", image)])
        return {
            "doc_type": "UNKNOWN",
            "ocr_available": False,
            "ocr_data": None,
            "qr_data": _safe_qr_summary(qr_fields),
            "qr_source": qr_source,
            "fields": {},
            "validation": {},
            "qr_match": {
                "qr_decoded": qr_fields is not None,
                "qr_format": qr_format if qr_fields is not None else None,
                "signature_verified": None,
                "reason": "OCR_BACKEND_UNAVAILABLE" if qr_fields is not None else qr_err,
                "fields": {},
                "overall": "OCR_UNAVAILABLE" if qr_fields is not None else "QR_UNAVAILABLE",
                "mismatched_fields": [],
            },
            "warnings": [f"OCR_BACKEND_UNAVAILABLE: {exc}"],
        }
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["ocr_available"] = True
    if result.get("doc_type") == "AADHAAR":
        qr_match = result.get("qr_match") or {}
        if qr_match.get("qr_decoded"):
            qr_fields = qr_match.get("fields") or {}
            result["qr_data"] = {
                key: (qr_fields.get(key) or {}).get("qr") for key in _SAFE_QR_KEYS
            }
            result["qr_source"] = "file"
        else:
            result["qr_data"] = None
            result["qr_source"] = None
    return result


def create_app(ocr_backend: OCRBackend | None = None) -> FastAPI:
    """Build the local OCR & Aadhaar QR verification FastAPI application."""
    api = FastAPI(
        title="Document OCR & Aadhaar QR Verification API",
        version="1.2.0",
        description=(
            "Local-only Step 1 OCR extraction, Aadhaar front/back QR comparison, "
            "and card-vs-QR embedded portrait similarity check."
        ),
    )

    @api.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
            }
        )
        return response

    @api.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Serve the simple offline frontend for Aadhaar front/back verification."""
        return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))

    @api.get("/health")
    def health() -> dict[str, Any]:
        """Report API readiness and which local OCR/QR backends are installed."""
        info = _detect_available_backends()
        if ocr_backend is not None:
            info["ocr_backend"] = getattr(ocr_backend, "name", "custom")
        return {"status": "ok", **info}

    @api.post("/api/aadhaar/verify")
    async def verify_aadhaar(
        front: UploadFile = File(
            ..., description="Aadhaar front image (or single e-Aadhaar image)."
        ),
        back: UploadFile | None = File(
            None, description="Aadhaar back image containing the QR code and address."
        ),
        debug_qr: bool | None = Query(
            None, description="Override DEBUG_QR env flag for server console logging."
        ),
    ) -> JSONResponse:
        """Upload Aadhaar front (and optional back with QR) to show OCR and decoded QR data."""
        front_raw = await front.read(MAX_UPLOAD_BYTES + 1)
        front_img, _ = _decode_uploaded_image(front_raw, front.filename, label="front")

        back_img: np.ndarray | None = None
        if back is not None:
            back_raw = await back.read(MAX_UPLOAD_BYTES + 1)
            back_img, _ = _decode_uploaded_image(back_raw, back.filename, label="back")

        payload = _verify_aadhaar_images(
            front_img,
            back_img,
            ocr_backend=ocr_backend,
            debug_qr=debug_qr,
        )
        return JSONResponse(content=payload)

    @api.post("/api/extract")
    async def extract_document(
        file: UploadFile = File(..., description="Aadhaar or PAN card image."),
        debug_qr: bool | None = Query(
            None, description="Override DEBUG_QR env flag for server console logging."
        ),
    ) -> JSONResponse:
        """Upload a single Aadhaar or PAN image to run Step 1 extraction and validation."""
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        payload = _run_single_extract(
            raw,
            file.filename,
            ocr_backend=ocr_backend,
            debug_qr=debug_qr,
        )
        return JSONResponse(content=payload)

    return api


app = create_app()
