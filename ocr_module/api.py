"""Local FastAPI service to upload Aadhaar front/back (or PAN) and compare OCR vs QR."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from screening.ssim_preprocessing import ALLOWED_EXTENSIONS as _ALLOWED_EXTENSIONS
from screening.transport import validate, run_worker, BodyGuard, worker_key, HEADERS
from .evidence import stage, minimize
import hmac, sys
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from fastapi.responses import JSONResponse

from .aadhaar_extractor import extract_aadhaar
from .doc_classifier import classify_document
from .face_compare import compare_faces
from .ocr_engine import OCRBackend, run_ocr
from .pipeline import extract
from .preprocess import preprocess_image
from .qr_aadhaar import (
    SecureQRFormatError,
    detect_and_decode_qr,
    detect_and_decode_qr_with_bbox,
    extract_secure_qr_photo,
    match_qr_against_ocr,
    parse_aadhaar_qr_payload,
)
from .schemas import DocType, ExtractedField, QRMatchResult

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB per uploaded image
ALLOWED_EXTENSIONS = set(_ALLOWED_EXTENSIONS)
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
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large.")
    try:
        return validate(raw, filename)
    except ValueError:
        raise HTTPException(400, "Invalid or unsupported image format.") from None


def _find_qr_across_images_with_bbox(
    candidates: list[tuple[str, np.ndarray]],
) -> tuple[
    str | None,
    str | None,
    dict[str, str | None] | None,
    str | None,
    str | None,
    list[int] | None,
]:
    """Search for and parse an Aadhaar QR across images in priority order.

    Returns (qr_source, qr_format, qr_fields, raw_payload, error_reason, qr_bbox).
    """
    parse_error: str | None = None
    for side, image in candidates:
        raw_payload, qr_bbox = detect_and_decode_qr_with_bbox(image)
        if not raw_payload:
            continue
        try:
            qr_format, qr_fields = parse_aadhaar_qr_payload(raw_payload)
            return side, qr_format, qr_fields, raw_payload, None, qr_bbox
        except SecureQRFormatError:
            logger.warning("QR parse failed.")
            parse_error = "QR_PARSE_ERROR"

    return None, None, None, None, parse_error or "QR_NOT_FOUND", None


def _find_qr_across_images(
    candidates: list[tuple[str, np.ndarray]],
) -> tuple[
    str | None, str | None, dict[str, str | None] | None, str | None, str | None
]:
    """Search for and parse an Aadhaar QR across images in priority order.

    Returns (qr_source, qr_format, qr_fields, raw_payload, error_reason).
    """
    return _find_qr_across_images_with_bbox(candidates)[:5]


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


def _safe_qr_summary(
    qr_fields: dict[str, str | None] | None,
) -> dict[str, str | None] | None:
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
            "masked": front_val.get("masked"),
            "last4_ok": front_val.get("last4_ok"),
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
        "masked": uid_src.get("masked"),
        "last4_ok": uid_src.get("last4_ok"),
        "uid_format_ok": uid_src["uid_format_ok"],
        "uid_first_digit_ok": uid_src["uid_first_digit_ok"],
        "uid_verhoeff_ok": uid_src["uid_verhoeff_ok"],
        "dob_valid": dob_src["dob_valid"],
        "gender_valid": gender_src["gender_valid"],
    }


def _aadhaar_required_fields(
    tokens: list[Any], fields: dict[str, ExtractedField]
) -> tuple[str, ...]:
    has_front_identity = any(
        fields.get(k) is not None and fields[k].value is not None
        for k in ("name", "dob", "year_of_birth", "gender")
    )
    if has_front_identity:
        return ("name", "dob", "gender", "aadhaar_number")
    has_address_value = fields.get("address") is not None and bool(fields["address"].value)
    has_vid = fields.get("vid") is not None and bool(fields["vid"].value)
    text_blob = " ".join(str(getattr(tok, "text", "")).lower() for tok in tokens)
    looks_back = has_address_value or has_vid or "address" in text_blob or "unique identification" in text_blob
    if looks_back:
        return ("address",)
    return ("name", "dob", "gender", "aadhaar_number")


def _run_aadhaar_side_ocr(
    image: np.ndarray,
    *,
    ocr_backend: OCRBackend | None,
) -> tuple[DocType, dict[str, ExtractedField], dict[str, Any], list[str]]:
    """Preprocess, run OCR, classify, and extract Aadhaar fields for one image side."""
    stage(4)
    processed, transform = preprocess_image(image)
    stage(6)
    tokens, warnings = run_ocr(processed, transform, backend=ocr_backend)
    stage(5)
    doc_type, _score, cls_warnings = classify_document(tokens)
    warnings.extend(cls_warnings)
    stage(7)
    fields, validation, ext_warnings = extract_aadhaar(tokens, image)
    if ocr_backend is None:
        from .ocr_engine import retry_fields
        required = _aadhaar_required_fields(tokens, fields)
        fields, validation, ext_warnings = retry_fields(
            image, (fields, validation, ext_warnings), extract_aadhaar, required)
    warnings.extend(ext_warnings)
    return doc_type, fields, validation, warnings


def _prealign_card_face(front_image: np.ndarray):
    try:
        from .face_compare import _load_local_models, load_face_config

        cfg = load_face_config()
        detector, _embedders, _flags = _load_local_models(cfg)
        if detector is None:
            return None
        det_thresh = float(cfg.get("models", {}).get("arcface", {}).get("det_thresh", 0.5))
        return detector.detect_and_align(front_image, det_thresh=det_thresh, is_qr=False)
    except Exception:
        return None


def _decode_qr_and_photo(candidates: list[tuple[str, np.ndarray]]):
    qr_source, qr_format, qr_fields, raw_qr, qr_err, qr_bbox = _find_qr_across_images_with_bbox(
        candidates
    )
    qr_photo = (
        extract_secure_qr_photo(raw_qr)
        if raw_qr is not None and qr_format == "SECURE_QR"
        else None
    )
    return qr_source, qr_format, qr_fields, raw_qr, qr_err, qr_bbox, qr_photo


def _compare_aadhaar_portraits(front, qr_photo, debug_qr, precomputed_card_aligned=None):
    try:
        face = compare_faces(
            front,
            qr_photo,
            debug_qr=debug_qr,
            precomputed_card_aligned=precomputed_card_aligned,
        )
    except Exception as exc:
        logger.warning("Aadhaar portrait comparison unavailable: %s", type(exc).__name__)
        face = {"abstention_reason": "FACE_COMPARE_ERROR"}
    if qr_photo is not None and qr_photo.size:
        height, width = qr_photo.shape[:2]
        face.setdefault("qr_size", [width, height])
    return face


def _verify_aadhaar_images(
    front_image: np.ndarray,
    back_image: np.ndarray | None,
    *,
    ocr_backend: OCRBackend | None,
    debug_qr: bool | None,
    return_internal: bool = False,
) -> dict[str, Any]:
    """Run Aadhaar OCR on front (and optional back), decode QR (back first), and compare."""
    qr_candidates: list[tuple[str, np.ndarray]] = []
    if back_image is not None:
        qr_candidates.append(("back", back_image))
    qr_candidates.append(("front", front_image))

    warnings: list[str] = []
    bg_pool = ThreadPoolExecutor(max_workers=2)
    qr_future = bg_pool.submit(_decode_qr_and_photo, qr_candidates)
    card_det_future = (
        bg_pool.submit(_prealign_card_face, front_image)
        if ocr_backend is None
        else None
    )
    try:
        front_type, front_fields, front_val, front_warn = _run_aadhaar_side_ocr(
            front_image, ocr_backend=ocr_backend
        )
        back_result = (
            _run_aadhaar_side_ocr(back_image, ocr_backend=ocr_backend)
            if back_image is not None
            else None
        )
    except RuntimeError:
        logger.warning("Local OCR backend unavailable; returning QR-only result.")
        qr_source, qr_format, qr_fields, raw_qr, qr_err, _qr_bbox, qr_photo = qr_future.result()
        prealigned = card_det_future.result() if card_det_future is not None else None
        bg_pool.shutdown(wait=False)
        output = {
            "ocr": None,
            "qr": _safe_qr_summary(qr_fields),
            "validation": {},
            "match": {
                "overall": "OCR_UNAVAILABLE"
                if qr_fields is not None
                else "QR_UNAVAILABLE",
                "qr_decoded": qr_fields is not None,
                "qr_format": qr_format if qr_fields is not None else None,
                "qr_source": qr_source,
                "signature_verified": None,
                "reason": "OCR_BACKEND_UNAVAILABLE"
                if qr_fields is not None
                else qr_err,
                "fields": {},
                "mismatched_fields": [],
            },
            "photo_match": _compare_aadhaar_portraits(
                front_image, qr_photo, debug_qr, precomputed_card_aligned=prealigned
            ),
            "warnings": ["OCR_BACKEND_UNAVAILABLE"],
        }
        if return_internal:
            output["_qr_photo_bgr"] = qr_photo
        return output

    back_type, back_fields, back_val, back_warn = (
        back_result if back_result is not None else (None, None, None, [])
    )

    if front_type == DocType.PAN or back_type == DocType.PAN:
        bg_pool.shutdown(wait=False, cancel_futures=True)
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected Aadhaar image(s), got front={front_type.value}"
                + (f", back={back_type.value}" if back_type is not None else "")
                + "."
            ),
        )
    if back_image is None and front_type != DocType.AADHAAR:
        bg_pool.shutdown(wait=False, cancel_futures=True)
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

    stage(8)
    qr_source, qr_format, qr_fields, raw_qr, qr_err, qr_bbox, qr_photo = qr_future.result()
    prealigned = card_det_future.result() if card_det_future is not None else None
    bg_pool.shutdown(wait=False)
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
        stage(10)
        qr_match = match_qr_against_ocr(
            qr_fields,
            merged_fields,
            qr_format=qr_format,
            xml_payload=raw_qr if qr_format == "XML_QR" else None,
            debug_qr=debug_qr,
        )

    # The name can be read from the reverse, but the portrait is on the front.
    stage(11)
    photo_match = _compare_aadhaar_portraits(
        front_image, qr_photo, debug_qr, precomputed_card_aligned=prealigned
    )

    match_dict = qr_match.model_dump()
    match_dict["qr_source"] = qr_source
    if qr_source:
        if qr_bbox is not None:
            match_dict["region"] = qr_bbox
        else:
            try:
                from .qr_aadhaar import detect_qr_bbox

                image = back_image if qr_source == "back" else front_image
                region = detect_qr_bbox(image)
                if region is not None:
                    match_dict["region"] = region
            except (cv2.error, ValueError):
                pass
    for entry in match_dict.get("mismatched_fields", []):
        if entry.get("bbox") is not None:
            entry["bbox"] = list(entry["bbox"])
        source_key = (
            "year_of_birth"
            if entry["field"] == "dob"
            and merged_fields["dob"].value is None
            and merged_fields["year_of_birth"].value is not None
            else {"last4": "aadhaar_number", "pincode": "address"}.get(
                entry["field"], entry["field"]
            )
        )
        entry["source"] = field_sources.get(source_key)

    def side(t, f):
        if not f or t == DocType.UNKNOWN:
            return "UNKNOWN"
        if f["dob"].value or f["gender"].value or f["year_of_birth"].value:
            return "FRONT"
        if f["address"].value:
            return "BACK"
        return t.value

    # Compare a second printed value independently when both sides contain the field.
    additional = {}
    if qr_fields and back_fields:
        for side_name, values in (("front", front_fields), ("back", back_fields)):
            other = match_qr_against_ocr(
                qr_fields,
                values,
                qr_format=qr_format,
                xml_payload=raw_qr if qr_format == "XML_QR" else None,
            )
            for field, item in other.fields.items():
                key = {"last4": "aadhaar_number", "pincode": "address"}.get(
                    field, field
                )
                if field == "dob" and not values["dob"].value:
                    key = "year_of_birth"
                primary = match_dict["fields"].get(field, {})
                if (
                    item.ocr
                    and primary.get("ocr")
                    and (
                        item.ocr != primary["ocr"]
                        or item.status != primary["status"]
                        or item.full_uid_compared != primary["full_uid_compared"]
                    )
                ):
                    additional[field] = dict(
                        item.model_dump(),
                        side=side_name,
                        confidence=values[key].conf,
                        region=values[key].bbox,
                    )
    shared = []
    if back_fields:
        for k in ("aadhaar_number", "dob", "gender", "name"):
            a, b = front_fields[k].value, back_fields[k].value
            if a and b:
                if k == "aadhaar_number" and (
                    front_val.get("masked") or back_val.get("masked")
                ):
                    a, b = str(a)[-4:], str(b)[-4:]
                shared.append(a == b)
    if (
        not shared
        and qr_source == "back"
        and field_sources.get("aadhaar_number") == "front"
    ):
        status = (match_dict.get("fields", {}).get("last4") or {}).get("status")
        if status in {"MATCH", "MISMATCH"}:
            shared.append(status == "MATCH")
    out = {
        "sides": {
            "front": side(front_type, front_fields),
            "back": side(back_type, back_fields),
        },
        "additional": additional,
        "consistency": "UNAVAILABLE"
        if not shared
        else "PASS"
        if all(shared)
        else "UNCERTAIN",
        "fields": {k: v.model_dump_compact() for k, v in merged_fields.items()},
        "sources": field_sources,
        "ocr": _compact_ocr_main(merged_fields),
        "qr": _safe_qr_summary(qr_fields),
        "validation": merged_validation,
        "match": match_dict,
        "photo_match": photo_match,
        "warnings": warnings,
    }
    if return_internal:
        out["_qr_photo_bgr"] = qr_photo
    return out


def _run_single_extract(
    raw: bytes,
    filename: str | None,
    *,
    ocr_backend: OCRBackend | None,
    debug_qr: bool | None,
    return_internal: bool = False,
) -> dict[str, Any]:
    """Run single-image extraction (Aadhaar or PAN) with ephemeral temp storage."""
    image, suffix = _decode_uploaded_image(raw, filename, label="file")
    try:
        result = extract(
            image,
            ocr_backend=ocr_backend,
            debug_qr=False,
            pan_requested=True,
            return_internal=return_internal,
        )
    except RuntimeError:
        logger.warning("Local OCR backend unavailable; returning QR-only result.")
        qr_source, qr_format, qr_fields, _raw_qr, qr_err = _find_qr_across_images(
            [("file", image)]
        )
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
                "reason": "OCR_BACKEND_UNAVAILABLE"
                if qr_fields is not None
                else qr_err,
                "fields": {},
                "overall": "OCR_UNAVAILABLE"
                if qr_fields is not None
                else "QR_UNAVAILABLE",
                "mismatched_fields": [],
            },
            "warnings": ["OCR_BACKEND_UNAVAILABLE"],
        }
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image.") from exc

    result["ocr_available"] = "OCR_BACKEND_UNAVAILABLE" not in result.get(
        "warnings", []
    )
    if return_internal:
        result["_front_image"] = image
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


def create_app(ocr_backend: OCRBackend | None = None):
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    slots = BoundedSemaphore(1)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid request."}, 422)

    @api.middleware("http")
    async def secure(request, call_next):
        if request.method == "POST":
            if request.query_params:
                return JSONResponse(
                    {"detail": "Unsupported options."}, 400, headers=HEADERS
                )
            await request.body()
            try:
                async with request.form(max_files=2, max_fields=0) as form:
                    allowed = (
                        {"front", "back"}
                        if request.url.path == "/api/aadhaar/verify"
                        else {"file"}
                    )
                    if set(form) - allowed or len(form.multi_items()) != len(form):
                        return JSONResponse(
                            {"detail": "Unexpected upload."}, 400, headers=HEADERS
                        )
            except Exception:
                return JSONResponse({"detail": "Invalid upload."}, 400, headers=HEADERS)
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"detail": "Worker unavailable."}, 503)
        response.headers.update(HEADERS)
        return response

    api.add_middleware(BodyGuard, worker=True)

    @api.get("/health")
    def health(challenge: str = ""):
        info = _detect_available_backends()
        if challenge and len(challenge) == 64:
            info["proof"] = hmac.digest(
                worker_key(), challenge.encode(), "sha256"
            ).hex()
        return {"status": "ok", **info}

    def process(request, front, back, kind):
        if not slots.acquire(False):
            raise HTTPException(429, "Worker busy.")
        try:
            first = front.file.read(MAX_UPLOAD_BYTES + 1)
            second = back.file.read(MAX_UPLOAD_BYTES + 1) if back else None
            a, _ = _decode_uploaded_image(first, front.filename)
            b = _decode_uploaded_image(second, back.filename)[0] if back else None
            if b is not None and np.array_equal(a, b):
                raise HTTPException(400, "Duplicate images.")
            if ocr_backend is None:
                if kind == "aadhaar" and not second:
                    raise HTTPException(400, "Aadhaar requires two images.")
                try:
                    output = run_worker(Path(sys.executable), first, second, kind)
                    if (
                        request.headers.get("accept")
                        != "application/vnd.forgecatch.review+json"
                    ):
                        output.pop("review_values", None)
                    return output
                except ValueError:
                    raise HTTPException(422, "Check document sides.") from None
            raw = (
                _verify_aadhaar_images(a, b, ocr_backend=ocr_backend, debug_qr=False)
                if kind == "aadhaar"
                else _run_single_extract(
                    first, front.filename, ocr_backend=ocr_backend, debug_qr=False
                )
            )
            return minimize(raw)
        finally:
            slots.release()

    @api.post("/api/aadhaar/verify")
    def aadhaar(
        request: Request,
        front: UploadFile = File(...),
        back: UploadFile | None = File(None),
    ):
        return process(request, front, back, "aadhaar")

    @api.post("/api/extract")
    def single(request: Request, file: UploadFile = File(...)):
        return process(request, file, None, "pan")

    return api


app = create_app()
