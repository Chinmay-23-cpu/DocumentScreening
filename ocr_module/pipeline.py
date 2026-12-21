"""End-to-end OCR extraction pipeline for Aadhaar and PAN cards."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from .aadhaar_extractor import extract_aadhaar
from .doc_classifier import classify_document
from .ocr_engine import OCRBackend, run_ocr
from .pan_extractor import extract_pan
from .preprocess import load_image, preprocess_image
from .qr_aadhaar import verify_aadhaar_qr
from .schemas import DocType, ExtractionResult


def extract(
    image_path: str | Path,
    *,
    ocr_backend: OCRBackend | None = None,
    paddle_lang: str = "en",
    min_conf: float = 0.5,
    today: date | None = None,
    debug_qr: bool | None = None,
) -> dict[str, Any]:
    """Run Step 1 OCR extraction, validation, and Aadhaar QR match on an image.

    Returns a JSON-serializable dict:
        {doc_type, fields, validation, [qr_match for AADHAAR], warnings}
    """
    original = load_image(image_path)
    processed, transform = preprocess_image(original)
    tokens, warnings = run_ocr(
        processed, transform, backend=ocr_backend, paddle_lang=paddle_lang
    )

    doc_type, _score, cls_warnings = classify_document(tokens)
    warnings.extend(cls_warnings)

    if doc_type == DocType.AADHAAR:
        fields, validation, ext_warnings = extract_aadhaar(
            tokens, original, min_conf=min_conf, today=today
        )
        warnings.extend(ext_warnings)
        qr_match = verify_aadhaar_qr(
            original, fields, today=today, debug_qr=debug_qr
        )
        if not qr_match.qr_decoded and qr_match.reason:
            warnings.append(qr_match.reason)
        result = ExtractionResult(
            doc_type=doc_type,
            fields=fields,
            validation=validation,
            qr_match=qr_match,
            warnings=warnings,
        )
        return result.to_result_dict()

    if doc_type == DocType.PAN:
        from . import pan_debug, pan_photo, pan_qr_adapter, pan_qr_match

        fields, validation, ext_warnings = extract_pan(
            tokens, original, min_conf=min_conf, today=today
        )
        warnings.extend(ext_warnings)

        try:
            qr_result = pan_qr_adapter.decode(original, debug_qr=debug_qr)
        except Exception as exc:
            warnings.append(f"PAN_QR_ERROR: {type(exc).__name__}")
            qr_result = pan_qr_adapter.PanQrResult(
                status="LIBRARY_ERROR",
                raw_meta={"message": type(exc).__name__, "warnings": []},
            )

        for qr_warn in qr_result.raw_meta.get("warnings", []) or []:
            if qr_warn not in warnings:
                warnings.append(qr_warn)
        if qr_result.status in {
            "QR_NOT_PRESENT",
            "QR_NOT_FOUND",
            "QR_DECODE_FAILED",
            "QR_FORMAT_UNSUPPORTED",
            "LIBRARY_ERROR",
        }:
            if qr_result.status not in warnings:
                warnings.append(qr_result.status)

        try:
            match_result = pan_qr_match.match_pan_qr(fields, qr_result, today=today)
        except Exception as exc:
            warnings.append(f"PAN_QR_MATCH_ERROR: {type(exc).__name__}")
            match_result = {
                "overall": "QR_UNAVAILABLE",
                "fields": {},
                "fields_matched": [],
                "mismatched_fields": [],
                "summary": "QR comparison failed.",
                "warnings": [],
            }
        for match_warn in match_result.get("warnings", []) or []:
            if match_warn not in warnings:
                warnings.append(match_warn)

        try:
            media = pan_photo.analyze_pan_media(
                original,
                qr_result.photo_bytes,
                qr_result.photo_size,
                qr_bbox=qr_result.raw_meta.get("qr_bbox"),
                debug_qr=debug_qr,
            )
        except Exception as exc:
            warnings.append(f"PAN_PHOTO_ERROR: {type(exc).__name__}")
            media = {
                "card_photo_bbox": None,
                "qr_photo_available": False,
                "qr_photo_size": None,
                "face_match": None,
                "face_match_reason": type(exc).__name__,
                "signature_bbox": None,
                "warnings": [],
            }
        for media_warn in media.get("warnings", []) or []:
            if media_warn not in warnings:
                warnings.append(media_warn)

        pan_debug.emit_debug_summary(
            adapter_status=qr_result.status,
            decoder=qr_result.raw_meta.get("decoder"),
            variant=qr_result.raw_meta.get("variant"),
            version=qr_result.version,
            qr_fields=qr_result.fields,
            payload_length=int(qr_result.raw_meta.get("payload_length") or 0),
            photo_bytes_len=len(qr_result.photo_bytes) if qr_result.photo_bytes else 0,
            photo_size=media["qr_photo_size"],
            match_fields=match_result.get("fields", {}),
            overall_match=match_result["overall"],
            signature_verified=qr_result.signature_verified,
            face_match=media["face_match"],
            signature_bbox=media["signature_bbox"],
            debug_qr=debug_qr,
        )

        return {
            "doc_type": DocType.PAN.value,
            "fields": {
                name: field.model_dump_compact() for name, field in fields.items()
            },
            "validation": validation,
            "qr": {
                "status": qr_result.status,
                "version": qr_result.version,
                "overall": match_result["overall"],
                "summary": match_result["summary"],
                "fields": dict(qr_result.fields or {}),
                "field_comparison": match_result.get("fields", {}),
                "fields_matched": match_result["fields_matched"],
                "mismatched_fields": match_result["mismatched_fields"],
                "signature_verified": qr_result.signature_verified,
                "decoder": qr_result.raw_meta.get("decoder"),
                "variant": qr_result.raw_meta.get("variant"),
            },
            "photo": {
                "card_photo_bbox": media["card_photo_bbox"],
                "qr_photo_available": media["qr_photo_available"],
                "qr_photo_size": media["qr_photo_size"],
                "face_match": media["face_match"],
                "face_match_reason": media["face_match_reason"],
            },
            "signature_bbox": media["signature_bbox"],
            "warnings": warnings,
        }

    result = ExtractionResult(
        doc_type=DocType.UNKNOWN,
        fields={},
        validation={},
        warnings=warnings,
    )
    return result.to_result_dict()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing extracted JSON for a single image path."""
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: python -m ocr_module.pipeline <image_path>", file=sys.stderr)
        return 2
    output = extract(args[0])
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
