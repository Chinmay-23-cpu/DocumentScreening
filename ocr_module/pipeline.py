"""End-to-end OCR extraction pipeline for Aadhaar and PAN cards."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from .evidence import stage, minimize
from .aadhaar_extractor import extract_aadhaar
from .doc_classifier import classify_document
from .ocr_engine import OCRBackend, run_ocr
from .pan_extractor import extract_pan
from .preprocess import load_image, preprocess_image
from .qr_aadhaar import verify_aadhaar_qr
from .schemas import DocType, ExtractionResult


def _rotate_bbox_back(bbox, turns: int, orig_w: int, orig_h: int):
    """Map a bbox from np.rot90(img, turns) coordinates back to the original image."""
    x1, y1, x2, y2 = bbox
    turns %= 4
    if turns == 0:
        return bbox
    pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    mapped = []
    for rx, ry in pts:
        if turns == 1:  # rot90 CCW: (x, y) -> (orig_w - 1 - ry, rx)
            mapped.append((orig_w - 1 - ry, rx))
        elif turns == 2:
            mapped.append((orig_w - 1 - rx, orig_h - 1 - ry))
        else:  # turns == 3 (270 CCW / 90 CW)
            mapped.append((ry, orig_h - 1 - rx))
    xs = [p[0] for p in mapped]
    ys = [p[1] for p in mapped]
    return (
        max(0, min(orig_w, int(round(min(xs))))),
        max(0, min(orig_h, int(round(min(ys))))),
        max(0, min(orig_w, int(round(max(xs))))),
        max(0, min(orig_h, int(round(max(ys))))),
    )


def _detect_with_orientation(original, *, ocr_backend, paddle_lang):
    import numpy as np
    from .schemas import OCRToken

    processed, transform = preprocess_image(original)
    stage(6)
    tokens, warnings = run_ocr(
        processed, transform, backend=ocr_backend, paddle_lang=paddle_lang
    )
    stage(5)
    doc_type, score, cls_warnings = classify_document(tokens)
    best = (doc_type, score, cls_warnings, tokens, warnings, 0)
    if doc_type == DocType.UNKNOWN and ocr_backend is None:
        orig_h, orig_w = original.shape[:2]
        for turns in (2, 1, 3):
            rotated = np.ascontiguousarray(np.rot90(original, turns))
            r_proc, r_tr = preprocess_image(rotated, deskew_enabled=False)
            r_tokens, r_warnings = run_ocr(
                r_proc, r_tr, backend=None, paddle_lang=paddle_lang
            )
            r_dt, r_score, r_cls = classify_document(r_tokens)
            if r_dt != DocType.UNKNOWN and r_score > best[1]:
                best = (r_dt, r_score, r_cls, r_tokens, r_warnings, turns)
                break
        doc_type, score, cls_warnings, tokens, warnings, turns = best
        if turns:
            warnings = list(warnings) + [f"ORIENTATION_CORRECTED_{turns * 90}"]
            return doc_type, score, cls_warnings, tokens, warnings, turns, (orig_w, orig_h)
    return doc_type, score, cls_warnings, tokens, warnings, 0, (original.shape[1], original.shape[0])


def extract(
    image_path: str | Path,
    *,
    ocr_backend: OCRBackend | None = None,
    paddle_lang: str = "en",
    min_conf: float = 0.5,
    today: date | None = None,
    debug_qr: bool | None = None,
    pan_requested: bool = False,
    return_internal: bool = False,
) -> dict[str, Any]:
    """Run Step 1 OCR extraction, validation, and Aadhaar QR match on an image.

    Returns a JSON-serializable dict:
        {doc_type, fields, validation, [qr_match for AADHAAR], warnings}
    """
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    original = (
        load_image(image_path) if isinstance(image_path, (str, Path)) else image_path
    )
    stage(4)
    orient_turns = 0
    orig_w, orig_h = original.shape[1], original.shape[0]
    qr_future = None
    qr_pool: ThreadPoolExecutor | None = None
    if pan_requested and ocr_backend is None:
        from . import pan_qr_adapter

        qr_pool = ThreadPoolExecutor(max_workers=1)
        qr_future = qr_pool.submit(pan_qr_adapter.decode, original, debug_qr=debug_qr)
    try:
        doc_type, _score, cls_warnings, tokens, warnings, orient_turns, (orig_w, orig_h) = (
            _detect_with_orientation(
                original, ocr_backend=ocr_backend, paddle_lang=paddle_lang
            )
        )
    except RuntimeError:
        if qr_pool is not None:
            qr_pool.shutdown(wait=False)
        if not pan_requested:
            raise
        doc_type, cls_warnings, tokens, warnings = (
            DocType.UNKNOWN,
            [],
            [],
            ["OCR_BACKEND_UNAVAILABLE"],
        )
        qr_future = None
        qr_pool = None
    warnings.extend(cls_warnings)
    work_image = (
        np.ascontiguousarray(np.rot90(original, orient_turns))
        if orient_turns
        else original
    )

    if doc_type == DocType.AADHAAR:
        if qr_pool is not None:
            qr_pool.shutdown(wait=False)
        fields, validation, ext_warnings = extract_aadhaar(
            tokens, work_image, min_conf=min_conf, today=today
        )
        if orient_turns:
            for field in fields.values():
                if field.bbox is not None:
                    field.bbox = _rotate_bbox_back(field.bbox, orient_turns, orig_w, orig_h)
        warnings.extend(ext_warnings)
        qr_match = verify_aadhaar_qr(original, fields, today=today, debug_qr=debug_qr)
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

    if doc_type == DocType.PAN or pan_requested:
        from . import pan_photo, pan_qr_adapter, pan_qr_match

        stage(7)
        fields, validation, ext_warnings = extract_pan(
            tokens, work_image, min_conf=min_conf, today=today
        )
        if ocr_backend is None and tokens:
            from .ocr_engine import retry_fields
            fields, validation, ext_warnings = retry_fields(
                work_image, (fields, validation, ext_warnings),
                lambda ts, img: extract_pan(ts, img, min_conf=min_conf, today=today),
                ("name", "pan_number", "dob"))
        if orient_turns:
            for field in fields.values():
                if field.bbox is not None:
                    field.bbox = _rotate_bbox_back(field.bbox, orient_turns, orig_w, orig_h)
        warnings.extend(ext_warnings)

        try:
            stage(8)
            if qr_future is not None:
                qr_result = qr_future.result()
                if orient_turns and qr_result.status != "OK":
                    qr_result = pan_qr_adapter.decode(work_image, debug_qr=debug_qr)
            else:
                qr_result = pan_qr_adapter.decode(work_image, debug_qr=debug_qr)
        except Exception as exc:
            warnings.append(f"PAN_QR_ERROR: {type(exc).__name__}")
            qr_result = pan_qr_adapter.PanQrResult(
                status="LIBRARY_ERROR",
                raw_meta={"message": type(exc).__name__, "warnings": []},
            )
        finally:
            if qr_pool is not None:
                qr_pool.shutdown(wait=False)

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
            stage(10)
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
            stage(11)
            media = pan_photo.analyze_pan_media(
                work_image,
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

        qr_bbox = qr_result.raw_meta.get("qr_bbox")
        card_photo_bbox = media["card_photo_bbox"]
        sig_bbox = media["signature_bbox"]
        if orient_turns:
            if qr_bbox and len(qr_bbox) == 4:
                qr_bbox = list(_rotate_bbox_back(tuple(qr_bbox), orient_turns, orig_w, orig_h))
            if card_photo_bbox and len(card_photo_bbox) == 4:
                card_photo_bbox = list(_rotate_bbox_back(tuple(card_photo_bbox), orient_turns, orig_w, orig_h))
            if sig_bbox and len(sig_bbox) == 4:
                sig_bbox = list(_rotate_bbox_back(tuple(sig_bbox), orient_turns, orig_w, orig_h))

        out = {
            "doc_type": DocType.PAN.value,
            "sides": {"front": doc_type.value},
            "fields": {
                name: field.model_dump_compact() for name, field in fields.items()
            },
            "validation": validation,
            "qr": {
                "region": qr_bbox,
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
                "card_photo_bbox": card_photo_bbox,
                "qr_photo_available": media["qr_photo_available"],
                "qr_photo_size": media["qr_photo_size"],
                "face_match": media["face_match"],
                "face_match_reason": media["face_match_reason"],
            },
            "signature_bbox": sig_bbox,
            "warnings": warnings,
        }
        if return_internal:
            out["_qr_photo_bytes"] = qr_result.photo_bytes
        return out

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
    try:
        output = minimize(extract(args[0]))
    except Exception:
        print("Local extraction failed.", file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
