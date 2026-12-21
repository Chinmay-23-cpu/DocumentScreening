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
        fields, validation, ext_warnings = extract_pan(
            tokens, original, min_conf=min_conf, today=today
        )
        warnings.extend(ext_warnings)
        result = ExtractionResult(
            doc_type=doc_type,
            fields=fields,
            validation=validation,
            warnings=warnings,
        )
        return result.to_result_dict()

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
