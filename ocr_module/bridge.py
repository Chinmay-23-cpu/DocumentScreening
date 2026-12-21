"""CLI bridge used by screening.pipeline_bridge when the OCR HTTP service isn't running."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fastapi import HTTPException

from .api import _decode_uploaded_image, _verify_aadhaar_images
from .pipeline import extract


def _emit_error(detail: str, status_code: int = 400) -> int:
    sys.stdout.write(json.dumps({"error": detail, "status_code": status_code}, ensure_ascii=False) + "\n")
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 OCR extraction and output JSON.")
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, default=None)
    parser.add_argument("--doc-type", choices=("aadhaar", "pan"), default=None)
    args = parser.parse_args(argv)

    if args.doc_type == "aadhaar" and args.back is None:
        return _emit_error("Aadhaar screening requires two images (front and back).", 400)
    if args.doc_type == "pan" and args.back is not None:
        return _emit_error("PAN screening requires only one image.", 400)

    try:
        front_raw = args.front.read_bytes()
        front_img, _ = _decode_uploaded_image(front_raw, args.front.name, label="front")

        back_img = None
        if args.back is not None:
            back_raw = args.back.read_bytes()
            back_img, _ = _decode_uploaded_image(back_raw, args.back.name, label="back")

        if args.doc_type == "pan":
            result = extract(args.front)
            if str(result.get("doc_type") or "").upper() == "AADHAAR":
                return _emit_error(
                    "Detected an Aadhaar card. Select Aadhaar and upload both front and back images.",
                    422,
                )
        elif args.doc_type == "aadhaar" or back_img is not None:
            result = _verify_aadhaar_images(
                front_img, back_img, ocr_backend=None, debug_qr=None
            )
            result.setdefault("doc_type", "AADHAAR")
        else:
            # Single upload without explicit doc_type: try full extract; enrich if Aadhaar.
            single = extract(args.front)
            if single.get("doc_type") == "AADHAAR":
                result = _verify_aadhaar_images(
                    front_img, None, ocr_backend=None, debug_qr=None
                )
                result["doc_type"] = "AADHAAR"
            else:
                result = single
    except HTTPException as exc:
        return _emit_error(str(exc.detail), exc.status_code)

    # Emit compact JSON on the final line so callers ignore library stdout warnings.
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
