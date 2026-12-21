"""CLI bridge used by screening.pipeline_bridge when the OCR HTTP service isn't running."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import _decode_uploaded_image, _verify_aadhaar_images
from .pipeline import extract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 OCR extraction and output JSON.")
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, default=None)
    args = parser.parse_args(argv)

    front_raw = args.front.read_bytes()
    front_img, _ = _decode_uploaded_image(front_raw, args.front.name, label="front")

    back_img = None
    if args.back is not None:
        back_raw = args.back.read_bytes()
        back_img, _ = _decode_uploaded_image(back_raw, args.back.name, label="back")

    if back_img is not None:
        result = _verify_aadhaar_images(
            front_img, back_img, ocr_backend=None, debug_qr=None
        )
        result.setdefault("doc_type", "AADHAAR")
    else:
        # Single upload: try full Aadhaar/PAN extract; if Aadhaar, enrich with QR+face payload.
        single = extract(args.front)
        if single.get("doc_type") == "AADHAAR":
            result = _verify_aadhaar_images(
                front_img, None, ocr_backend=None, debug_qr=None
            )
            result["doc_type"] = "AADHAAR"
        else:
            result = single

    # Emit compact JSON on the final line so callers ignore library stdout warnings.
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
