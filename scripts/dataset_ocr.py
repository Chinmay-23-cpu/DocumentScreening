"""Offline batch worker for the fixed local demo. Emit measurements only."""

import csv
import json
import sys
import contextlib
from pathlib import Path
import os
import tempfile

import cv2
from ocr_module.api import (
    _decode_uploaded_image,
    _verify_aadhaar_images,
    _run_single_extract,
)
from ocr_module.evidence import minimize
from screening.reference_matcher import match, library, ROOT


def extract(row):
    kind = row["document"]
    payload = (ROOT / row["image_path"]).read_bytes()
    image = _decode_uploaded_image(payload, None)[0]
    selected = match(image, kind)
    if not selected:
        raise ValueError("Missing enrollment")
    if kind == "pan":
        raw = _run_single_extract(payload, None, ocr_backend=None, debug_qr=False)
    else:
        # A single altered side is always paired with its unchanged counterpart.
        partner = "aadhaar_back" if kind == "aadhaar_front" else "aadhaar_front"
        (other,) = [
            r.image for r in library(partner) if r.group == selected.original.group
        ]
        front, back = (image, other) if kind == "aadhaar_front" else (other, image)
        raw = _verify_aadhaar_images(front, back, ocr_backend=None, debug_qr=False)
    safe = minimize(raw)
    safe.pop("masked", None)
    return safe


if __name__ == "__main__":
    cv2.setNumThreads(2)
    start, step = map(int, sys.argv[1:])
    with tempfile.TemporaryDirectory() as folder:
        tempfile.tempdir = folder
        os.environ["TMPDIR"] = folder
        for i, row in enumerate(csv.DictReader(open(ROOT / "manifest.csv"))):
            if i % step != start:
                continue
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    result = extract(row)
                except Exception as e:
                    result = {"error": type(e).__name__}
            print(json.dumps([i, result], allow_nan=False), flush=True)
