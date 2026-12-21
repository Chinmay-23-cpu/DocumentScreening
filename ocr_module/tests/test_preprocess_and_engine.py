"""Tests for preprocessing transform inversion, OCR engine mapping, and doc classifier."""

from __future__ import annotations

import cv2
import numpy as np

from ocr_module.doc_classifier import classify_document
from ocr_module.ocr_engine import run_ocr
from ocr_module.preprocess import preprocess_image
from ocr_module.schemas import DocType, OCRToken


class _StubBackend:
    name = "stub"

    def __init__(self, tokens: list[OCRToken]) -> None:
        self._tokens = tokens

    def read(self, image: np.ndarray) -> list[OCRToken]:
        del image
        return self._tokens


def test_preprocess_skew_and_upscale_bbox_round_trip() -> None:
    # Build small synthetic text-line image rotated by +6 degrees.
    base = np.full((300, 500), 255, dtype=np.uint8)
    for y in range(60, 260, 45):
        cv2.putText(base, "GOVERNMENT OF INDIA", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)

    orig_box = (40, 82, 360, 108)
    rot_m = cv2.getRotationMatrix2D((250.0, 150.0), 6.0, 1.0)
    skewed = cv2.warpAffine(base, rot_m, (500, 300), borderValue=255)

    # Project original box corners into skewed image space.
    corners = np.array(
        [[[orig_box[0], orig_box[1]], [orig_box[2], orig_box[1]],
          [orig_box[2], orig_box[3]], [orig_box[0], orig_box[3]]]],
        dtype=np.float64,
    )
    skewed_corners = cv2.transform(corners, rot_m).reshape(-1, 2)

    processed, meta = preprocess_image(skewed, target_min_side=600)
    assert meta.scale > 1.5
    assert abs(meta.rotation_deg) > 1.0

    # Forward-map skewed corners into processed space, then back through run_ocr.
    fwd = np.asarray(meta.forward_matrix, dtype=np.float64)
    proc_corners = cv2.transform(skewed_corners.reshape(-1, 1, 2), fwd).reshape(-1, 2)
    proc_poly = [(float(x), float(y)) for x, y in proc_corners]
    proc_bbox = (
        int(round(proc_corners[:, 0].min())),
        int(round(proc_corners[:, 1].min())),
        int(round(proc_corners[:, 0].max())),
        int(round(proc_corners[:, 1].max())),
    )

    mapped_tokens, warnings = run_ocr(
        processed,
        meta,
        backend=_StubBackend([OCRToken(text="TEST", conf=0.99, bbox=proc_bbox, polygon=proc_poly)]),
    )
    assert warnings == []
    expected = (
        int(round(skewed_corners[:, 0].min())),
        int(round(skewed_corners[:, 1].min())),
        int(round(skewed_corners[:, 0].max())),
        int(round(skewed_corners[:, 1].max())),
    )
    for got, exp in zip(mapped_tokens[0].bbox, expected):
        assert abs(got - exp) <= 2


def test_doc_classifier_aadhaar_pan_unknown() -> None:
    aad_tokens = [
        OCRToken(text="Government of India", conf=0.95, bbox=(0, 0, 100, 20)),
        OCRToken(text="Unique Identification Authority of India", conf=0.95, bbox=(0, 25, 200, 45)),
    ]
    pan_tokens = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.95, bbox=(0, 0, 200, 20)),
        OCRToken(text="Permanent Account Number Card", conf=0.95, bbox=(0, 25, 220, 45)),
    ]
    unk_tokens = [OCRToken(text="RANDOM RECEIPT TOTAL 500", conf=0.95, bbox=(0, 0, 100, 20))]

    assert classify_document(aad_tokens)[0] == DocType.AADHAAR
    assert classify_document(pan_tokens)[0] == DocType.PAN
    doc_type, _score, warnings = classify_document(unk_tokens)
    assert doc_type == DocType.UNKNOWN
    assert warnings
