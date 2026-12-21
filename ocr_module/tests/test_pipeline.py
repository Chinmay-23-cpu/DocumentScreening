"""End-to-end pipeline tests using synthetic dummy card images in tests/data."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_module.pipeline import extract
from ocr_module.preprocess import load_image, preprocess_image
from ocr_module.schemas import OCRToken
from ocr_module.tests.generate_samples import DATA_DIR, generate_all

TODAY = date(2026, 6, 15)


class _ManifestOCRBackend:
    """Deterministic OCR stub projecting manifest ground-truth boxes into processed coords."""

    name = "manifest-stub"

    def __init__(self, entries: list[dict], forward_matrix: list[list[float]]) -> None:
        self._entries = entries
        self._fwd = np.asarray(forward_matrix, dtype=np.float64)

    def read(self, image: np.ndarray) -> list[OCRToken]:
        del image
        tokens: list[OCRToken] = []
        for entry in self._entries:
            x1, y1, x2, y2 = entry["bbox"]
            pts = np.array(
                [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64
            )
            mapped = cv2.transform(pts, self._fwd).reshape(-1, 2)
            poly = [(float(px), float(py)) for px, py in mapped]
            bbox = (
                int(round(mapped[:, 0].min())),
                int(round(mapped[:, 1].min())),
                int(round(mapped[:, 0].max())),
                int(round(mapped[:, 1].max())),
            )
            tokens.append(
                OCRToken(
                    text=entry["text"],
                    conf=float(entry["conf"]),
                    bbox=bbox,
                    polygon=poly,
                )
            )
        return tokens


def _backend_for(meta: dict) -> _ManifestOCRBackend:
    image = load_image(DATA_DIR / meta["image"])
    _processed, transform = preprocess_image(image)
    return _ManifestOCRBackend(meta["tokens"], transform.forward_matrix)


@pytest.fixture(scope="module")
def sample_manifest() -> dict:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return generate_all(DATA_DIR)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _find_expected_bbox(meta: dict, text: str) -> list[int]:
    for entry in meta["tokens"]:
        if entry["text"] == text:
            return entry["bbox"]
    raise AssertionError(f"Expected token {text!r} not in manifest")


def _assert_bbox_close(got: list[int], expected: list[int], tol: int = 3) -> None:
    assert len(got) == 4
    for g, e in zip(got, expected):
        assert abs(g - e) <= tol, f"bbox mismatch: got={got}, expected={expected}"


def test_pipeline_aadhaar_secure_qr_all_match(sample_manifest: dict) -> None:
    meta = sample_manifest["aadhaar_secure_clean"]
    result = extract(
        DATA_DIR / meta["image"],
        ocr_backend=_backend_for(meta),
        today=TODAY,
    )
    assert result["doc_type"] == "AADHAAR"
    assert result["fields"]["aadhaar_number"]["value"] is not None
    assert result["fields"]["name"]["value"] == "AARAV MEHTA"
    _assert_bbox_close(
        result["fields"]["name"]["bbox"], _find_expected_bbox(meta, "AARAV MEHTA")
    )
    assert result["fields"]["dob"]["value"] == "14/05/1992"
    assert result["fields"]["gender"]["value"] == "MALE"
    assert result["fields"]["vid"]["value"] == "9123 4567 8901 2345"
    assert result["validation"]["uid_format_ok"] is True
    assert result["validation"]["uid_first_digit_ok"] is True
    assert result["validation"]["uid_verhoeff_ok"] is True
    assert result["validation"]["dob_valid"] is True
    assert result["validation"]["gender_valid"] is True

    qr = result["qr_match"]
    assert qr["qr_decoded"] is True
    assert qr["qr_format"] == "SECURE_QR"
    assert qr["signature_verified"] is None
    assert qr["overall"] == "ALL_MATCH"
    assert qr["mismatched_fields"] == []


def test_pipeline_aadhaar_altered_name_and_dob_qr_mismatch(sample_manifest: dict) -> None:
    meta = sample_manifest["aadhaar_secure_mismatch"]
    result = extract(
        DATA_DIR / meta["image"],
        ocr_backend=_backend_for(meta),
        today=TODAY,
    )
    assert result["doc_type"] == "AADHAAR"
    qr = result["qr_match"]
    assert qr["qr_decoded"] is True
    assert qr["qr_format"] == "SECURE_QR"
    assert qr["overall"] == "MISMATCH"
    bad_fields = {entry["field"]: entry for entry in qr["mismatched_fields"]}
    assert set(bad_fields.keys()) == {"name", "dob"}
    assert bad_fields["name"]["ocr"] == "ROHAN VERMA"
    assert bad_fields["name"]["qr"] == "AARAV MEHTA"
    _assert_bbox_close(
        bad_fields["name"]["bbox"], _find_expected_bbox(meta, "ROHAN VERMA")
    )
    _assert_bbox_close(
        bad_fields["dob"]["bbox"], _find_expected_bbox(meta, "DOB: 29/11/1988")
    )


def test_pipeline_aadhaar_xml_qr_year_of_birth(sample_manifest: dict) -> None:
    meta = sample_manifest["aadhaar_xml_yob"]
    result = extract(
        DATA_DIR / meta["image"],
        ocr_backend=_backend_for(meta),
        today=TODAY,
    )
    assert result["doc_type"] == "AADHAAR"
    assert result["fields"]["dob"]["value"] is None
    assert result["fields"]["dob"]["reason_code"] == "NOT_FOUND"
    assert result["fields"]["year_of_birth"]["value"] == "1990"
    assert result["validation"]["dob_valid"] is True
    assert result["qr_match"]["qr_format"] == "XML_QR"
    assert result["qr_match"]["overall"] == "ALL_MATCH"


def test_pipeline_pan_clean_with_photo_and_signature_bboxes(sample_manifest: dict) -> None:
    meta = sample_manifest["pan_clean"]
    result = extract(
        DATA_DIR / meta["image"],
        ocr_backend=_backend_for(meta),
        today=TODAY,
    )
    assert result["doc_type"] == "PAN"
    assert "qr_match" not in result
    assert result["fields"]["pan_number"]["value"] == "ABCPS1234K"
    assert result["fields"]["name"]["value"] == "PRIYA SHARMA"
    assert result["fields"]["father_name"]["value"] == "RAJESH SHARMA"
    assert result["fields"]["dob"]["value"] == "22/03/1995"
    _assert_bbox_close(
        result["fields"]["name"]["bbox"], _find_expected_bbox(meta, "PRIYA SHARMA")
    )
    _assert_bbox_close(result["fields"]["photo_region"]["bbox"], meta["photo_box"], tol=5)
    _assert_bbox_close(result["fields"]["signature_region"]["bbox"], meta["sig_box"], tol=5)
    assert result["validation"]["pan_format_ok"] is True
    assert result["validation"]["entity_type"] == "P"
    assert result["validation"]["entity_type_valid"] is True
    assert result["validation"]["pan_char5_matches_name"] is True
    assert result["validation"]["dob_valid"] is True
    assert result["validation"]["name_format_ok"] is True
    assert result["validation"]["father_name_format_ok"] is True
