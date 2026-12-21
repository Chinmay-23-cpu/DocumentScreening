"""End-to-end PAN pipeline tests using fabricated synthetic images only."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest
import qrcode

from ocr_module import pan_qr_adapter, pipeline, preprocess
from ocr_module.schemas import OCRToken
from ocr_module.tests.pan._synthetic_v2 import (
    build_signed_v2_qr_string,
    make_patched_opanqr_copy,
)

TODAY = date(2026, 6, 15)
OCR_MODULE_DIR = Path(__file__).resolve().parents[2]
PAN_CLEAN_PATH = Path(__file__).resolve().parents[1] / "data" / "pan_clean.png"


class _StubOCR:
    name = "pan-stub"

    def __init__(self, entries: list[tuple[str, tuple[int, int, int, int]]], fwd: list[list[float]]) -> None:
        self._entries = entries
        self._fwd = np.asarray(fwd, dtype=np.float64)

    def read(self, image: np.ndarray) -> list[OCRToken]:
        del image
        out: list[OCRToken] = []
        for text, (x1, y1, x2, y2) in self._entries:
            pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64)
            mapped = cv2.transform(pts, self._fwd).reshape(-1, 2)
            poly = [(float(px), float(py)) for px, py in mapped]
            bbox = (
                int(round(mapped[:, 0].min())),
                int(round(mapped[:, 1].min())),
                int(round(mapped[:, 0].max())),
                int(round(mapped[:, 1].max())),
            )
            out.append(OCRToken(text=text, conf=0.97, bbox=bbox, polygon=poly))
        return out


def _make_synthetic_pan_with_qr(qr_string: str, out_path: Path) -> Path:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=3,
        border=4,
    )
    qr.add_data(qr_string)
    qr.make(fit=True)
    qr_img = cv2.cvtColor(
        np.array(qr.make_image(fill_color="black", back_color="white").convert("RGB")),
        cv2.COLOR_RGB2BGR,
    )
    qh, qw = qr_img.shape[:2]
    h = max(620, qh + 120)
    w = max(1080, qw + 560)
    card = np.full((h, w, 3), 245, dtype=np.uint8)
    # Place QR in right third.
    qx = w - qw - 30
    qy = (h - qh) // 2
    card[qy : qy + qh, qx : qx + qw] = qr_img
    # Draw synthetic framed signature box in lower centre.
    cv2.rectangle(card, (240, h - 140), (540, h - 60), (40, 40, 40), 2)
    cv2.line(card, (260, h - 95), (340, h - 115), (20, 20, 90), 2)
    cv2.line(card, (340, h - 115), (420, h - 85), (20, 20, 90), 2)
    cv2.line(card, (420, h - 85), (510, h - 108), (20, 20, 90), 2)

    cv2.imwrite(str(out_path), card)
    return out_path


def test_pan_pipeline_clean_tampered_name_and_dob(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patched_main, sk = make_patched_opanqr_copy(tmp_path)
    qr_string = build_signed_v2_qr_string(
        sk,
        pan="ABCPS1234K",
        name="PRIYA SHARMA",
        fname="RAJESH SHARMA",
        dob="22/03/1995",
    )
    img_path = _make_synthetic_pan_with_qr(qr_string, tmp_path / "pan_with_qr.png")

    orig_decode = pan_qr_adapter.decode

    def _patched_decode(image_bgr, **kwargs):
        kwargs["opanqr_main_path"] = patched_main
        return orig_decode(image_bgr, **kwargs)

    monkeypatch.setattr(pan_qr_adapter, "decode", _patched_decode)

    original = preprocess.load_image(img_path)
    _, transform = preprocess.preprocess_image(original)

    def _run_with_fields(name: str, dob: str, *, debug_qr: bool = False):
        entries = [
            ("INCOME TAX DEPARTMENT", (40, 20, 460, 55)),
            ("Permanent Account Number", (40, 70, 420, 100)),
            ("ABCPS1234K", (40, 110, 260, 145)),
            ("Name", (40, 165, 120, 190)),
            (name, (40, 195, 320, 225)),
            ("Father's Name", (40, 245, 220, 270)),
            ("RAJESH SHARMA", (40, 275, 340, 305)),
            (f"DOB: {dob}", (40, 330, 280, 360)),
        ]
        return pipeline.extract(
            img_path,
            ocr_backend=_StubOCR(entries, transform.forward_matrix),
            today=TODAY,
            debug_qr=debug_qr,
        )

    # 1. Clean card with DEBUG_QR=1 -> verifies debug summary prints safely without raw string.
    res_clean = _run_with_fields("PRIYA SHARMA", "22/03/1995", debug_qr=True)
    captured = capsys.readouterr().out
    assert "=== DEBUG_QR PAN ===" in captured
    assert qr_string not in captured
    assert str(len(qr_string)) in captured

    assert res_clean["doc_type"] == "PAN"
    assert "qr_match" not in res_clean
    assert res_clean["qr"]["status"] == "OK"
    assert res_clean["qr"]["version"] == "v2"
    assert res_clean["qr"]["overall"] == "ALL_MATCH"
    assert res_clean["qr"]["signature_verified"] is True
    assert res_clean["qr"]["fields"] == {
        "pan": "ABCPS1234K",
        "name": "PRIYA SHARMA",
        "parent_name": "RAJESH SHARMA",
        "dob_or_doi": "22/03/1995",
    }
    assert res_clean["qr"]["field_comparison"]["name"]["status"] == "MATCH"
    assert res_clean["qr"]["field_comparison"]["name"]["qr"] == "PRIYA SHARMA"
    assert "QR authenticated" in res_clean["qr"]["summary"]
    assert res_clean["photo"]["qr_photo_available"] is True
    assert res_clean["photo"]["qr_photo_size"] == [96, 120]
    assert res_clean["signature_bbox"] is not None

    # 2. Tampered name -> MISMATCH naming 'name' with ocr_bbox.
    res_name = _run_with_fields("ROHAN VERMA", "22/03/1995")
    assert res_name["qr"]["overall"] == "MISMATCH"
    bad_name = {e["field"]: e for e in res_name["qr"]["mismatched_fields"]}
    assert "name" in bad_name
    assert bad_name["name"]["ocr_bbox"] is not None

    # 3. Tampered DOB -> MISMATCH naming 'dob_or_doi' with ocr_bbox.
    res_dob = _run_with_fields("PRIYA SHARMA", "11/11/1988")
    assert res_dob["qr"]["overall"] == "MISMATCH"
    bad_dob = {e["field"]: e for e in res_dob["qr"]["mismatched_fields"]}
    assert "dob_or_doi" in bad_dob
    assert bad_dob["dob_or_doi"]["ocr_bbox"] is not None


def test_pan_pipeline_old_no_qr_layout_returns_qr_not_present() -> None:
    if not PAN_CLEAN_PATH.is_file():
        pytest.skip("pan_clean.png not available")
    img = preprocess.load_image(PAN_CLEAN_PATH)
    _, transform = preprocess.preprocess_image(img)
    entries = [
        ("INCOME TAX DEPARTMENT", (40, 20, 420, 50)),
        ("ABCPS1234K", (260, 180, 480, 210)),
        ("Name", (260, 230, 340, 255)),
        ("PRIYA SHARMA", (260, 260, 490, 290)),
        ("Father's Name", (260, 310, 410, 335)),
        ("RAJESH SHARMA", (260, 340, 510, 370)),
        ("22/03/1995", (260, 400, 420, 430)),
    ]
    res = pipeline.extract(
        PAN_CLEAN_PATH,
        ocr_backend=_StubOCR(entries, transform.forward_matrix),
        today=TODAY,
    )
    assert res["doc_type"] == "PAN"
    assert res["qr"]["status"] == "QR_NOT_PRESENT"
    assert res["qr"]["overall"] == "QR_UNAVAILABLE"
    assert res["photo"]["qr_photo_available"] is False
    assert res["photo"]["face_match"] is None
    assert res["photo"]["face_match_reason"] == "QR_PHOTO_MISSING"


def test_no_aadhaar_imports_in_pan_modules() -> None:
    pan_files = sorted(OCR_MODULE_DIR.glob("pan_*.py"))
    assert len(pan_files) >= 5
    forbidden = {"aadhaar_extractor", "qr_aadhaar"}
    for path in pan_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name for f in forbidden), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(f in mod for f in forbidden), f"{path} imports from {mod}"
