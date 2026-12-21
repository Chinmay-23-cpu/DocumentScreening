"""OPANqr smoke tests: real-card private fixture (skips if absent) + throwaway-key signed v2 vector."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ocr_module.pan_qr_adapter import decode_v2_string
from ocr_module.tests.pan._synthetic_v2 import (
    build_signed_v2_qr_string,
    make_patched_opanqr_copy,
)

PRIVATE_DIR = Path(__file__).parent / "fixtures" / "private"
SAMPLE_V2_PATH = PRIVATE_DIR / "sample_v2.txt"
EXPECTED_PATH = PRIVATE_DIR / "expected.json"
PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


def test_real_card_v2_smoke() -> None:
    if not SAMPLE_V2_PATH.is_file() or not EXPECTED_PATH.is_file():
        pytest.skip(
            "Real-card private fixtures not present "
            f"(expected {SAMPLE_V2_PATH} and {EXPECTED_PATH}). "
            "Place consented/real fixture files under fixtures/private/ (gitignored) to run this smoke test."
        )

    qr_string = SAMPLE_V2_PATH.read_text(encoding="utf-8").strip()
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))

    result = decode_v2_string(qr_string)
    assert result.status == "OK"
    assert result.version == "v2"
    assert result.signature_verified is True
    assert result.fields["pan"] is not None
    assert PAN_RE.match(result.fields["pan"])
    assert result.photo_bytes is not None and len(result.photo_bytes) > 0
    assert result.photo_size is not None and result.photo_size[0] > 0 and result.photo_size[1] > 0

    for key in ("pan", "name", "parent_name", "dob_or_doi"):
        if key in expected:
            assert result.fields[key] == expected[key]


def test_fabricated_signed_v2_genuine_tampered_garbage(tmp_path: Path) -> None:
    patched_main, sk = make_patched_opanqr_copy(tmp_path)

    # 1. Genuine signature -> OK + signature_verified True + photo decodes as PNG.
    genuine_str = build_signed_v2_qr_string(
        sk,
        pan="ABCPS1234K",
        name="PRIYA SHARMA",
        fname="RAJESH SHARMA",
        dob="22/03/1995",
        include_unknown_blob_in_part1=True,
        tamper_signature=False,
    )
    assert genuine_str.isdigit()
    assert len(genuine_str) > 500

    res_ok = decode_v2_string(genuine_str, opanqr_main_path=patched_main)
    assert res_ok.status == "OK", f"Unexpected status={res_ok.status}, meta={res_ok.raw_meta}"
    assert res_ok.version == "v2"
    assert res_ok.signature_verified is True
    assert res_ok.fields == {
        "pan": "ABCPS1234K",
        "name": "PRIYA SHARMA",
        "parent_name": "RAJESH SHARMA",
        "dob_or_doi": "22/03/1995",
    }
    assert res_ok.photo_bytes is not None and res_ok.photo_bytes.startswith(b"\x89PNG")
    assert res_ok.photo_size == (96, 120)

    # 2. Tampered signature -> signature_verified False, SIGNATURE_INVALID warning, fields/photo still recovered.
    tampered_str = build_signed_v2_qr_string(
        sk,
        pan="ABCPS1234K",
        name="PRIYA SHARMA",
        fname="RAJESH SHARMA",
        dob="22/03/1995",
        tamper_signature=True,
    )
    res_bad = decode_v2_string(tampered_str, opanqr_main_path=patched_main)
    assert res_bad.status == "OK"
    assert res_bad.signature_verified is False
    assert "SIGNATURE_INVALID" in res_bad.raw_meta.get("warnings", [])
    assert res_bad.fields["pan"] == "ABCPS1234K"
    assert res_bad.photo_size == (96, 120)

    # 3. Garbage input -> QR_DECODE_FAILED, never raises.
    garbage_str = "9" * 600
    res_garbage = decode_v2_string(garbage_str, opanqr_main_path=patched_main)
    assert res_garbage.status == "QR_DECODE_FAILED"
    assert res_garbage.signature_verified is None
