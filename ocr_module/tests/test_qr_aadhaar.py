"""Tests for Aadhaar Secure QR / XML QR parsing, matching, mismatch reporting, and DEBUG_QR."""

from __future__ import annotations

import zlib
from datetime import date

import pytest

from ocr_module.qr_aadhaar import (
    SecureQRFormatError,
    match_qr_against_ocr,
    parse_aadhaar_qr_payload,
    parse_secure_qr,
)
from ocr_module.schemas import ExtractedField
from ocr_module.tests.generate_samples import build_secure_qr_payload

TODAY = date(2026, 6, 15)


def test_parse_secure_qr_standard_ignores_ff_in_photo() -> None:
    payload = build_secure_qr_payload(
        reference_id="012720240101123045123",
        name="AARAV MEHTA",
        dob="14-05-1992",
        gender="M",
        email_mobile_status="0",
        version=None,
        include_ff_in_photo=True,
    )
    fmt, data = parse_aadhaar_qr_payload(payload, today=TODAY)
    assert fmt == "SECURE_QR"
    assert data["name"] == "AARAV MEHTA"
    assert data["dob"] == "14-05-1992"
    assert data["gender"] == "MALE"
    assert data["reference_id"] == "012720240101123045123"
    assert data["last4"] == "0127"


def test_parse_secure_qr_v2_layout() -> None:
    payload = build_secure_qr_payload(
        reference_id="889920240101123045123",
        name="MEERA NAIR",
        dob="1990",
        gender="F",
        email_mobile_status="3",
        version="V2",
        last_4_mobile="4321",
        include_ff_in_photo=True,
    )
    data = parse_secure_qr(payload, today=TODAY)
    assert data["name"] == "MEERA NAIR"
    assert data["dob"] == "1990"
    assert data["gender"] == "FEMALE"
    assert data["last4"] == "8899"


def test_parse_secure_qr_fails_loudly_on_bad_layout() -> None:
    # Only 4 fields instead of 16 -> must raise SecureQRFormatError loudly.
    bad_raw = b"0\xff1234\xffNAME\xff01-01-1990\xff" + (b"\xaa" * 256)
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz = comp.compress(bad_raw) + comp.flush()
    payload = str(int.from_bytes(gz, "big"))
    with pytest.raises(SecureQRFormatError, match="0xFF"):
        parse_secure_qr(payload, today=TODAY)


def test_parse_legacy_xml_qr_and_reject_dtd() -> None:
    xml = '<PrintLetterBarcodeData uid="234567890127" name="KAVYA RAO" gender="F" yob="1994" />'
    fmt, data = parse_aadhaar_qr_payload(xml, today=TODAY)
    assert fmt == "XML_QR"
    assert data["name"] == "KAVYA RAO"
    assert data["dob"] == "1994"
    assert data["gender"] == "FEMALE"
    assert data["last4"] == "0127"

    with pytest.raises(SecureQRFormatError, match="DTD/ENTITY"):
        parse_aadhaar_qr_payload('<!DOCTYPE foo><PrintLetterBarcodeData uid="1234"/>')


def test_fuzzy_name_and_year_only_match() -> None:
    qr = {"name": "AARAV MEHTA", "dob": "14-05-1992", "gender": "MALE", "last4": "0127"}
    ocr = {
        "name": ExtractedField(value="Aarav Mehtaa", conf=0.95, bbox=(10, 20, 200, 50)),
        "dob": ExtractedField(value=None, conf=None, bbox=None),
        "year_of_birth": ExtractedField(value="1992", conf=0.94, bbox=(10, 60, 120, 85)),
        "gender": ExtractedField(value="MALE", conf=0.94, bbox=(10, 95, 110, 120)),
        "aadhaar_number": ExtractedField(value="XXXX XXXX 0127", conf=0.97, bbox=(10, 150, 240, 180)),
    }
    res = match_qr_against_ocr(qr, ocr, qr_format="SECURE_QR", today=TODAY)
    assert res.overall == "ALL_MATCH"
    assert res.signature_verified is None
    assert res.fields["name"].status == "FUZZY_MATCH"
    assert res.fields["name"].score is not None and res.fields["name"].score >= 90.0
    assert res.fields["dob"].status == "MATCH"


def test_altered_name_and_dob_reports_mismatch_with_bbox() -> None:
    qr = {"name": "AARAV MEHTA", "dob": "14-05-1992", "gender": "MALE", "last4": "0127"}
    ocr = {
        "name": ExtractedField(value="ROHAN VERMA", conf=0.95, bbox=(230, 185, 420, 212)),
        "dob": ExtractedField(value="29/11/1988", conf=0.95, bbox=(230, 235, 415, 260)),
        "gender": ExtractedField(value="MALE", conf=0.94, bbox=(230, 285, 310, 310)),
        "aadhaar_number": ExtractedField(value="2345 6789 0127", conf=0.98, bbox=(230, 420, 510, 455)),
    }
    res = match_qr_against_ocr(qr, ocr, qr_format="SECURE_QR", today=TODAY)
    assert res.overall == "MISMATCH"
    assert res.signature_verified is None
    mismatched_names = {entry.field: entry for entry in res.mismatched_fields}
    assert set(mismatched_names.keys()) == {"name", "dob"}
    assert mismatched_names["name"].bbox == (230, 185, 420, 212)
    assert mismatched_names["dob"].bbox == (230, 235, 415, 260)


def test_debug_qr_flag_prints_text_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    qr = {
        "name": "AARAV MEHTA",
        "dob": "14-05-1992",
        "gender": "MALE",
        "reference_id": "012720240101123045123",
        "last4": "0127",
    }
    ocr = {
        "name": ExtractedField(value="AARAV MEHTA", conf=0.95, bbox=(1, 2, 3, 4)),
        "dob": ExtractedField(value="14/05/1992", conf=0.95, bbox=(1, 2, 3, 4)),
        "gender": ExtractedField(value="MALE", conf=0.95, bbox=(1, 2, 3, 4)),
        "aadhaar_number": ExtractedField(value="2345 6789 0127", conf=0.95, bbox=(1, 2, 3, 4)),
    }

    monkeypatch.delenv("DEBUG_QR", raising=False)
    match_qr_against_ocr(qr, ocr, qr_format="SECURE_QR", today=TODAY)
    assert capsys.readouterr().out == ""

    monkeypatch.setenv("DEBUG_QR", "1")
    match_qr_against_ocr(qr, ocr, qr_format="SECURE_QR", today=TODAY)
    out = capsys.readouterr().out
    assert "DEBUG_QR" in out
    assert "012720240101123045123" in out
    assert "AARAV MEHTA" in out
    assert "signature" not in out.lower()


def test_qr_not_found_and_empty_fields() -> None:
    import numpy as np

    from ocr_module.qr_aadhaar import verify_aadhaar_qr

    blank = np.full((300, 500, 3), 245, dtype=np.uint8)
    missing = verify_aadhaar_qr(blank, {}, today=TODAY)
    assert missing.qr_decoded is False
    assert missing.overall == "QR_UNAVAILABLE"
    assert missing.reason == "QR_NOT_FOUND"
    assert missing.signature_verified is None

    empty_res = match_qr_against_ocr(
        {"name": None, "dob": None, "gender": None, "last4": None},
        {},
        qr_format="XML_QR",
        today=TODAY,
    )
    assert empty_res.overall == "QR_UNAVAILABLE"
    assert empty_res.reason == "QR_FIELDS_EMPTY"


def _build_secure_qr_with_jp2(
    image_bgr, *, version: str | None = None, email_mobile_status: str = "0"
) -> str:
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    rgb = image_bgr[:, :, ::-1]
    Image.fromarray(rgb).save(
        buf, format="JPEG2000", quality_mode="rates", quality_layers=[25]
    )
    jp2_bytes = buf.getvalue()

    fields: list[str] = []
    if version is not None:
        fields.append(version)
    fields.extend([
        email_mobile_status,
        "012720240101123045123",
        "AARAV MEHTA",
        "14-05-1992",
        "M",
        "S/O Guardian",
        "District",
        "Landmark",
        "12A",
        "Location",
        "560038",
        "PO",
        "Karnataka",
        "Street",
        "Subdist",
        "Bengaluru",
    ])
    if version is not None:
        fields.append("4321")

    tail = b""
    if version is None:
        if email_mobile_status == "3":
            tail = b"\x11" * 64
        elif email_mobile_status in {"1", "2"}:
            tail = b"\x11" * 32

    import sys

    raw = b"".join(f.encode("ISO-8859-1") + b"\xff" for f in fields) + jp2_bytes + tail + (b"\xaa" * 256)
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz = comp.compress(raw) + comp.flush()
    old_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(20000)
        return str(int.from_bytes(gz, "big"))
    finally:
        sys.set_int_max_str_digits(old_limit)


def test_extract_secure_qr_photo_and_compare_similarity() -> None:
    import cv2
    import numpy as np

    from ocr_module.photo_match import compare_photos
    from ocr_module.qr_aadhaar import extract_secure_qr_photo

    # Build a distinct synthetic geometric portrait (left side of card).
    portrait = np.full((180, 140, 3), (210, 220, 232), dtype=np.uint8)
    cv2.circle(portrait, (70, 62), 30, (125, 98, 82), -1)
    cv2.ellipse(portrait, (70, 175), (48, 65), 0, 180, 360, (55, 78, 128), -1)
    cv2.rectangle(portrait, (0, 0), (139, 179), (40, 50, 65), 2)

    card = np.full((620, 1000, 3), 248, dtype=np.uint8)
    card[150:330, 40:180] = portrait

    # Standard layout with both email+mobile 64-byte trailing hashes.
    payload_std = _build_secure_qr_with_jp2(portrait, version=None, email_mobile_status="3")
    decoded_std = extract_secure_qr_photo(payload_std)
    assert decoded_std is not None
    assert decoded_std.shape[:2] == portrait.shape[:2]

    # Versioned V2 layout with trailing last_4_mobile field.
    payload_v2 = _build_secure_qr_with_jp2(portrait, version="V2", email_mobile_status="0")
    decoded_v2 = extract_secure_qr_photo(payload_v2)
    assert decoded_v2 is not None
    assert decoded_v2.shape[:2] == portrait.shape[:2]

    same = compare_photos(card, decoded_v2)
    assert same["status"] == "MATCH"
    assert same["score"] is not None and same["score"] >= 80.0
    assert same["card_photo"].startswith("data:image/jpeg;base64,")
    assert same["qr_photo"].startswith("data:image/jpeg;base64,")

    # Different synthetic portrait should score lower.
    other = np.full((180, 140, 3), (40, 42, 48), dtype=np.uint8)
    cv2.rectangle(other, (20, 20), (120, 140), (235, 210, 180), -1)
    cv2.line(other, (20, 20), (120, 140), (30, 15, 10), 8)
    diff = compare_photos(card, other)
    assert diff["score"] is not None and diff["score"] < same["score"]

    # Missing QR photo (e.g., XML QR).
    no_qr = compare_photos(card, None)
    assert no_qr["status"] == "UNAVAILABLE"
    assert no_qr["reason"] == "NO_QR_PHOTO"
    assert no_qr["qr_photo"] is None
