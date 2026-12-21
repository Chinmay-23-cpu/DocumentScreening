"""Unit tests for PAN OCR rules, single-letter surnames, normalization, and pan_qr_match."""

from __future__ import annotations

from datetime import date

import pytest

from ocr_module.pan_extractor import (
    ENTITY_TYPES,
    check_pan_char5_matches_surname,
    extract_pan,
    normalize_pan_candidate,
    validate_pan_number,
)
from ocr_module.pan_qr_adapter import PanQrResult
from ocr_module.pan_qr_match import match_pan_qr
from ocr_module.schemas import ExtractedField, OCRToken, ReasonCode

TODAY = date(2026, 6, 15)


def test_pan_positional_fixes_and_entity_types() -> None:
    assert normalize_pan_candidate("A8CP5 12OB F") == "ABCPS1208F"
    assert normalize_pan_candidate("0BCP1I2580") == "OBCPI1258O"
    for code in ENTITY_TYPES:
        val = validate_pan_number(f"ABC{code}S1234K")
        assert val["pan_format_ok"] is True
        assert val["entity_type"] == code
        assert val["entity_type_valid"] is True
    bad = validate_pan_number("ABCZS1234K")
    assert bad["entity_type_valid"] is False


def test_pan_char5_single_letter_surname_and_soft_signal() -> None:
    assert check_pan_char5_matches_surname("ABCPR1234K", "P", "SURESH R") is True
    assert check_pan_char5_matches_surname("ABCPR1234K", "P", "SURESH R.") is True
    assert check_pan_char5_matches_surname("ABCPK1234K", "P", "SURESH R.") is False
    assert check_pan_char5_matches_surname("ABCCK1234K", "C", "ACME CORP") is None


def test_pan_extractor_dots_doi_and_separate_lines() -> None:
    tokens = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.99, bbox=(10, 10, 380, 35)),
        OCRToken(text="ABCPR1234K", conf=0.97, bbox=(10, 60, 220, 85)),
        OCRToken(text="Name", conf=0.95, bbox=(10, 100, 90, 120)),
        OCRToken(text="DR. SURESH R.", conf=0.96, bbox=(10, 125, 250, 150)),
        OCRToken(text="Father's Name", conf=0.95, bbox=(10, 165, 160, 185)),
        OCRToken(text="KUMAR R.", conf=0.94, bbox=(10, 190, 190, 215)),
        OCRToken(text="01/01/2025", conf=0.91, bbox=(300, 230, 440, 255)),  # unlabeled earlier/other date
        OCRToken(text="Date of Incorporation: 14/05/1992", conf=0.95, bbox=(10, 260, 360, 285)),
    ]
    fields, validation, warnings = extract_pan(tokens, None, today=TODAY)
    assert fields["pan_number"].value == "ABCPR1234K"
    assert fields["name"].value == "DR. SURESH R."
    assert fields["parent_name"].value == "KUMAR R."
    assert fields["father_name"].value == "KUMAR R."
    assert fields["dob"].value == "14/05/1992"
    assert validation["pan_char5_matches_name"] is True
    assert validation["parent_name_format_ok"] is True
    assert warnings == []


def test_pan_extractor_lowercase_rejected_and_future_dob_invalid() -> None:
    tokens = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.99, bbox=(10, 10, 380, 35)),
        OCRToken(text="Name", conf=0.95, bbox=(10, 100, 90, 120)),
        OCRToken(text="priya sharma", conf=0.96, bbox=(10, 125, 250, 150)),
        OCRToken(text="DOB: 01/01/2099", conf=0.95, bbox=(10, 260, 260, 285)),
    ]
    fields, validation, _ = extract_pan(tokens, None, today=TODAY)
    assert fields["name"].value is None
    assert fields["name"].reason_code == ReasonCode.FORMAT_INVALID
    assert fields["dob"].value is None
    assert fields["dob"].reason_code == ReasonCode.FORMAT_INVALID
    assert validation["dob_valid"] is False


def test_pan_extractor_ignores_noisy_hindi_prefix_before_label() -> None:
    """When English OCR misreads 'नाम / Name' as 'I / Name', extract the next line, not 'I'."""
    tokens = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.99, bbox=(10, 10, 380, 35)),
        OCRToken(text="ABCPA1234K", conf=0.98, bbox=(160, 70, 360, 95)),
        OCRToken(text="I / Name", conf=0.83, bbox=(20, 140, 130, 165)),
        OCRToken(text="ARJUN R", conf=0.97, bbox=(20, 170, 180, 198)),
        OCRToken(text="f / Father's Name", conf=0.81, bbox=(20, 215, 220, 240)),
        OCRToken(text="MOHAN KRISHNA", conf=0.98, bbox=(20, 245, 260, 272)),
        OCRToken(text="Date of Birth", conf=0.95, bbox=(20, 295, 160, 318)),
        OCRToken(text="05/08/1994", conf=0.99, bbox=(20, 322, 160, 348)),
    ]
    fields, validation, warnings = extract_pan(tokens, None, today=TODAY)
    assert fields["name"].value == "ARJUN R"
    assert fields["parent_name"].value == "MOHAN KRISHNA"
    assert fields["father_name"].value == "MOHAN KRISHNA"
    assert fields["dob"].value == "05/08/1994"
    # Soft signal only (surname 'R' vs 5th char 'A'): never drops extracted name.
    assert validation["pan_char5_matches_name"] is False
    assert "PAN_CHAR5_SURNAME_MISMATCH" in warnings


def test_pan_extractor_inline_value_after_bilingual_label() -> None:
    tokens = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.99, bbox=(10, 10, 380, 35)),
        OCRToken(text="ABCPP1234K", conf=0.98, bbox=(160, 70, 360, 95)),
        OCRToken(text="THH / Name: ANITA PATEL", conf=0.95, bbox=(20, 140, 340, 168)),
        OCRToken(text="Name / 1", conf=0.80, bbox=(20, 210, 120, 232)),
        OCRToken(text="SURESH PATEL", conf=0.96, bbox=(20, 240, 240, 268)),
    ]
    # Check inline extraction after last matched label.
    fields, _, _ = extract_pan(tokens[:3], None, today=TODAY)
    assert fields["name"].value == "ANITA PATEL"
    # Check single stray letter after label falls through to next line.
    tokens_fallthrough = [
        OCRToken(text="INCOME TAX DEPARTMENT", conf=0.99, bbox=(10, 10, 380, 35)),
        OCRToken(text="Name / I", conf=0.82, bbox=(20, 140, 120, 162)),
        OCRToken(text="SURESH PATEL", conf=0.96, bbox=(20, 170, 240, 198)),
    ]
    fields2, _, _ = extract_pan(tokens_fallthrough, None, today=TODAY)
    assert fields2["name"].value == "SURESH PATEL"


def _ocr_fields(
    pan: str = "ABCPS1234K",
    name: str = "PRIYA SHARMA",
    parent: str = "RAJESH SHARMA",
    dob: str = "22/03/1995",
) -> dict[str, ExtractedField]:
    return {
        "pan_number": ExtractedField(value=pan, conf=0.97, bbox=(10, 50, 200, 80)),
        "name": ExtractedField(value=name, conf=0.95, bbox=(10, 100, 220, 130)),
        "parent_name": ExtractedField(value=parent, conf=0.95, bbox=(10, 150, 240, 180)),
        "dob": ExtractedField(value=dob, conf=0.96, bbox=(10, 200, 160, 230)),
    }


def _qr_res(
    status: str = "OK",
    version: str | None = "v2",
    sig: bool | None = True,
    pan: str | None = "ABCPS1234K",
    name: str | None = "PRIYA SHARMA",
    parent: str | None = "RAJESH SHARMA",
    dob: str | None = "22/03/1995",
) -> PanQrResult:
    return PanQrResult(
        status=status,
        version=version,
        fields={"pan": pan, "name": name, "parent_name": parent, "dob_or_doi": dob},
        signature_verified=sig,
    )


def test_match_all_match_authenticated_wording() -> None:
    res = match_pan_qr(_ocr_fields(), _qr_res(sig=True), today=TODAY)
    assert res["overall"] == "ALL_MATCH"
    assert res["mismatched_fields"] == []
    assert "QR authenticated" in res["summary"]
    assert res["warnings"] == []


def test_match_fuzzy_name_and_date_format_equality() -> None:
    res = match_pan_qr(
        _ocr_fields(name="PRIYA SHARMA", parent="DR. RAJESH  SHARMA", dob="22/03/1995"),
        _qr_res(sig=True, name="PRIYA SHARMAA", parent="Dr Rajesh Sharma", dob="1995-03-22"),
        today=TODAY,
    )
    assert res["overall"] == "ALL_MATCH"
    assert res["fields"]["name"]["status"] == "FUZZY_MATCH"
    assert res["fields"]["name"]["score"] >= 90.0
    assert res["fields"]["parent_name"]["status"] == "MATCH"
    assert res["fields"]["dob_or_doi"]["status"] == "MATCH"


def test_match_mismatch_names_fields_and_bboxes() -> None:
    res = match_pan_qr(
        _ocr_fields(name="ROHAN VERMA", dob="01/01/1990"),
        _qr_res(sig=True, name="PRIYA SHARMA", dob="22/03/1995"),
        today=TODAY,
    )
    assert res["overall"] == "MISMATCH"
    bad = {e["field"]: e for e in res["mismatched_fields"]}
    assert set(bad.keys()) == {"name", "dob_or_doi"}
    assert bad["name"]["ocr_bbox"] == [10, 100, 220, 130]
    assert bad["dob_or_doi"]["ocr_bbox"] == [10, 200, 160, 230]


def test_match_wording_never_says_authenticated_unless_true() -> None:
    # False -> SIGNATURE_INVALID
    res_false = match_pan_qr(_ocr_fields(), _qr_res(sig=False), today=TODAY)
    assert "SIGNATURE_INVALID" in res_false["summary"]
    assert "SIGNATURE_INVALID" in res_false["warnings"]
    assert "authenticated" not in res_false["summary"].lower()

    # None (v2) -> QR data matched + SIGNATURE_NOT_CHECKED
    res_none = match_pan_qr(_ocr_fields(), _qr_res(sig=None, version="v2"), today=TODAY)
    assert "QR data matched" in res_none["summary"]
    assert "SIGNATURE_NOT_CHECKED" in res_none["warnings"]
    assert "authenticated" not in res_none["summary"].lower()

    # None (v1) -> also QR_V1_UNSIGNED
    res_v1 = match_pan_qr(_ocr_fields(), _qr_res(sig=None, version="v1"), today=TODAY)
    assert "QR_V1_UNSIGNED" in res_v1["warnings"]
    assert "SIGNATURE_NOT_CHECKED" in res_v1["warnings"]
    assert "authenticated" not in res_v1["summary"].lower()


def test_match_partial_unavailable_and_unsupported() -> None:
    assert match_pan_qr(_ocr_fields(), _qr_res(name=None), today=TODAY)["overall"] == "PARTIAL"
    assert match_pan_qr(_ocr_fields(), _qr_res(status="QR_NOT_PRESENT", sig=None), today=TODAY)["overall"] == "QR_UNAVAILABLE"
    assert match_pan_qr(_ocr_fields(), _qr_res(status="QR_FORMAT_UNSUPPORTED", sig=None), today=TODAY)["overall"] == "QR_FORMAT_UNSUPPORTED"
