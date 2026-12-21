"""Unit tests for Verhoeff, PAN rules, DOB parsing, masking, and name normalization."""

from __future__ import annotations

from datetime import date

import pytest

from ocr_module.aadhaar_extractor import (
    extract_aadhaar,
    verhoeff_checksum_digit,
    verhoeff_validate,
)
from ocr_module.pan_extractor import (
    ENTITY_TYPES,
    check_pan_char5_matches_surname,
    extract_pan,
    normalize_pan_candidate,
    validate_pan_number,
)
from ocr_module.schemas import (
    OCRToken,
    ReasonCode,
    fix_ocr_digits,
    mask_aadhaar,
    mask_pan,
    normalize_gender,
    normalize_name,
    parse_dob,
)

TODAY = date(2026, 6, 15)


class TestVerhoeff:
    def test_known_valid_and_invalid(self) -> None:
        # Classic Verhoeff vector: 236 is valid; single-digit error fails.
        assert verhoeff_validate("236") is True
        assert verhoeff_validate("237") is False
        assert verhoeff_validate("326") is False  # adjacent transposition

    def test_generated_12_digit_uid_passes(self) -> None:
        prefix = "49876543210"
        check = verhoeff_checksum_digit(prefix)
        uid = f"{prefix}{check}"
        assert len(uid) == 12
        assert verhoeff_validate(uid) is True
        # Flip last digit.
        wrong_last = str((int(check) + 1) % 10)
        assert verhoeff_validate(f"{prefix}{wrong_last}") is False

    def test_non_digit_rejected(self) -> None:
        assert verhoeff_validate("") is False
        assert verhoeff_validate("2345ABCD0123") is False


class TestPanRules:
    @pytest.mark.parametrize("entity_code", sorted(ENTITY_TYPES.keys()))
    def test_all_valid_entity_types(self, entity_code: str) -> None:
        pan = f"ABC{entity_code}S1234K"
        result = validate_pan_number(pan)
        assert result["pan_format_ok"] is True
        assert result["entity_type"] == entity_code
        assert result["entity_type_valid"] is True

    def test_invalid_entity_type(self) -> None:
        result = validate_pan_number("ABCZS1234K")
        assert result["pan_format_ok"] is True
        assert result["entity_type"] is None
        assert result["entity_type_valid"] is False

    def test_positional_ocr_correction(self) -> None:
        # 0->O, 1->I, 5->S in letter slots; O->0, I->1, S->5, B->8 in digit slots.
        assert normalize_pan_candidate("A8CP5 12OB F") == "ABCPS1208F"
        assert normalize_pan_candidate("0BCP1I2580") == "OBCPI1258O"

    def test_char5_surname_check_only_for_individual(self) -> None:
        assert check_pan_char5_matches_surname("ABCPS1234K", "P", "PRIYA SHARMA") is True
        assert check_pan_char5_matches_surname("ABCPV1234K", "P", "PRIYA SHARMA") is False
        # Non-individual entity types skip char-5 check.
        assert check_pan_char5_matches_surname("ABCCX1234K", "C", "ACME LTD") is None
        assert check_pan_char5_matches_surname("ABCFX1234K", "F", "BETA FIRM") is None

    def test_pan_extractor_separate_line_labels_and_lowercase_invalid(self) -> None:
        tokens = [
            OCRToken(text="INCOME TAX DEPARTMENT", conf=0.98, bbox=(20, 10, 400, 40)),
            OCRToken(text="ABCPS1234K", conf=0.96, bbox=(120, 80, 320, 115)),
            OCRToken(text="Name", conf=0.95, bbox=(120, 140, 200, 165)),
            OCRToken(text="PRIYA SHARMA", conf=0.94, bbox=(120, 170, 340, 200)),
            OCRToken(text="Father's Name", conf=0.95, bbox=(120, 220, 260, 245)),
            OCRToken(text="rajesh sharma", conf=0.93, bbox=(120, 250, 350, 280)),
            OCRToken(text="22/03/1995", conf=0.95, bbox=(20, 310, 180, 340)),
        ]
        fields, validation, warnings = extract_pan(tokens, None, today=TODAY)
        assert fields["pan_number"].value == "ABCPS1234K"
        assert fields["name"].value == "PRIYA SHARMA"
        assert fields["father_name"].value is None
        assert fields["father_name"].reason_code == ReasonCode.FORMAT_INVALID
        assert validation["pan_format_ok"] is True
        assert validation["entity_type"] == "P"
        assert validation["pan_char5_matches_name"] is True
        assert validation["name_format_ok"] is True
        assert validation["father_name_format_ok"] is False
        assert warnings == []


class TestDobAndHelpers:
    def test_parse_dob_valid_formats(self) -> None:
        dt, yr, canon, ok = parse_dob("14/05/1992", today=TODAY)
        assert (dt, yr, canon, ok) == (date(1992, 5, 14), None, "14/05/1992", True)

        dt2, _, canon2, ok2 = parse_dob("14-05-1992", today=TODAY)
        assert (dt2, canon2, ok2) == (date(1992, 5, 14), "14/05/1992", True)

    def test_parse_dob_invalid_and_future(self) -> None:
        assert parse_dob("31/02/1992", today=TODAY)[3] is False
        assert parse_dob("01/01/2030", today=TODAY)[3] is False
        assert parse_dob("15/06/1899", today=TODAY)[3] is False

    def test_parse_year_only(self) -> None:
        dt, yr, canon, ok = parse_dob("1990", allow_year_only=True, today=TODAY)
        assert (dt, yr, canon, ok) == (None, 1990, "1990", True)
        assert parse_dob("2099", allow_year_only=True, today=TODAY)[3] is False

    def test_name_and_gender_normalization(self) -> None:
        assert normalize_name("  Dr. Aarav,  Mehta! ") == "dr aarav mehta"
        assert normalize_name("AARAV   MEHTA") == "aarav mehta"
        assert normalize_gender("पुरुष / MALE") == "MALE"
        assert normalize_gender("महिला / FEMALE") == "FEMALE"
        assert normalize_gender("ट्रांसजेंडर / TRANSGENDER") == "TRANSGENDER"
        assert normalize_gender("F") == "FEMALE"

    def test_masking_and_digit_fixes(self) -> None:
        assert mask_aadhaar("2345 6789 0127") == "XXXX XXXX 0127"
        assert mask_pan("abcde1234f") == "ABCDE****F"
        assert fix_ocr_digits("OIlSB") == "01158"


class TestAadhaarEdgeCases:
    def test_masked_aadhaar_skips_first_digit_and_verhoeff(self) -> None:
        tokens = [
            OCRToken(text="Government of India", conf=0.98, bbox=(100, 10, 400, 40)),
            OCRToken(text="Shri Aarav Mehta", conf=0.95, bbox=(100, 110, 320, 140)),
            OCRToken(text="DOB: 14/05/1992", conf=0.95, bbox=(100, 160, 320, 190)),
            OCRToken(text="पुरुष / MALE", conf=0.94, bbox=(100, 210, 300, 240)),
            OCRToken(text="XXXX XXXX 0127", conf=0.97, bbox=(100, 300, 360, 340)),
            OCRToken(text="VID : 9123 4567 8901 2345", conf=0.93, bbox=(100, 350, 420, 380)),
        ]
        fields, validation, _ = extract_aadhaar(tokens, None, today=TODAY)
        assert fields["aadhaar_number"].value == "XXXX XXXX 0127"
        assert fields["aadhaar_number"].masked is True
        assert fields["vid"].value == "9123 4567 8901 2345"
        assert fields["name"].value == "Aarav Mehta"
        assert fields["gender"].value == "MALE"
        assert validation["masked"] is True
        assert validation["uid_format_ok"] is True
        assert validation["uid_first_digit_ok"] is None
        assert validation["uid_verhoeff_ok"] is None
        assert validation["last4_ok"] is True

    def test_vid_not_confused_with_uid(self) -> None:
        tokens = [
            OCRToken(text="Government of India", conf=0.98, bbox=(100, 10, 400, 40)),
            OCRToken(text="9123 4567 8901 2345", conf=0.95, bbox=(100, 350, 420, 380)),
        ]
        fields, validation, _ = extract_aadhaar(tokens, None, today=TODAY)
        assert fields["vid"].value == "9123 4567 8901 2345"
        assert fields["aadhaar_number"].value is None
        assert fields["aadhaar_number"].reason_code == ReasonCode.NOT_FOUND
        assert validation["uid_format_ok"] is False

    def test_uid_ocr_digit_fixes_and_first_digit_rule(self) -> None:
        # Prefix starting with 1 fails first-digit rule even if Verhoeff is valid.
        bad_first = f"12345678901{verhoeff_checksum_digit('12345678901')}"
        tokens = [
            OCRToken(text="Government of India", conf=0.98, bbox=(100, 10, 400, 40)),
            OCRToken(text=f"{bad_first[:4]} {bad_first[4:8]} {bad_first[8:]}", conf=0.9, bbox=(100, 300, 400, 340)),
        ]
        fields, validation, warnings = extract_aadhaar(tokens, None, today=TODAY)
        assert fields["aadhaar_number"].value is not None
        assert validation["uid_format_ok"] is True
        assert validation["uid_first_digit_ok"] is False
        assert validation["uid_verhoeff_ok"] is True
        assert "AADHAAR_FIRST_DIGIT_INVALID" in warnings
