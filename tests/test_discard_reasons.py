"""Tests for structured discard reasons, PDF Section A views, enrollment store, and 3-way portrait evidence."""

from __future__ import annotations

import cv2
import numpy as np

from screening import reference_enrollment, reference_matcher
from screening.assessment import assess
from screening.case_status import summary
from screening.discard_reasons import reason_code_for_change
from screening.reference_matcher import Match, Original, _match_perspective, thumb
from screening.region_comparison import correlate_region_evidence, field_at
from screening.report import report as render_report
from screening.tamper_detection import analyze


def _sharp(side="front"):
    return {
        "label": side,
        "is_blurry": False,
        "laplacian_var": 150.0,
        "threshold": 45.0,
        "resolution": "600 × 380",
        "message": "Clear.",
    }


def test_pan_center_band_maps_to_pan_number_fallback():
    assert field_at("pan", [200, 150, 340, 178], 600, 380, {}) == "pan"


def test_reason_code_priority_and_reference_portrait_correlation():
    assert (
        reason_code_for_change(
            action="Changed",
            repeated=True,
            qr_mismatch=True,
            face_mismatch=True,
            key="qr",
        )
        == "QR_CONTENT_MISMATCH"
    )
    assert (
        reason_code_for_change(
            action="Changed",
            repeated=True,
            qr_mismatch=False,
            face_mismatch=False,
            key="name",
        )
        == "COPY_MOVE_SUSPECTED"
    )
    res = correlate_region_evidence(
        key="portrait",
        action="Changed",
        count=5000,
        ssim_mean=0.22,
        before={"edges": 180, "stroke_px": 2.0, "noise": 3.0},
        after={"edges": 200, "stroke_px": 2.1, "noise": 3.5},
        repeated=False,
        evidence={},
        kind="pan",
        ref_portrait_match={"status": "DIFFERENT_PERSON_LIKELY", "combined": 0.12},
    )
    assert res["reason_code"] == "PORTRAIT_MISMATCH"
    assert res["portrait_conflict"] is True
    assert "enrolled original portrait" in res["explanation"]
    assert "0.120" in res["explanation"]


def test_tamper_detection_emits_pdf_section_a_views_and_otsu_metrics():
    base = np.full((320, 500, 3), 240, np.uint8)
    cv2.putText(base, "SYNTHETIC HEADER", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.putText(base, "01/01/1990", (140, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    tampered = base.copy()
    cv2.rectangle(tampered, (130, 180), (340, 222), (240, 240, 240), -1)
    cv2.putText(tampered, "09/09/1999", (140, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)

    orig = Original(base, thumb(base), 0, "k1")
    m = Match(orig, base, 0, False, 0.95)
    result, views = analyze(tampered, "aadhaar_front", m, {}, preview=True)

    assert result["status"] == "FAIL"
    assert result["changes"]
    assert result["changes"][0]["reason_code"]
    assert result["otsu_cutoff"] is not None
    assert 0.0 < result["otsu_diff_ratio"] < 1.0
    for key in ("contours", "reference_boxes", "diff_black", "threshold_otsu"):
        assert key in views
        assert views[key].size > 0


def test_qr_region_altered_distinguishes_agreeing_values():
    layout_front = {
        "mode": "local_original",
        "status": "PASS",
        "exact": True,
        "alignment_confidence": 1.0,
        "changes": [],
        "regions": [],
        "explanation": "Exact front.",
    }
    layout_back = {
        "mode": "local_original",
        "status": "FAIL",
        "exact": False,
        "width": 600,
        "height": 380,
        "alignment_confidence": 0.95,
        "changes": [
            {
                "key": "qr",
                "label": "QR code",
                "action": "Changed",
                "reason_code": "REGION_ALTERED",
                "box": [380, 100, 560, 280],
                "ssim": 0.4,
                "severity": "high",
                "methods": ["Regional SSIM"],
                "before": {"edges": 300, "stroke_px": 2.0, "noise": 4.0},
                "after": {"edges": 290, "stroke_px": 2.0, "noise": 4.1},
                "explanation": "QR region altered.",
            }
        ],
        "regions": [[380, 100, 560, 280]],
        "explanation": "1 edit.",
    }
    ev = {
        "sides": {"front": "FRONT", "back": "BACK"},
        "fields": {
            "name": {"confidence": 0.99, "side": "front"},
            "dob": {"confidence": 0.99, "side": "front"},
            "gender": {"confidence": 0.99, "side": "front"},
            "last4": {"confidence": 0.99, "side": "front"},
        },
        "qr": {
            "decoded": True,
            "format": "SECURE_QR",
            "comparisons": {
                "name": "MATCH",
                "dob": "MATCH",
                "gender": "MATCH",
                "last4": "MATCH",
            },
        },
        "face": {
            "status": "DIFFERENT_PERSON_LIKELY",
            "combined": 0.14,
            "qr_original_face_match": {
                "status": "DIFFERENT_PERSON_LIKELY",
                "combined": 0.11,
                "exact": False,
            },
        },
    }
    a = assess("aadhaar", [_sharp("front"), _sharp("back")], ev, [layout_front, layout_back], paired=True)
    name_row = next(r for r in a.comparison if r.key == "name")
    assert name_row.note == "QR region altered (value agrees)"
    codes = {r.code for r in a.discard_reasons}
    assert "REGION_ALTERED" in codes
    assert "PORTRAIT_MISMATCH" in codes
    assert "QR_ORIGINAL_PORTRAIT_MISMATCH" in codes

    face_check = next(c for c in a.checks if c.id == "face")
    assert face_check.measurement["original_face_match"]["exact"] is True

    # Redaction check on summary & report.
    case = {
        "id": "C-DISC",
        "version": 2,
        "created_at": "2026-12-22T00:00:00+00:00",
        "status": "Rejected",
        "documents": [],
        "decisions": [],
        "screenings": [
            {
                "id": "s1",
                "kind": "aadhaar",
                "at": "2026-12-22T00:00:00+00:00",
                "actor": "reviewer",
                "version": 2,
                "assessment": a.model_dump(),
            }
        ],
    }
    row = summary(case)
    assert row["primary_discard_reason"]
    html = render_report(case, [])
    assert "Earlier visual warnings were excluded" in html
    assert "Why this document was discarded / flagged" not in html
    assert "Pixel-identical to enrolled original" not in html
    assert "0.1100 cosine" not in html


def test_reference_enrollment_store_lifecycle_and_matcher_integration(tmp_path, monkeypatch):
    store = tmp_path / "refs"
    monkeypatch.setenv("SCREENING_REFERENCE_DIR", str(store))
    reference_matcher.library.cache_clear()

    img = np.full((320, 520, 3), 240, np.uint8)
    for y in range(40, 290, 40):
        cv2.putText(img, f"LINE {y} REF DOC 1234", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)
    cv2.rectangle(img, (350, 60), (480, 190), (40, 40, 40), 3)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    rec = reference_enrollment.enroll_image("pan", buf.tobytes(), label="synthetic-pan", root=store)
    assert len(reference_enrollment.list_entries("pan", root=store)) == 1
    assert reference_enrollment.verify_store(root=store)["verified"] == 1

    # Verify reference_matcher loads from SCREENING_REFERENCE_DIR.
    loaded = reference_matcher.library("pan")
    assert len(loaded) == 1
    assert loaded[0].key == rec["pixel_digest"]

    # Perspective-warped query should still match via _match_perspective.
    src = np.float32([[0, 0], [519, 0], [519, 319], [0, 319]])
    dst = np.float32([[28, 18], [496, 8], [508, 302], [14, 310]])
    mat = cv2.getPerspectiveTransform(src, dst)
    skewed = cv2.warpPerspective(img, mat, (520, 320), borderValue=(180, 180, 180))
    found = _match_perspective(skewed, loaded)
    assert found is not None
    assert found.mode == "aligned_resized"
    assert _match_perspective(np.full((320, 520, 3), 240, np.uint8), loaded) is None

    assert reference_enrollment.remove_entry(rec["id"], root=store) is True
    assert reference_enrollment.list_entries("pan", root=store) == []
    reference_matcher.library.cache_clear()


def test_auto_decision_valid_tampered_and_unsigned():
    from screening.case_status import status_for

    q = [_sharp("front")]
    layout = [{"status": "UNCERTAIN", "explanation": "No enrolled original.", "masked": None}]
    fields = {"name": {}, "pan_number": {}, "dob": {}}
    val = {
        "pan_format_ok": True,
        "entity_type": "P",
        "entity_type_valid": True,
        "dob_valid": True,
        "name_format_ok": True,
        "pan_char5_matches_name": True,
    }
    ev_signed = {
        "sides": {"front": "PAN"},
        "fields": fields,
        "validation": val,
        "qr": {
            "decoded": True,
            "format": "v2",
            "verified": True,
            "comparisons": {"pan": "MATCH", "name": "MATCH", "dob_or_doi": "MATCH"},
        },
        "face": {"combined": 0.78, "calibrated": False, "status": "SAME_PERSON_LIKELY"},
    }
    res_valid = assess("pan", q, ev_signed, layout)
    assert res_valid.auto_decision == "VALID"
    case_valid = {
        "id": "C-AUTO-V",
        "version": 2,
        "status": "Open",
        "documents": [],
        "decisions": [],
        "screenings": [{"id": "s1", "kind": "pan", "assessment": res_valid.model_dump()}],
    }
    assert status_for(case_valid) == "Completed"

    ev_swapped = {**ev_signed, "face": {"combined": 0.12, "calibrated": False, "status": "DIFFERENT_PERSON_LIKELY"}}
    res_swapped = assess("pan", q, ev_swapped, layout)
    assert res_swapped.auto_decision == "TAMPERED"
    case_swapped = {
        **case_valid,
        "screenings": [{"id": "s2", "kind": "pan", "assessment": res_swapped.model_dump()}],
    }
    assert status_for(case_swapped) == "Flagged"

    ev_bad_sig = {**ev_signed, "qr": {**ev_signed["qr"], "verified": False}}
    assert assess("pan", q, ev_bad_sig, layout).auto_decision == "TAMPERED"

    ev_unsigned = {**ev_signed, "qr": {**ev_signed["qr"], "verified": None}}
    assert assess("pan", q, ev_unsigned, layout).auto_decision == "INCONCLUSIVE"
