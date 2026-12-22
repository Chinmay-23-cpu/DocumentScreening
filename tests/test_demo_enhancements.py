"""Tests for region comparison, displacement pairing, report output, case status, and QR/three-way notes."""

import numpy as np
import cv2

from screening.assessment import assess
from screening.case_status import summary
from screening.reference_matcher import Original
from screening.reference_matcher import Match
from screening.report import report as render_report
from screening.tamper_detection import analyze


def _sharp_quality(side="front"):
    return {
        "label": side,
        "is_blurry": False,
        "laplacian_var": 120.0,
        "threshold": 45.0,
        "resolution": "600 × 380",
        "message": "Clear.",
    }


def test_pan_emblem_zone_and_displaced_pair_detection():
    w, h = 600, 380
    base = np.full((h, w, 3), 240, dtype=np.uint8)
    # Draw a textured emblem at top-center (x=0.50, y=0.20).
    emblem = np.full((56, 56, 3), 240, dtype=np.uint8)
    cv2.circle(emblem, (28, 28), 22, (35, 35, 35), 3)
    cv2.rectangle(emblem, (18, 18), (38, 38), (90, 60, 40), -1)
    cv2.line(emblem, (8, 28), (48, 28), (220, 220, 220), 2)
    base[48:104, 272:328] = emblem

    tampered = base.copy()
    tampered[48:104, 272:328] = 240
    tampered[268:324, 300:356] = emblem

    orig = Original(base, cv2.resize(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), (320, 200)), 0, "k")
    m = Match(orig, base, 0, False, 0.9)
    res, views = analyze(tampered, "pan", m, {}, preview=True)

    assert res["status"] == "FAIL"
    assert len(res["changes"]) == 2
    keys = {c["key"] for c in res["changes"]}
    assert keys == {"emblem"}
    actions = {c["action"] for c in res["changes"]}
    assert "Moved" in actions and "Relocated element" in actions
    assert "diff_mask" in views and "boxes" in views


def test_qr_status_explanations_and_three_way_notes():
    q = [_sharp_quality()]
    for code, expected in [
        ("QR_NOT_PRESENT", "No QR code detected"),
        ("QR_DECODE_FAILED", "decoding failed"),
        ("QR_FORMAT_UNSUPPORTED", "invalid or unsupported"),
    ]:
        layout = [
            {
                "mode": "local_original",
                "status": "PASS",
                "exact": True,
                "alignment_confidence": 1.0,
                "changes": [],
                "regions": [],
                "explanation": "Exact match.",
            }
        ]
        ev = {
            "sides": {"front": "PAN"},
            "fields": {"name": {"confidence": 0.95, "side": "front"}},
            "qr": {"decoded": False, "result": code},
        }
        a = assess("pan", q, ev, layout)
        qr_check = next(c for c in a.checks if c.id == "qr")
        assert expected in qr_check.explanation
        assert a.verdict == "REFERENCE_MATCH"
        assert a.evidence_strength == "Moderate"
        name_row = next(r for r in a.comparison if r.key == "name")
        assert name_row.note == "Reference match · QR unavailable"


def test_summary_counts_qr_mismatches_and_rescan_resolution():
    base_reading = {
        "id": "r1",
        "kind": "aadhaar",
        "at": "2026-12-22T00:00:00+00:00",
        "actor": "reviewer",
        "version": 2,
        "assessment": {
            "verdict": "DISCREPANCY_DETECTED",
            "rejected": True,
            "local_reference": False,
            "explanation": "DOB mismatch.",
            "coverage": "10 of 13",
            "masked_reference": "•••• 1234",
            "comparison": [
                {
                    "key": "dob",
                    "label": "Date of birth",
                    "outcome": "MISMATCH",
                    "printed": True,
                    "decoded": True,
                    "basis": "Full date",
                }
            ],
            "checks": [
                {
                    "id": "printed",
                    "stage": 10,
                    "status": "FAIL",
                    "required": True,
                    "source": "Printed and QR fields",
                    "measurement": {"dob": "MISMATCH"},
                    "explanation": "Mismatch",
                    "action": "Retry",
                }
            ],
            "stages": [],
        },
    }
    case = {
        "id": "C-TEST",
        "version": 2,
        "created_at": "2026-12-22T00:00:00+00:00",
        "status": "Open",
        "screenings": [base_reading],
        "documents": [],
        "decisions": [],
    }
    row = summary(case)
    assert row["findings_count"] == 1
    assert row["basis"] == "External check"
    assert not row["rescan_resolved"]

    resolved_reading = {
        "id": "r2",
        "retry": "r1",
        "kind": "aadhaar",
        "at": "2026-12-22T00:01:00+00:00",
        "actor": "reviewer",
        "version": 3,
        "assessment": {
            "verdict": "REFERENCE_MATCH",
            "rejected": False,
            "local_reference": True,
            "explanation": "Matched.",
            "coverage": "2 of 2",
            "masked_reference": "•••• 1234",
            "comparison": [
                {
                    "key": "dob",
                    "label": "Date of birth",
                    "outcome": "MATCH",
                    "printed": True,
                    "decoded": True,
                    "basis": "Full date",
                }
            ],
            "checks": [
                {
                    "id": "printed",
                    "stage": 10,
                    "status": "PASS",
                    "required": True,
                    "source": "Printed and QR fields",
                    "measurement": {"dob": "MATCH"},
                    "explanation": "Matched",
                    "action": "None",
                }
            ],
            "stages": [],
        },
    }
    case2 = dict(case, version=3, screenings=[base_reading, resolved_reading])
    row2 = summary(case2)
    assert row2["status"] == "Completed"
    assert row2["rescan_resolved"] is True
    assert row2["attempts"] == 2


def test_report_includes_metrics_portrait_and_finding_cards():
    case = {
        "id": "C-RPT",
        "version": 2,
        "created_at": "2026-12-22T00:00:00+00:00",
        "status": "Rejected",
        "documents": [],
        "decisions": [],
        "screenings": [
            {
                "id": "j1",
                "kind": "aadhaar",
                "at": "2026-12-22T00:00:00+00:00",
                "actor": "reviewer",
                "version": 2,
                "assessment": {
                    "verdict": "TAMPERED",
                    "rejected": True,
                    "local_reference": True,
                    "evidence_strength": "Strong",
                    "duration_ms": 1450,
                    "explanation": "Changes detected.",
                    "coverage": "2 of 2 sides",
                    "masked_reference": "•••• 9999",
                    "comparison": [
                        {
                            "key": "dob",
                            "label": "Date of birth",
                            "outcome": "MISMATCH",
                            "printed": True,
                            "decoded": True,
                            "basis": "Full date",
                            "side": "front",
                            "confidence": 0.96,
                            "reference": "Changed",
                            "note": "Printed field altered",
                        }
                    ],
                    "checks": [
                        {
                            "id": "structure",
                            "stage": 12,
                            "side": "front",
                            "status": "FAIL",
                            "required": True,
                            "source": "Enrolled original",
                            "expected": None,
                            "confidence": None,
                            "explanation": "1 edit",
                            "measurement": {
                                "width": 600,
                                "height": 380,
                                "changes": [
                                    {
                                        "label": "Date of birth",
                                        "action": "Changed",
                                        "box": [180, 140, 320, 170],
                                        "ssim": 0.31,
                                        "severity": "high",
                                        "methods": ["Regional SSIM", "OCR & QR consistency"],
                                        "before": {"edges": 120, "stroke_px": 2.1, "noise": 4.2},
                                        "after": {"edges": 135, "stroke_px": 2.6, "noise": 6.8},
                                        "explanation": "Printed DOB differs from QR and original.",
                                    }
                                ],
                            },
                        },
                        {
                            "id": "face",
                            "stage": 11,
                            "side": "front",
                            "status": "PASS",
                            "required": False,
                            "source": "Card and QR portraits",
                            "expected": None,
                            "confidence": None,
                            "explanation": "Matched.",
                            "measurement": {
                                "combined": 0.8533,
                                "status": "SAME_PERSON_LIKELY",
                                "qr_size": [60, 60],
                                "aligned_size": 112,
                                "quality": {"card": {"face_px": 55}, "qr": {"face_px": 49}},
                                "quality_flags": [],
                            },
                        },
                    ],
                },
            }
        ],
    }
    html = render_report(case, [])
    assert "Portrait verification" in html
    assert "60 × 60 px" in html
    assert "112 × 112 px" in html
    assert "0.8533" in html
    assert "Earlier visual warnings were excluded" in html
    assert "Printed and QR values disagree for Date of birth." in html
    assert "Printed field altered" not in html


def test_enrolled_aadhaar_pairs_use_identity_independent_of_profile_order(monkeypatch):
    from screening import reference_enrollment, reference_matcher

    frame = np.zeros((60, 96, 3), dtype=np.uint8)
    enrolled = {
        "aadhaar_front": [(frame, "A", "front-A"), (frame, "B", "front-B")],
        "aadhaar_back": [(frame, "B", "back-B"), (frame, "A", "back-A")],
    }
    monkeypatch.setattr(reference_enrollment, "load_enrolled_images", enrolled.get)
    reference_matcher.library.cache_clear()
    try:
        front, _ = reference_matcher.library("aadhaar_front")
        mixed, matching = reference_matcher.library("aadhaar_back")
        assert front.group == matching.group
        assert front.group != mixed.group
    finally:
        reference_matcher.library.cache_clear()


def test_exact_match_cannot_replace_processing_failure():
    assessment = assess(
        "pan",
        [_sharp_quality()],
        {"worker_issue": "The OCR worker exceeded its processing time limit."},
        [{
            "mode": "local_original",
            "status": "PASS",
            "exact": True,
            "changes": [],
            "explanation": "Every decoded pixel matches the enrolled original.",
        }],
        failed=True,
    )
    assert assessment.verdict == "PROCESSING_FAILED"
    assert assessment.auto_decision == "INCONCLUSIVE"
    assert "processing time limit" in assessment.explanation
    assert "pixel for pixel" in assessment.explanation
    assert assessment.stages[-1].status == "FAIL"


def test_precheck_provides_browser_texture_for_ppm():
    from screening.pipeline_bridge import run_precheck

    frame = np.random.default_rng(7).integers(0, 256, (400, 640, 3), dtype=np.uint8)
    encoded, ppm = cv2.imencode(".ppm", frame)
    assert encoded
    result = run_precheck(ppm.tobytes(), "card.ppm")
    view = result["checks"][0]["view"]
    assert (view["width"], view["height"]) == (640, 400)
    assert view["src"].startswith("data:image/jpeg;base64,")


def test_ocr_qr_verdict_does_not_use_dataset_structure_or_pairing():
    quality = [_sharp_quality(), _sharp_quality("back")]
    layout = {"mode": "local_original", "status": "FAIL", "exact": False,
              "changes": [{"key": "dob"}], "explanation": "Judge visual difference."}
    result = assess("aadhaar", quality, {}, [layout, layout],
                    paired=False, reference_review_only=True)
    assert result.verdict == "VERIFICATION_UNAVAILABLE"
    assert not result.rejected
    assert next(c for c in result.checks if c.id == "reference_pair").status == "FAIL"
    assert not any(c.required for c in result.checks if c.stage in (3, 12))
    assert not any(reason.category in {"pairing", "local_tampering"} for reason in result.discard_reasons)


def test_widespread_judge_residuals_do_not_name_altered_fields():
    ref = np.full((240, 360, 3), 115, dtype=np.uint8)
    upload = ref.copy()
    upload[:120, :180] = 220
    upload[120:, 180:] = 20
    original = Original(ref, ref, ("dataset", "test"), "digest")
    match = Match(original, ref, 0, False, 0.7)
    result, _ = analyze(upload, "aadhaar_front", match, {}, preview=False, advisory=True)
    assert result["widespread_differences"]
    assert result["changes"] == []
    assert result["status"] == "UNCERTAIN"


def test_low_portrait_score_is_not_a_discard_reason():
    evidence = {"face": {"status": "DIFFERENT_PERSON_LIKELY", "combined": 0.151,
                        "calibrated": True, "quality_flags": ["LOW_QR_QUALITY"]}}
    result = assess("pan", [_sharp_quality()], evidence, [], reference_review_only=True)
    assert not result.rejected
    assert result.auto_decision != "TAMPERED"
    assert not any(reason.category == "portrait" for reason in result.discard_reasons)


def test_judge_does_not_guess_reference_for_unlinked_image(tmp_path, monkeypatch):
    import csv

    from screening import reference_matcher

    profile = "pan"
    folder = tmp_path / profile
    (folder / "reference").mkdir(parents=True)
    original = np.full((90, 150, 3), 220, dtype=np.uint8)
    cv2.rectangle(original, (20, 15), (128, 73), (10, 10, 10), 2)
    linked = original.copy()
    linked[32:40, 52:64] = 25
    unknown = original.copy()
    unknown[42:50, 52:64] = 25
    cv2.imwrite(str(folder / "reference" / "original.png"), original)
    linked_path = folder / "linked.png"
    cv2.imwrite(str(linked_path), linked)
    with (tmp_path / "manifest.csv").open("w", newline="") as f:
        row = {
            "document": profile, "filename_person": "fixture", "reference_person": "fixture",
            "image_path": "pan/linked.png", "reference_path": "pan/reference/original.png",
            "reference_rotation_degrees": 0,
        }
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    monkeypatch.setattr(reference_matcher, "ROOT", tmp_path)
    reference_matcher.library.cache_clear()
    reference_matcher._dataset_links.cache_clear()
    try:
        assert reference_matcher.match_judge_image(linked, linked_path.read_bytes(), profile)
        assert reference_matcher.match_judge_image(unknown, cv2.imencode(".png", unknown)[1].tobytes(), profile) is None
    finally:
        reference_matcher.library.cache_clear()
        reference_matcher._dataset_links.cache_clear()


def _pan_validation_evidence(*, char5_ok: bool = True, **overrides):
    validation = {
        "pan_format_ok": True,
        "entity_type": "P",
        "entity_type_valid": True,
        "pan_char5_matches_name": char5_ok,
        "dob_valid": True,
        "name_format_ok": True,
        "parent_name_format_ok": True,
        "father_name_format_ok": True,
    }
    validation.update(overrides)
    return {
        "sides": {"front": "PAN"},
        "fields": {
            "name": {"confidence": 0.99, "side": "front"},
            "dob": {"confidence": 0.99, "side": "front"},
            "pan_number": {"confidence": 0.99, "side": "front"},
            "parent_name": {"confidence": 0.99, "side": "front"},
        },
        "validation": validation,
        "qr": {"decoded": False, "result": "QR_DECODE_FAILED", "comparisons": {}},
    }


def test_pan_char5_mismatch_alone_is_not_a_false_flag():
    evidence = _pan_validation_evidence(char5_ok=False)
    result = assess("pan", [_sharp_quality()], evidence, [], reference_review_only=True)
    standards = next(c for c in result.checks if c.id == "standards")
    assert standards.status == "PASS"
    assert standards.required is True
    assert standards.measurement["pan_char5_matches_name"] is False
    assert "soft signal only" in standards.explanation.lower()
    assert result.verdict == "MANUAL_REVIEW"
    assert result.rejected is False
    assert result.auto_decision != "TAMPERED"
    assert not any(r.code == "STANDARDS_INVALID" for r in result.discard_reasons)

    # With matching QR, a soft char5 mismatch still passes overall (matches genuine PP3R.jpg).
    matched_ev = {
        **evidence,
        "qr": {
            "decoded": True,
            "format": "v2",
            "verified": True,
            "comparisons": {"pan": "MATCH", "name": "MATCH", "parent_name": "MATCH", "dob_or_doi": "MATCH"},
        },
    }
    matched_res = assess("pan", [_sharp_quality()], matched_ev, [], reference_review_only=True)
    assert matched_res.verdict == "CHECKS_PASSED"
    assert matched_res.auto_decision == "VALID"
    assert matched_res.rejected is False


def test_failed_pan_validity_criteria_flagged_as_tampered():
    from screening.case_status import status_for
    from screening.report import report as render_report

    evidence = _pan_validation_evidence(char5_ok=False, pan_format_ok=False)
    for review_only in (True, False):
        layouts = [] if review_only else [{"status": "UNCERTAIN", "explanation": "No enrolled original."}]
        result = assess("pan", [_sharp_quality()], evidence, layouts, reference_review_only=review_only)
        standards = next(c for c in result.checks if c.id == "standards")
        assert result.verdict == "TAMPERED"
        assert result.rejected is True
        assert result.auto_decision == "TAMPERED"
        assert "pixel tampering" not in (result.auto_decision_reason or "").lower()
        assert standards.status == "FAIL"
        assert standards.required is True
        assert "tampered" in standards.explanation.lower()
        assert "tampered" in standards.action.lower()
        assert "tampered" in result.explanation.lower()
        assert any(
            r.code == "STANDARDS_INVALID"
            and r.category == "standards"
            and r.severity == "high"
            and "tampered" in r.message.lower()
            for r in result.discard_reasons
        )

        case = {
            "id": "C-PAN-TAMPER",
            "version": 2,
            "created_at": "2026-12-22T00:00:00+00:00",
            "status": "Open",
            "documents": [],
            "decisions": [],
            "screenings": [
                {
                    "id": "s1",
                    "kind": "pan",
                    "at": "2026-12-22T00:00:00+00:00",
                    "actor": "reviewer",
                    "version": 2,
                    "assessment": result.model_dump(),
                }
            ],
        }
        assert status_for(case) == "Flagged"
        html = render_report(case, [])
        assert "Tampered document" in html
        assert "STANDARDS INVALID" in html


def test_failed_aadhaar_validity_and_local_reference_keep_tampered():
    aadhaar_ev = {
        "sides": {"front": "FRONT", "back": "BACK"},
        "fields": {
            "name": {"confidence": 0.99, "side": "front"},
            "dob": {"confidence": 0.99, "side": "front"},
            "gender": {"confidence": 0.99, "side": "front"},
            "last4": {"confidence": 0.99, "side": "front"},
        },
        "validation": {
            "masked": False,
            "uid_format_ok": True,
            "gender_valid": True,
            "dob_valid": True,
            "uid_verhoeff_ok": False,
            "uid_first_digit_ok": True,
        },
        "qr": {"decoded": False, "result": "QR_DECODE_FAILED", "comparisons": {}},
    }
    aadhaar_result = assess("aadhaar", [_sharp_quality(), _sharp_quality("back")], aadhaar_ev, [], reference_review_only=True)
    assert aadhaar_result.verdict == "TAMPERED"
    assert aadhaar_result.rejected is True
    assert aadhaar_result.auto_decision == "TAMPERED"
    assert next(c for c in aadhaar_result.checks if c.id == "standards").required is True

    exact_layout = [{
        "mode": "local_original",
        "status": "PASS",
        "exact": True,
        "changes": [],
        "explanation": "Every decoded pixel matches the enrolled original.",
    }]
    pan_local = assess("pan", [_sharp_quality()], _pan_validation_evidence(entity_type_valid=False), exact_layout)
    assert pan_local.verdict == "TAMPERED"
    assert pan_local.rejected is True
    assert pan_local.auto_decision == "TAMPERED"
    assert next(c for c in pan_local.checks if c.id == "standards").required is True


def test_legacy_standards_snapshots_clear_soft_char5_and_flag_real_failures():
    from screening.assessment import assessment_for_review

    soft_legacy = assess("pan", [_sharp_quality()], _pan_validation_evidence(char5_ok=False), [], reference_review_only=True).model_dump()
    soft_legacy["verdict"] = "TAMPERED"
    soft_legacy["rejected"] = True
    soft_legacy["auto_decision"] = "TAMPERED"
    for check in soft_legacy["checks"]:
        if check["id"] == "standards":
            check["status"] = "FAIL"
            check["required"] = False
            check["explanation"] = "Failed format rules include PAN fifth letter and surname initial. These rules check document format."
            check["action"] = "Inspect the original and confirm manually."

    cleared = assessment_for_review(soft_legacy)
    soft_std = next(c for c in cleared["checks"] if c["id"] == "standards")
    assert cleared["verdict"] == "MANUAL_REVIEW"
    assert cleared["rejected"] is False
    assert cleared["auto_decision"] != "TAMPERED"
    assert soft_std["status"] == "PASS"
    assert soft_std["required"] is True
    assert "soft signal only" in soft_std["explanation"].lower()
    assert not any(r["code"] == "STANDARDS_INVALID" for r in cleared["discard_reasons"])

    hard_legacy = assess("pan", [_sharp_quality()], _pan_validation_evidence(dob_valid=False), [], reference_review_only=True).model_dump()
    hard_legacy["verdict"] = "MANUAL_REVIEW"
    hard_legacy["rejected"] = False
    hard_legacy["auto_decision"] = "INCONCLUSIVE"
    hard_legacy["discard_reasons"] = []
    for check in hard_legacy["checks"]:
        if check["id"] == "standards":
            check["required"] = False
            check["explanation"] = "Failed format rules include birth or incorporation date. These rules check document format."
            check["action"] = "Inspect the original and confirm manually."

    projected = assessment_for_review(hard_legacy)
    hard_std = next(c for c in projected["checks"] if c["id"] == "standards")
    assert projected["verdict"] == "TAMPERED"
    assert projected["rejected"] is True
    assert projected["auto_decision"] == "TAMPERED"
    assert hard_std["required"] is True
    assert "tampered" in hard_std["explanation"].lower()
    assert "tampered" in hard_std["action"].lower()
    assert any(r["code"] == "STANDARDS_INVALID" and "tampered" in r["message"].lower() for r in projected["discard_reasons"])


def test_portrait_mismatch_flags_matching_ocr_qr_as_tampered():
    from screening.assessment import assessment_for_review
    from screening.case_status import status_for, summary
    from screening.report import report as render_report

    base_ev = {
        **_pan_validation_evidence(),
        "qr": {
            "decoded": True,
            "format": "v2",
            "verified": True,
            "comparisons": {
                "pan": "MATCH",
                "name": "MATCH",
                "parent_name": "MATCH",
                "dob_or_doi": "MATCH",
            },
        },
        "face": {
            "calibrated": False,
            "combined": 0.1061,
            "status": "DIFFERENT_PERSON_LIKELY",
            "quality_flags": ["ADAFACE_UNAVAILABLE"],
            "qr_size": [96, 120],
            "aligned_size": 112,
        },
    }
    res = assess("pan", [_sharp_quality()], base_ev, [], reference_review_only=True)
    face = next(c for c in res.checks if c.id == "face")
    assert res.verdict == "TAMPERED"
    assert res.rejected is True
    assert res.auto_decision == "TAMPERED"
    assert face.status == "FAIL"
    assert face.required is True
    assert res.stages[10].status == "FAIL"
    assert res.stages[12].status == "FAIL"
    assert any(r.code == "PORTRAIT_MISMATCH" and r.category == "portrait" for r in res.discard_reasons)

    case = {
        "id": "C-FACE-SWAP",
        "version": 2,
        "created_at": "2026-12-22T00:00:00+00:00",
        "status": "Open",
        "documents": [],
        "decisions": [],
        "screenings": [
            {
                "id": "s1",
                "kind": "pan",
                "at": "2026-12-22T00:00:00+00:00",
                "actor": "reviewer",
                "version": 2,
                "assessment": res.model_dump(),
            }
        ],
    }
    assert status_for(case) == "Flagged"
    assert summary(case)["findings_count"] == 1
    html = render_report(case, [])
    assert "Tampered document" in html
    assert "PORTRAIT MISMATCH" in html
    assert "DIFFERENT PERSON LIKELY" in html

    # Uncalibrated matching portraits must report PASS with clear provisional wording
    # and not regress to MANUAL_REVIEW in reference_review_only mode.
    same_ev = {
        **base_ev,
        "face": {
            "calibrated": False,
            "combined": 0.8005,
            "status": "SAME_PERSON_LIKELY",
            "quality_flags": ["ADAFACE_UNAVAILABLE"],
            "thresholds_used": {"T_high": 0.45, "T_low": 0.25},
        },
    }
    same_res = assess("pan", [_sharp_quality()], same_ev, [], reference_review_only=True)
    same_face = next(c for c in same_res.checks if c.id == "face")
    assert same_res.verdict == "CHECKS_PASSED"
    assert same_res.rejected is False
    assert same_face.status == "PASS"
    assert same_res.stages[10].status == "PASS"
    assert "Card and QR portraits match (cosine 0.800 >= threshold 0.45; provisional uncalibrated threshold)." in same_face.explanation
    assert "inconclusive" not in same_face.explanation.lower()
    assert "supporting evidence" not in same_face.explanation.lower()

    same_case = {
        **case,
        "id": "C-FACE-MATCH",
        "screenings": [{**case["screenings"][0], "assessment": same_res.model_dump()}],
    }
    same_html = render_report(same_case, [])
    assert "Provisional · threshold met (uncalibrated)" in same_html

    # Previously saved UNCERTAIN snapshot for an uncalibrated match is upgraded on review.
    legacy_match = same_res.model_dump()
    for c in legacy_match["checks"]:
        if c["id"] == "face":
            c["status"] = "UNCERTAIN"
            c["explanation"] = "Face similarity is supporting evidence. Compare the portraits visually if the result is inconclusive."
    projected_match = assessment_for_review(legacy_match)
    proj_match_face = next(c for c in projected_match["checks"] if c["id"] == "face")
    assert proj_match_face["status"] == "PASS"
    assert projected_match["stages"][10]["status"] == "PASS"
    assert "Card and QR portraits match" in proj_match_face["explanation"]

    # Borderline and quality-limited scores explain the specific reason instead of generic copy.
    borderline_res = assess(
        "pan",
        [_sharp_quality()],
        {
            **base_ev,
            "face": {
                "calibrated": False,
                "combined": 0.36,
                "status": "UNCERTAIN",
                "quality_flags": [],
                "thresholds_used": {"T_high": 0.45, "T_low": 0.25},
            },
        },
        [],
        reference_review_only=True,
    )
    borderline_face = next(c for c in borderline_res.checks if c.id == "face")
    assert borderline_face.status == "UNCERTAIN"
    assert "borderline (cosine 0.360; thresholds 0.25–0.45)" in borderline_face.explanation

    limited_res = assess(
        "pan",
        [_sharp_quality()],
        {
            **base_ev,
            "face": {
                "calibrated": False,
                "combined": 0.72,
                "status": "SAME_PERSON_LIKELY",
                "quality_flags": ["LOW_QR_QUALITY"],
            },
        },
        [],
        reference_review_only=True,
    )
    limited_face = next(c for c in limited_res.checks if c.id == "face")
    assert limited_face.status == "UNCERTAIN"
    assert "low qr quality" in limited_face.explanation.lower()

    # Previously saved CHECKS_PASSED snapshot with DIFFERENT_PERSON_LIKELY is upgraded on review.
    legacy = same_res.model_dump()
    legacy["discard_reasons"] = []
    for c in legacy["checks"]:
        if c["id"] == "face":
            c["status"] = "UNCERTAIN"
            c["required"] = False
            c["explanation"] = "Face similarity is supporting evidence. Compare the portraits visually if the result is inconclusive."
            c["measurement"] = {
                "calibrated": False,
                "combined": 0.1061,
                "status": "DIFFERENT_PERSON_LIKELY",
                "quality_flags": [],
            }
    projected = assessment_for_review(legacy)
    assert projected["verdict"] == "TAMPERED"
    assert projected["rejected"] is True
    assert projected["auto_decision"] == "TAMPERED"
    assert any(r["code"] == "PORTRAIT_MISMATCH" for r in projected["discard_reasons"])
    proj_face = next(c for c in projected["checks"] if c["id"] == "face")
    assert proj_face["status"] == "FAIL"
    assert proj_face["required"] is True
