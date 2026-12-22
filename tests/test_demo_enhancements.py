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
    assert "Printed field altered" in html
    assert "OCR &amp; QR consistency" in html
    assert "stroke-dasharray" in html
    assert "#1" in html
