"""Regression tests for reason attribution, shift detection, resize alignment, and dataset integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from screening.assessment import assess
from screening.pipeline_bridge import assess_image_clarity
from screening.reference_matcher import ROOT, Match, Original, _match_resized, match, thumb
from screening.region_comparison import (
    correlate_region_evidence,
    detect_in_place_shift,
    field_at,
    repeated_patch,
)
from screening.tamper_detection import analyze
from screening.transport import validate


def test_aadhaar_front_top_right_is_header_not_logo() -> None:
    assert field_at("aadhaar_front", [420, 10, 560, 50], 590, 375, {}) == "header"
    assert field_at("aadhaar_back", [500, 10, 580, 55], 590, 375, {}) == "logo"


def test_qr_region_correlates_ocr_and_portrait_conflicts() -> None:
    evidence = {
        "qr": {
            "decoded": True,
            "comparisons": {
                "name": "MISMATCH",
                "dob": "MISMATCH",
                "gender": "MATCH",
                "last4": "MISMATCH",
                "pincode": "MISMATCH",
            },
        },
        "face": {"status": "DIFFERENT_PERSON_LIKELY", "combined": 0.171},
    }
    res = correlate_region_evidence(
        key="qr",
        action="Changed",
        count=30000,
        ssim_mean=0.03,
        before={"edges": 500, "stroke_px": 2.5, "noise": 10.0},
        after={"edges": 480, "stroke_px": 2.4, "noise": 12.0},
        repeated=False,
        evidence=evidence,
        kind="aadhaar_back",
    )
    assert res["ocr_qr_conflict"] is True
    assert res["portrait_conflict"] is True
    assert "OCR & QR consistency" in res["methods"]
    assert "Portrait comparison" in res["methods"]
    assert "name, date of birth, Aadhaar ending and postal PIN" in res["explanation"]
    assert "cosine 0.171" in res["explanation"]


def test_portrait_low_similarity_uncertain_is_explained() -> None:
    res = correlate_region_evidence(
        key="portrait",
        action="Changed",
        count=10000,
        ssim_mean=0.30,
        before={"edges": 200, "stroke_px": 2.0, "noise": 4.0},
        after={"edges": 220, "stroke_px": 2.1, "noise": 4.2},
        repeated=False,
        evidence={"face": {"status": "UNCERTAIN", "combined": 0.199}},
        kind="aadhaar_front",
    )
    assert res["portrait_conflict"] is False
    assert "Portrait comparison" in res["methods"]
    assert "low similarity to the QR portrait" in res["explanation"]
    assert "0.199" in res["explanation"]


def test_repeated_patch_ignores_blanked_framed_strip() -> None:
    orig = np.full((200, 400), 245, np.uint8)
    orig[10:190, 10:390] = 240
    # Draw two dark card-border strips with blank interiors.
    img = orig.copy()
    cv2.rectangle(img, (20, 160), (140, 185), 248, -1)
    cv2.line(img, (20, 185), (140, 185), 40, 2)
    cv2.rectangle(img, (180, 160), (300, 185), 248, -1)
    cv2.line(img, (180, 185), (300, 185), 40, 2)
    cv2.putText(orig, "SAMPLE", (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2)
    cv2.putText(orig, "OTHER", (190, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2)
    assert repeated_patch(img, orig, [20, 160, 140, 185]) is False


def test_detect_in_place_shift_and_not_deletion() -> None:
    orig = np.full((220, 420), 245, np.uint8)
    cv2.putText(orig, "HEADER TEST 1234", (80, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
    shifted = np.full_like(orig, 245)
    cv2.putText(shifted, "HEADER TEST 1234", (80, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
    info = detect_in_place_shift([70, 40, 360, 120], shifted, orig)
    assert info is not None
    assert abs(info["dx"]) <= 2
    assert 30 <= info["dy"] <= 40
    assert info["match"] >= 0.90

    deleted = orig.copy()
    cv2.rectangle(deleted, (320, 45), (350, 80), 245, -1)
    assert detect_in_place_shift([310, 40, 355, 85], deleted, orig) is None


def test_recompressed_match_surfaces_clear_explanation() -> None:
    rng = np.random.default_rng(11)
    base = rng.integers(30, 220, (240, 380, 3), dtype=np.uint8)
    cv2.rectangle(base, (20, 20), (360, 220), (245, 245, 245), -1)
    cv2.putText(base, "SYNTHETIC CARD", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(base, "ID 1234 5678", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    ok, buf = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    orig = Original(base, thumb(base), 0, "synthetic-key")
    m = Match(orig, base, 0, False, 0.99, mode="exact_canvas")
    layout, _ = analyze(recomp, "pan", m, {}, preview=False)
    assert layout["status"] == "UNCERTAIN"
    assert layout["recompressed_or_shifted"] is True
    assert not layout["changes"]
    q = assess_image_clarity(recomp, "front")
    q["resolution"] = "380 × 240"
    res = assess("pan", [q], {}, [layout], failed=False)
    assert res.verdict == "MANUAL_REVIEW"
    assert "uniform recompression" in res.explanation


def test_match_resized_synthetic_positive_and_negative() -> None:
    base = np.full((320, 520, 3), 240, np.uint8)
    for y in range(40, 290, 40):
        cv2.putText(base, f"FIELD LINE {y} ABCD", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2)
    cv2.rectangle(base, (360, 60), (480, 180), (40, 40, 40), 3)
    ref = Original(base, thumb(base), 0, "k")
    scaled = cv2.resize(base, (468, 288), interpolation=cv2.INTER_AREA)
    found = _match_resized(scaled, ref, 0)
    assert found is not None and found.mode == "aligned_resized" and not found.exact
    blank = np.full((288, 468, 3), 240, np.uint8)
    assert _match_resized(blank, ref, 0) is None


@pytest.mark.skipif(not (ROOT / "manifest.csv").is_file(), reason="local dataset absent")
def test_local_dataset_upload_reasons_and_robustness() -> None:
    with (ROOT / "manifest.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["photo_id"]: r for r in rows}

    # Check key upload and reason regressions using anonymized assertions.
    ocr_batch: dict[int, dict] = {}
    batch_dir = Path(__file__).resolve().parents[1] / ".local" / "demo-batch"
    for name in ("ocr0.jsonl", "ocr1.jsonl"):
        p = batch_dir / name
        if p.is_file():
            with p.open() as fh:
                for line in fh:
                    i, info = json.loads(line)
                    ocr_batch[i] = info

    for i, row in enumerate(rows):
        raw = (ROOT / row["image_path"]).read_bytes()
        img, _ext = validate(raw, Path(row["image_path"]).name)
        m = match(img, row["document"])
        assert m is not None
        lay, _ = analyze(img, row["document"], m, ocr_batch.get(i, {}), preview=False)
        changes = lay["changes"]
        if row["label"] == "genuine":
            assert m.exact and not changes and lay["status"] == "PASS"
        else:
            assert lay["status"] == "FAIL" and changes
            assert all(c["pixels"] >= 80 for c in changes)
            if row["document"] == "aadhaar_front":
                assert all(c["key"] != "logo" for c in changes)
            if "missing/removed" in row["reason"].lower():
                assert all(not c["repeated_patch"] for c in changes)

    # Check specific relocation/shift/QR-mismatch explanations.
    for pid, expected_action in (("PP2F1", "Relocated element"), ("PP4F1", "Shifted")):
        r = by_id[pid]
        img = validate((ROOT / r["image_path"]).read_bytes(), Path(r["image_path"]).name)[0]
        lay, _ = analyze(img, r["document"], match(img, r["document"]), {}, preview=False)
        assert expected_action in {c["action"] for c in lay["changes"]}

    if ocr_batch:
        for pid in ("AP4Fb14", "AP4Fb16"):
            idx = next(j for j, r in enumerate(rows) if r["photo_id"] == pid)
            r = rows[idx]
            img = validate((ROOT / r["image_path"]).read_bytes(), Path(r["image_path"]).name)[0]
            lay, _ = analyze(img, r["document"], match(img, r["document"]), ocr_batch[idx], preview=False)
            assert any(c["ocr_qr_conflict"] and c["portrait_conflict"] for c in lay["changes"])

    # Robustness spot-check on genuine + subtlest tampered samples.
    for pid, is_genuine in (("AP1RF", True), ("PP1R", True), ("AP2Ff11", False), ("PP3F1", False)):
        r = by_id[pid]
        img = validate((ROOT / r["image_path"]).read_bytes(), Path(r["image_path"]).name)[0]
        for variant in (
            cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR),
            cv2.resize(img, (int(img.shape[1] * 0.9), int(img.shape[0] * 0.9)), interpolation=cv2.INTER_AREA),
            np.ascontiguousarray(np.rot90(img, 2)),
        ):
            m = match(variant, r["document"])
            assert m is not None
            lay, _ = analyze(variant, r["document"], m, {}, preview=False)
            if is_genuine:
                assert not lay["changes"]
            else:
                assert lay["status"] == "FAIL" and lay["changes"]
