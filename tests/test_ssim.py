"""Regression coverage using only generated images."""

import csv
import json
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from screening.layers import mean_ssim, similarity_map
from screening.ssim_analysis import compare, measure, reference_ssim
from screening.ssim_calibration import FIELDS, run_comparisons
from screening.ssim_preprocessing import (
    LAYOUTS,
    SIZE,
    Config,
    decode,
    mask_for,
    prepare,
    rectify,
    register,
    template,
)
from screening.ssim_reports import synthetic
from screening.ssim_statistics import (
    aggregate,
    candidates,
    evaluate,
    metrics,
    summarize,
)


def test_identical():
    a = np.random.default_rng(12).integers(0, 256, (128, 100), dtype=np.uint8)
    assert mean_ssim(a, a) == pytest.approx(1, abs=1e-12)


def test_float_map_including_negative_scores():
    a = np.random.default_rng(41).uniform(0, 255, (90, 120))
    b = 255 - a
    score, oracle = reference_ssim(a, b)
    assert score < 0
    assert similarity_map(a, b).dtype == np.float64
    np.testing.assert_allclose(similarity_map(a, b), oracle, atol=1e-11)
    assert mean_ssim(a, b) == pytest.approx(score, abs=1e-12)


def test_no_quantization():
    a = np.full((48, 48), 128.0)
    score = mean_ssim(a, a + 0.08)
    assert 0.9999 < score < 1


def test_mask_window_strict_and_coverage():
    a = np.full(SIZE[::-1], 180.0)
    b = a.copy()
    b[50:] = 10
    boxes = {"label": (10, 10, 110, 50)}
    valid = np.ones_like(a, bool)
    m = measure(a, b, boxes, valid, oracle=True)
    assert m["eligible_pixels"] == 90 * 30
    assert m["masked"] == pytest.approx(1)
    assert m["raw_mean"] < 0.5 and m["difference_regions"] == 0
    valid[:, :90] = False
    with pytest.raises(ValueError, match="coverage"):
        measure(a, b, boxes, valid)


def test_skew_and_registration():
    a, b = synthetic()
    r = template(prepare(a, "pan"), LAYOUTS["pan"][1])
    card = prepare(b, "pan")
    result = compare(card, r)
    assert result["masked"] > 0.8
    assert result["alignment_confidence"] > 0
    assert compare(card, r, oracle=True)["masked"] == pytest.approx(
        result["masked"], abs=1e-10
    )
    assert compare(card, r) == result


def test_perspective():
    a = np.zeros((500, 800), np.uint8)
    points = np.int32([[62, 44], [733, 66], [710, 451], [92, 459]])
    cv2.fillConvexPoly(a, points, 210)
    cv2.circle(a, (62 + 75, 44 + 70), 15, 0, -1)
    image, boundary = rectify(a)
    assert boundary and image.shape == SIZE[::-1]
    assert image[45:86, 47:93].min() == 0 and image.mean() > 200


def test_unrelated_or_low_quality():
    a, _ = synthetic()
    r = template(prepare(a, "pan"), LAYOUTS["pan"][1])
    for img in (
        np.full_like(a, 255),
        np.random.default_rng(19).integers(0, 255, a.shape, np.uint8),
    ):
        with pytest.raises(ValueError):
            register(prepare(img, "pan"), r)


def test_decode_rejects_broken_and_limits():
    with pytest.raises(ValueError):
        decode(b"bad")
    data = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (200, 100)).save(data, "JPEG", exif=exif)
    assert decode(data.getvalue())[0].shape == (200, 100, 3)
    with pytest.raises(ValueError):
        decode(data.getvalue(), Config(max_pixels=1000))


def test_group_holdout_both_sides():
    rows = [
        {
            "id": i,
            "group": i,
            "reference_group": j,
            "kind": "pan",
            "mode": "generic",
            "label": "genuine",
            "masked": j / 10,
            "eligible_fraction": 0.1,
        }
        for i in range(4)
        for j in range(4)
        if i != j
    ]
    train = aggregate(rows, 3)
    assert {r["group"] for r in train} == {0, 1, 2}
    assert max(r["score"] for r in train) == pytest.approx(0.15)
    with pytest.raises(ValueError, match="Self"):
        aggregate([dict(rows[0], reference_group=0)])


def test_thresholds_and_confusion():
    obs = [
        {"group": i, "label": l, "score": s}
        for i in range(4)
        for l, s in (("tampered", 0.12), ("genuine", 0.93))
    ]
    c = candidates(obs)
    assert c["p05"] == 0.93 and 0.12 < c["youden"] < 0.93 and c["far05"] is None
    assert (
        metrics(np.array([True, True, False]), np.array([False, True, False]))["far"]
        == 0.5
    )
    assert (
        candidates([dict(r, group=i) for i in range(59) for r in obs[:2]])["far05"]
        > 0.12
    )


def test_insufficient_and_seeded_validation():
    assert not evaluate([], [])["validation"]
    rows = [
        {
            "id": f"{i}{label}",
            "group": i,
            "reference_group": j,
            "kind": "pan",
            "mode": "generic",
            "label": label,
            "masked": score,
            "eligible_fraction": 0.1,
        }
        for i in range(4)
        for j in range(4)
        if i != j
        for label, score in (("genuine", 0.65), ("tampered", 0.3))
    ]
    s = evaluate(rows, aggregate(rows))
    assert s["validation"]["youden"]["balanced_accuracy"] == 1
    assert s == evaluate(rows, aggregate(rows))


def make_dataset(root, missing=False):
    secret = "private_marker"
    a, _ = synthetic()
    files = {}
    for label in ("genuine", "reference"):
        p = root / "pan" / label / (secret + ".png")
        p.parent.mkdir(parents=True)
        files[label] = p.relative_to(root).as_posix()
        if not (missing and label == "reference"):
            cv2.imwrite(str(p), a)
    with (root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerow(
            {
                "document": "pan",
                "label": "genuine",
                "filename_person": secret,
                "reference_person": secret,
                "image_path": files["genuine"],
                "reference_path": files["reference"],
                "reason": secret,
            }
        )
    return a


def test_missing_reference(tmp_path):
    make_dataset(tmp_path, True)
    inv, scores, index = run_comparisons(tmp_path, tmp_path / "out")
    assert not index and not scores
    assert inv["samples"][0]["error"] == "missing reference"


def test_duplicates_suppressed_and_artifacts_anonymous(tmp_path):
    original = make_dataset(tmp_path)
    out = tmp_path / "out"
    inv, scores, index = run_comparisons(tmp_path, out)
    assert inv["summary"]["duplicates"] == 1 and not scores
    summarize(out, inv, scores, index)
    for p in out.rglob("*"):
        if p.is_file():
            assert b"private_marker" not in p.read_bytes()
    a = np.load(out / "references" / "S001.npy")
    assert (a[mask_for(LAYOUTS["pan"][1]) == 0] == 128).all()
    assert all(
        not s["enabled"] for s in json.loads((out / "thresholds.json").read_text())
    )
    np.testing.assert_array_equal(
        cv2.imread(str(next((tmp_path / "pan" / "reference").glob("*")))), original
    )


def test_runtime_skips_self_incompatible_and_damaged_templates(tmp_path):
    from screening.layout_views import inspect_layout

    a = make_dataset(tmp_path)
    out = tmp_path / "out"
    inv, scores, index = run_comparisons(tmp_path, out)
    summarize(out, inv, scores, index)
    assert inspect_layout(a, "pan", out)[0]["masked"] is None
    _, capture = synthetic()
    result, _ = inspect_layout(capture, "pan", out)
    assert result["median_ssim"] is not None
    assert result["threshold"] is None
    assert result["status"] == "UNCERTAIN"
    assert inspect_layout(capture, "aadhaar_back", out)[0]["masked"] is None
    np.save(out / "references" / "S001.npy", np.zeros(SIZE[::-1]))
    assert inspect_layout(capture, "pan", out)[0]["masked"] is None
