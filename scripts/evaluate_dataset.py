"""Evaluate local originals from pixels, then score against a separate label ledger."""
import argparse
import csv
import json
import os
from pathlib import Path
from collections import Counter

import cv2
from screening.reference_matcher import ROOT, match, decode, digest, library
from screening.tamper_detection import analyze
from screening.pipeline_bridge import assess_image_clarity
from screening.assessment import assess
from screening.transport import validate


def evaluate(row, evidence):
    profile = row["document"]
    raw = (ROOT / row["image_path"]).read_bytes()
    frame, _ext = validate(raw, Path(row["image_path"]).name)
    selected = match(frame, profile)
    if not selected:
        return dict(verdict="INCONCLUSIVE", boxes=0, valid=False, upload_ok=True)
    kind = "pan" if profile == "pan" else "aadhaar"
    inputs = {profile: (frame, selected)}
    paired = None
    if kind == "aadhaar":
        partner = "aadhaar_back" if profile == "aadhaar_front" else "aadhaar_front"
        (original,) = [r for r in library(partner) if r.group == selected.original.group]
        inputs[partner] = (original.image, match(original.image, partner))
        paired = (
            inputs["aadhaar_front"][1].original.group
            == inputs["aadhaar_back"][1].original.group
        )
    quality, layouts = [], []
    for key in ["pan"] if kind == "pan" else ["aadhaar_front", "aadhaar_back"]:
        image, m = inputs[key]
        q = assess_image_clarity(image, "back" if key.endswith("back") else "front")
        q["resolution"] = f"{image.shape[1]} × {image.shape[0]}"
        quality.append(q)
        layout, _ = analyze(image, key, m, evidence, preview=False)
        layouts.append(layout)
    result = assess(
        kind, quality, evidence, layouts, failed="error" in evidence, paired=paired
    )
    changes = layouts[-1 if profile.endswith("back") else 0]["changes"]
    h, w = frame.shape[:2]
    return dict(
        verdict=result.verdict,
        upload_ok=True,
        boxes=len(changes),
        valid=all(
            0 <= l < r <= w and 0 <= t < b <= h
            for l, t, r, b in (c["box"] for c in changes)
        ),
        fields=[c["key"] for c in changes],
        actions=[c["action"] for c in changes],
        ocr_qr_conflicts=sum(bool(c.get("ocr_qr_conflict")) for c in changes),
        portrait_conflicts=sum(bool(c.get("portrait_conflict")) for c in changes),
        repeated_patches=sum(bool(c.get("repeated_patch")) for c in changes),
        tiny_fragments=sum(c["pixels"] < 80 for c in changes),
        selected=selected.original.key,
        qr=bool(evidence.get("qr", {}).get("decoded")),
        qr_result=(evidence.get("qr") or {}).get("result"),
        face=evidence.get("face", {}).get("combined") is not None,
        printed=next(c.status for c in result.checks if c.id == "printed"),
    )


def evaluate_mixed_pairs(by_id):
    """Verify mixed-enrollment and dual-tampered Aadhaar pair verdicts."""
    cases = [
        ("AP4RF", "AP4Fb13", "TAMPERED", False),
        ("AP1RF", "AP2RB", "DISCREPANCY_DETECTED", False),
        ("AP1Ff1", "AP1Fb1", "TAMPERED", True),
        ("AP1RF", "AP4Fb14", "TAMPERED", False),
        ("AP4RF", "AP4Fb14", "TAMPERED", True),
    ]
    results = []
    for front_id, back_id, expected_verdict, expected_paired in cases:
        f_row, b_row = by_id[front_id], by_id[back_id]
        f_img = validate((ROOT / f_row["image_path"]).read_bytes(), Path(f_row["image_path"]).name)[0]
        b_img = validate((ROOT / b_row["image_path"]).read_bytes(), Path(b_row["image_path"]).name)[0]
        fm, bm = match(f_img, "aadhaar_front"), match(b_img, "aadhaar_back")
        paired = fm.original.group == bm.original.group if (fm and bm) else None
        quality, layouts = [], []
        for side, img, prof, m in (
            ("front", f_img, "aadhaar_front", fm),
            ("back", b_img, "aadhaar_back", bm),
        ):
            q = assess_image_clarity(img, side)
            q["resolution"] = f"{img.shape[1]} × {img.shape[0]}"
            quality.append(q)
            lay, _ = analyze(img, prof, m, {}, preview=False)
            layouts.append(lay)
        res = assess("aadhaar", quality, {}, layouts, failed=False, paired=paired)
        ok = res.verdict == expected_verdict and paired is expected_paired
        results.append(
            dict(
                front=front_id,
                back=back_id,
                verdict=res.verdict,
                paired=paired,
                ok=ok,
            )
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ocr",
        type=Path,
        nargs="+",
        help="Minimized batch measurements from scripts.dataset_ocr",
    )
    p.add_argument(
        "--output", type=Path, default=Path(".local/demo-batch/evaluation.json")
    )
    args = p.parse_args()
    cv2.setNumThreads(2)
    with (ROOT / "manifest.csv").open(encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    by_id = {row["photo_id"]: row for row in samples}
    batch = {}
    for path in args.ocr or []:
        with path.open() as f:
            for line in f:
                i, info = json.loads(line)
                if i in batch:
                    raise ValueError("Repeated OCR result")
                batch[i] = info
    if args.ocr and set(batch) != set(range(len(samples))):
        raise ValueError("Incomplete OCR measurements")
    counts, details = Counter(), []
    for i, row in enumerate(samples):
        info = batch.get(i, {})
        item = evaluate(row, info)
        # Only the scoring step can see the labeled class and expected pairing.
        genuine = row["label"] == "genuine"
        matched = item.pop("selected", None) == digest(
            decode((ROOT / row["reference_path"]).read_bytes())[0]
        )
        correct = item["verdict"] == ("REFERENCE_MATCH" if genuine else "TAMPERED")
        reason_lower = row["reason"].lower()
        counts["correct"] += correct
        counts["upload_ok"] += item.get("upload_ok", False)
        counts["references"] += matched
        counts["ocr_errors"] += "error" in info
        counts["conflicting_metadata"] += (
            row["reference_person"] != row["filename_person"]
        )
        counts["tampered_with_boxes"] += not genuine and item["valid"] and item["boxes"] > 0
        counts["genuine_with_boxes"] += genuine and item["boxes"] > 0
        counts["false_accepts"] += not genuine and item["verdict"] == "REFERENCE_MATCH"
        counts["false_rejects"] += genuine and item["verdict"] in {
            "TAMPERED",
            "DISCREPANCY_DETECTED",
        }
        counts["aadhaar_front_logo_mislabels"] += (
            row["document"] == "aadhaar_front" and "logo" in item.get("fields", [])
        )
        counts["qr_mismatch_unexplained"] += (
            "qr code are mismatched" in reason_lower
            and item.get("qr_result") == "MISMATCH"
            and item.get("ocr_qr_conflicts", 0) == 0
        )
        counts["false_copy_move_on_removed"] += (
            "missing/removed" in reason_lower and item.get("repeated_patches", 0) > 0
        )
        counts["tiny_fragments_under_80"] += item.get("tiny_fragments", 0) > 0
        counts["shifted_detected"] += "Shifted" in item.get("actions", [])
        counts["moved_relocated_detected"] += any(
            a in ("Moved", "Relocated element") for a in item.get("actions", [])
        )
        counts["qr_readable"] += item.get("qr", False)
        counts["portraits_compared"] += item.get("face", False)
        counts["total"] += 1
        counts[row["document"] + "_" + row["label"]] += correct
        details.append(
            dict(
                index=i,
                profile=row["document"],
                expected=row["label"],
                correct=correct,
                reference_matched=matched,
                **item,
            )
        )
    mixed = evaluate_mixed_pairs(by_id)
    counts["mixed_pairs_ok"] = sum(m["ok"] for m in mixed)
    counts["mixed_pairs_total"] = len(mixed)
    counts["accuracy_percent"] = round(100 * counts["correct"] / len(samples), 3)
    counts["ocr_rows"] = len(batch)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w") as out:
        os.chmod(args.output, 0o600)
        json.dump(dict(summary=counts, mixed_pairs=mixed, results=details), out, indent=2)
    print(json.dumps(counts, indent=2))
    reason_bugs = (
        counts["aadhaar_front_logo_mislabels"]
        + counts["qr_mismatch_unexplained"]
        + counts["false_copy_move_on_removed"]
        + counts["tiny_fragments_under_80"]
    )
    if (
        counts["correct"] != len(samples)
        or counts["upload_ok"] != len(samples)
        or counts["references"] != len(samples)
        or counts["ocr_errors"]
        or counts["mixed_pairs_ok"] != len(mixed)
        or reason_bugs
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
