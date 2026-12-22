"""Manifest validation and source-disjoint calibration comparisons. No filenames in output."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .ssim_analysis import CALIBRATION, compare, reference_ssim, similarity_map
from .ssim_preprocessing import (
    LAYOUTS,
    SIZE,
    VERSION,
    decode,
    digest,
    mask_for,
    prepare,
    template,
)

FIELDS = [
    "photo_id",
    "document",
    "label",
    "filename_person",
    "reference_person",
    "image_path",
    "reference_path",
    "reference_rotation_degrees",
    "reason",
    "source_batch",
    "source_photo_id",
    "source_file",
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(path, rows, fields):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fields)
        out.writeheader()
        out.writerows(rows)


def profile(kind):
    return {
        "kind": kind,
        "document_type": "pan" if kind == "pan" else "aadhaar",
        "side": "back" if kind.endswith("back") else "front",
        "layout": LAYOUTS[kind][0],
    }


def inventory(root):
    files = list(root.glob("*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one dataset manifest")
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError("Unknown manifest schema")
        rows = list(reader)
    metadata = {}
    owners = defaultdict(set)
    for r in rows:
        if r["image_path"] in metadata:
            raise ValueError("Repeated manifest image")
        metadata[r["image_path"]] = r
        owners[r["reference_path"]].add(r["reference_person"])
    people = sorted({r["reference_person"] for r in rows})
    ids = {s: f"G{i + 1:02}" for i, s in enumerate(people) if s}
    records = []
    cards = {}
    thumbs = {}
    seen = {}
    used_evaluations = set()
    refs = {}
    paths = {}
    for kind in LAYOUTS:
        for label in ("reference", "genuine", "tampered"):
            for p in sorted((root / kind / label).glob("*")):
                if not p.is_file() or p.name.startswith("."):
                    continue
                key = p.relative_to(root).as_posix()
                sid = f"S{len(records) + 1:03}"
                paths[key] = sid
                row = {
                    "id": sid,
                    "kind": kind,
                    "label": label,
                    "layout": LAYOUTS[kind][0],
                }
                records.append(row)
                if label == "reference":
                    if len(owners[key]) != 1 or not ids.get(next(iter(owners[key]))):
                        row["error"] = "unlinked reference"
                        continue
                    row["group"] = ids[next(iter(owners[key]))]
                    refs[key] = row
                else:
                    r = metadata.get(key)
                    if (
                        not r
                        or (kind, label) != (r["document"], r["label"])
                        or not ids.get(r["reference_person"])
                    ):
                        row["error"] = "invalid label or source"
                        continue
                    ref = refs.get(r["reference_path"])
                    if not ref or ref["kind"] != kind or ref.get("error"):
                        row["error"] = "missing reference"
                        continue
                    row.update(
                        group=ids[r["reference_person"]],
                        reference=ref["id"],
                        identity_conflict=r["filename_person"] != r["reference_person"],
                        rotation_hint=r["reference_rotation_degrees"]
                        in ("180", "-180"),
                    )
                try:
                    if p.stat().st_size > 10 * 1024**2:
                        raise ValueError()
                    a, fmt = decode(p.read_bytes())
                    row["extension_mismatch"] = fmt != {
                        ".png": "PNG",
                        ".jpg": "JPEG",
                        ".jpeg": "JPEG",
                    }.get(p.suffix.lower())
                    c = prepare(a, kind)
                except (OSError, ValueError, cv2.error):
                    row["error"] = "unreadable or invalid format"
                    continue
                h = digest(a)
                row.update(
                    format=fmt, width=a.shape[1], height=a.shape[0], quality=c.quality
                )
                if h in seen:
                    row["duplicate_of"] = seen[h]["id"]
                    if (
                        seen[h]["group"] != row["group"]
                        or h in used_evaluations
                        or label != "genuine"
                        or row.get("reference") != seen[h]["id"]
                    ):
                        row["error"] = "duplicate or conflicting label"
                        continue
                else:
                    seen[h] = row
                if label != "reference":
                    used_evaluations.add(h)
                cards[sid] = c
                thumbs[sid] = cv2.resize(
                    c.gray, (160, 100), interpolation=cv2.INTER_AREA
                )
                if label == "reference":
                    row["source_digest"] = h
    if not records:
        raise ValueError("Empty dataset")
    near = []
    for i, row in enumerate(records):
        sid = row["id"]
        if sid not in cards:
            continue
        for other in records[:i]:
            oid = other["id"]
            if (
                oid not in cards
                or other["kind"] != row["kind"]
                or row.get("duplicate_of") == oid
            ):
                continue
            if cv2.absdiff(thumbs[sid], thumbs[oid]).mean() <= 4:
                near.append([sid, oid])
                if row["group"] != other["group"]:
                    row["error"] = other["error"] = "cross-source near duplicate"
        if row["label"] == "reference":
            continue
        # Validate the CSV relationship independently of names. Never relabel to the closest.
        distances = {
            r["id"]: float(cv2.absdiff(cards[sid].gray, cards[r["id"]].gray).mean())
            for r in refs.values()
            if r["kind"] == row["kind"] and r["id"] in cards
        }
        row["linked_mae"] = distances[row["reference"]]
        if row["linked_mae"] > min(distances.values()) + 1e-8:
            row["error"] = "ambiguous source"
        row["pair_supported"] = (
            row["linked_mae"] < 30
            and sum(v == row["linked_mae"] for v in distances.values()) == 1
        )
        if row["identity_conflict"]:
            row["error"] = "conflicting identity metadata"
    summary = {
        "schema": FIELDS,
        "manifest_rows": len(rows),
        "unmatched_rows": len(set(metadata) - paths.keys()),
        "distinct_counts": {k: len({r[k] for r in rows}) for k in FIELDS},
        "labels": dict(
            Counter(
                r["label"] if r["label"] in ("genuine", "tampered") else "unknown"
                for r in rows
            )
        ),
        "identities": len(ids),
        "conflicts": sum(bool(r.get("identity_conflict")) for r in records),
        "duplicates": sum("duplicate_of" in r for r in records),
        "near_pairs": len(near),
        "near_cross_source": sum("cross-source" in r.get("error", "") for r in records),
        "rotation_hints": sum(bool(r.get("rotation_hint")) for r in records),
    }
    return {"summary": summary, "samples": records, "near_duplicates": near}, cards


def run_comparisons(root: Path, out: Path):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ("references", "masks"):
        (out / name).mkdir(exist_ok=True)
    inv, cards = inventory(root)
    refs = []
    index = []
    scores = []
    regions = []
    rejected = []
    errors = []
    for row in inv["samples"]:
        sid, kind = row["id"], row["kind"]
        if row.get("error"):
            continue
        card = cards[sid]
        if row["label"] == "reference":
            boxes = LAYOUTS[kind][1]
            ref = template(card, boxes)
            if not len(ref.points) or any(
                card.quality[k] for k in ("blur", "crop", "low_contrast")
            ):
                row["error"] = "reference quality"
                continue
            refs.append((row, ref))
            np.save(out / "references" / sid, ref.image)
            cv2.imwrite(str(out / "masks" / (sid + ".png")), mask_for(boxes) * 255)
            index.append(
                dict(
                    id=sid,
                    **profile(kind),
                    group=row["group"],
                    canonical=SIZE,
                    landmarks=ref.points.round(2).tolist(),
                    regions=boxes,
                    excluded="Entire complement including all identity, portrait, QR and signature fields",
                    integrity=digest(ref.image),
                    source_digest=row.pop("source_digest"),
                    preprocessing_version=VERSION,
                    calibration_version=CALIBRATION,
                )
            )
            continue
        for source, ref in refs:
            if source["kind"] != kind:
                continue
            paired = source["group"] == row["group"]
            rid = source["id"]
            if paired and (
                row["reference"] != rid
                or row.get("duplicate_of")
                or not row["pair_supported"]
            ):
                continue
            key = {
                "id": sid,
                "kind": kind,
                "layout": row["layout"],
                "label": row["label"],
                "group": row["group"],
                "mode": "paired" if paired else "generic",
                "reference": rid,
                "reference_group": source["group"],
            }
            try:
                m = compare(
                    card, ref, original=cards[rid] if paired else None, oracle=True
                )
            except ValueError as exc:
                rejected.append(dict(**key, reason=str(exc)))
                continue
            for name, value in m.pop("regional").items():
                regions.append(dict(**key, region=name, ssim=value))
            scores.append(dict(**key, **m))
            if len(errors) < 1 or errors[-1]["kind"] != kind:
                a, b = card.image, ref.image
                errors.append(
                    {
                        "kind": kind,
                        "max_abs_error": float(
                            np.abs(reference_ssim(a, b)[1] - similarity_map(a, b)).max()
                        ),
                    }
                )
    inv["rejections"] = rejected
    inv["agreement"] = errors
    write_json(out / "dataset_inventory.json", inv)
    write_json(out / "reference_index.json", index)
    table(out / "scores.csv", scores, ["id", "kind", "mode", "masked"])
    table(out / "regional_scores.csv", regions, ["id", "kind", "region", "ssim"])
    return inv, scores, index
