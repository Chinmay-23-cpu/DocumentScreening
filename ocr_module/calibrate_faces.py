"""Calibrate AdaFace/ArcFace/combined similarity thresholds on consented sample cards.

Defaults to dry-run mode: writes aggregate, PII-free calibration_report.json and plots
without modifying config.json. Applying calibrated thresholds requires --apply AND at
least --min-identities unique identities (default 20).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import pan_qr_adapter
from .face_compare import (
    DEFAULT_CONFIG_PATH,
    _cosine_similarity,
    _load_local_models,
    embed_with_flip,
    estimate_quality,
    load_face_config,
    make_degraded_card_face,
    upscale_qr_preserving_aspect,
)
from .qr_aadhaar import detect_and_decode_qr, extract_secure_qr_photo

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_DEFAULT_OUT_DIR = Path("output/face_calibration")
_PORTRAIT_WORDS = ("photograph", "photo", "portrait")
_SWAP_WORDS = ("swapped", "mismatched", "replaced")


def _hash_id(raw: str) -> str:
    """Return a short non-reversible identifier so raw names/paths never enter reports."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _qr_px_bucket(native_px: int | None) -> str:
    if native_px is None:
        return "unknown"
    if native_px < 35:
        return "<35px"
    if native_px < 50:
        return "35-49px"
    return ">=50px"


def _is_portrait_or_qr_swap_reason(reason: str) -> bool:
    low = reason.lower()
    has_swap = any(word in low for word in _SWAP_WORDS)
    has_target = any(word in low for word in (*_PORTRAIT_WORDS, "qr"))
    return has_swap and has_target


def _mentions_portrait_or_qr(reason: str) -> bool:
    low = reason.lower()
    return any(word in low for word in (*_PORTRAIT_WORDS, "qr"))


def _discover_cards(cards_dir: Path) -> list[tuple[str, Path, Path]]:
    """Discover (card_id, front_path, back_or_qr_path) from folder structure.

    Supports either:
      - Subfolders containing front.* and back.*
      - Flat image files containing both card photo and Secure QR
    """
    pairs: list[tuple[str, Path, Path]] = []
    subdirs = sorted(p for p in cards_dir.iterdir() if p.is_dir())
    if subdirs:
        for sub in subdirs:
            files = sorted(p for p in sub.iterdir() if p.suffix.lower() in _IMG_EXTS)
            front = next((p for p in files if "front" in p.stem.lower()), None)
            back = next((p for p in files if "back" in p.stem.lower()), None)
            if front and back:
                pairs.append((sub.name, front, back))
        return pairs

    for img_path in sorted(p for p in cards_dir.iterdir() if p.suffix.lower() in _IMG_EXTS):
        pairs.append((img_path.stem, img_path, img_path))
    return pairs


def _extract_qr_photo(
    front: np.ndarray,
    back: np.ndarray,
    *,
    doc_type: str = "auto",
    same_image: bool = False,
) -> tuple[np.ndarray | None, str | None]:
    """Extract embedded QR portrait for Aadhaar or PAN cards."""
    if doc_type in ("aadhaar", "auto"):
        raw_qr = detect_and_decode_qr(back)
        if not raw_qr and not same_image:
            raw_qr = detect_and_decode_qr(front)
        if raw_qr:
            qr_photo = extract_secure_qr_photo(raw_qr)
            if qr_photo is not None and qr_photo.size > 0:
                return qr_photo, None
            if doc_type == "aadhaar":
                return None, "NO_QR_PHOTO"
        elif doc_type == "aadhaar":
            return None, "NO_QR"

    if doc_type in ("pan", "auto"):
        res = pan_qr_adapter.decode(front, debug_qr=False)
        if res.status in ("OK", "PARTIAL_FIELDS") and res.photo_bytes:
            arr = np.frombuffer(res.photo_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img, None
            return None, "NO_QR_PHOTO"
        if res.status in ("OK", "PARTIAL_FIELDS"):
            return None, "NO_QR_PHOTO"
        return None, "NO_QR"

    return None, "NO_QR"


def _load_manifest_samples(
    manifest_path: Path,
    dataset_root: Path,
    *,
    include_tampered_non_portrait: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Build anonymous genuine and swapped-attack card specs from a manifest CSV.

    Pairs Aadhaar front and back rows sharing the same identity_key. Never exposes raw
    person names or file paths in returned metadata.
    """
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    genuine_aadhaar_front: dict[str, list[Path]] = defaultdict(list)
    genuine_aadhaar_back: dict[str, list[Path]] = defaultdict(list)
    genuine_samples: list[dict[str, Any]] = []
    attack_samples: list[dict[str, Any]] = []
    pending_front_swaps: list[tuple[str, Path]] = []
    pending_back_swaps: list[tuple[str, Path]] = []
    skipped: Counter[str] = Counter()

    for row in rows:
        doc = (row.get("document") or "").strip().lower()
        label = (row.get("label") or "").strip().lower()
        person_raw = (row.get("reference_person") or row.get("photo_id") or "").strip()
        rel_img = (row.get("image_path") or "").strip()
        reason = (row.get("reason") or "").strip()
        if not doc or not rel_img or not person_raw:
            skipped["MISSING_MANIFEST_FIELD"] += 1
            continue
        img_path = dataset_root / rel_img
        ident = _hash_id(person_raw)

        if label == "genuine":
            if doc == "aadhaar_front":
                genuine_aadhaar_front[ident].append(img_path)
            elif doc == "aadhaar_back":
                genuine_aadhaar_back[ident].append(img_path)
            elif doc == "pan":
                genuine_samples.append({
                    "id": _hash_id(f"pan:{rel_img}"),
                    "identity_key": ident,
                    "doc_type": "pan",
                    "front_path": img_path,
                    "back_path": img_path,
                    "cohort": "genuine",
                })
            continue

        if label == "tampered":
            if _is_portrait_or_qr_swap_reason(reason):
                if doc == "aadhaar_front" and any(w in reason.lower() for w in _PORTRAIT_WORDS):
                    pending_front_swaps.append((ident, img_path))
                elif doc == "aadhaar_back" and "qr" in reason.lower():
                    pending_back_swaps.append((ident, img_path))
                elif doc == "pan":
                    attack_samples.append({
                        "id": _hash_id(f"pan-swap:{rel_img}"),
                        "identity_key": ident,
                        "doc_type": "pan",
                        "front_path": img_path,
                        "back_path": img_path,
                        "cohort": "swapped_attack",
                    })
            elif include_tampered_non_portrait and not _mentions_portrait_or_qr(reason):
                if doc == "aadhaar_front":
                    genuine_aadhaar_front[ident].append(img_path)
                elif doc == "aadhaar_back":
                    genuine_aadhaar_back[ident].append(img_path)
                elif doc == "pan":
                    genuine_samples.append({
                        "id": _hash_id(f"pan-np:{rel_img}"),
                        "identity_key": ident,
                        "doc_type": "pan",
                        "front_path": img_path,
                        "back_path": img_path,
                        "cohort": "genuine_non_portrait_edit",
                    })

    all_aadhaar_ids = sorted(set(genuine_aadhaar_front) | set(genuine_aadhaar_back))
    for ident in all_aadhaar_ids:
        fronts = genuine_aadhaar_front.get(ident, [])
        backs = genuine_aadhaar_back.get(ident, [])
        if not fronts or not backs:
            skipped["PAIR_INCOMPLETE"] += 1
            continue
        for f_idx, f_path in enumerate(fronts):
            for b_idx, b_path in enumerate(backs):
                genuine_samples.append({
                    "id": _hash_id(f"aadhaar:{ident}:{f_idx}:{b_idx}"),
                    "identity_key": ident,
                    "doc_type": "aadhaar",
                    "front_path": f_path,
                    "back_path": b_path,
                    "cohort": "genuine",
                })

    for idx, (ident, f_path) in enumerate(pending_front_swaps):
        backs = genuine_aadhaar_back.get(ident, [])
        if not backs:
            skipped["PAIR_INCOMPLETE"] += 1
            continue
        attack_samples.append({
            "id": _hash_id(f"aadhaar-fswap:{ident}:{idx}"),
            "identity_key": ident,
            "doc_type": "aadhaar",
            "front_path": f_path,
            "back_path": backs[0],
            "cohort": "swapped_attack",
        })

    for idx, (ident, b_path) in enumerate(pending_back_swaps):
        fronts = genuine_aadhaar_front.get(ident, [])
        if not fronts:
            skipped["PAIR_INCOMPLETE"] += 1
            continue
        attack_samples.append({
            "id": _hash_id(f"aadhaar-bswap:{ident}:{idx}"),
            "identity_key": ident,
            "doc_type": "aadhaar",
            "front_path": fronts[0],
            "back_path": b_path,
            "cohort": "swapped_attack",
        })

    return genuine_samples, attack_samples, skipped


def compute_roc_and_eer(
    genuine: np.ndarray, impostor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute ROC (FPR/FAR, TPR, thresholds) and Equal Error Rate (EER)."""
    all_scores = np.concatenate([genuine, impostor])
    thresholds = np.linspace(float(all_scores.min()) - 0.01, float(all_scores.max()) + 0.01, 500)
    fars = np.array([float(np.mean(impostor >= t)) for t in thresholds])
    frrs = np.array([float(np.mean(genuine < t)) for t in thresholds])
    tprs = 1.0 - frrs

    idx = int(np.argmin(np.abs(fars - frrs)))
    eer = float((fars[idx] + frrs[idx]) / 2.0)
    eer_thr = float(thresholds[idx])
    return fars, tprs, thresholds, eer, eer_thr


def recommend_thresholds(
    genuine: np.ndarray,
    impostor: np.ndarray,
    *,
    target_far: float = 0.01,
    target_frr: float = 0.01,
) -> tuple[float, float, float]:
    """Pick T_high at target FAR, T_low at target FRR, and EER."""
    fars, tprs, thresholds, eer, _eer_thr = compute_roc_and_eer(genuine, impostor)
    frrs = 1.0 - tprs

    high_candidates = np.where(fars <= target_far)[0]
    t_high = float(thresholds[high_candidates[0]]) if len(high_candidates) else float(thresholds[-1])

    low_candidates = np.where(frrs <= target_frr)[0]
    t_low = float(thresholds[low_candidates[-1]]) if len(low_candidates) else float(thresholds[0])

    if t_low > t_high:
        mid = float((t_low + t_high) / 2.0)
        t_low = round(mid - 0.05, 4)
        t_high = round(mid + 0.05, 4)
    return round(t_low, 4), round(t_high, 4), round(eer, 4)


def _summarize_distribution(
    genuine: list[float],
    impostor: list[float],
    *,
    target_far: float,
    target_frr: float,
) -> dict[str, Any]:
    if not genuine or not impostor:
        return {
            "status": "insufficient_pairs",
            "num_genuine": len(genuine),
            "num_impostor": len(impostor),
            "resolvable": False,
        }
    gen_arr = np.asarray(genuine, dtype=np.float64)
    imp_arr = np.asarray(impostor, dtype=np.float64)
    t_low, t_high, eer = recommend_thresholds(
        gen_arr, imp_arr, target_far=target_far, target_frr=target_frr
    )
    far_step = round(1.0 / len(imp_arr), 6)
    frr_step = round(1.0 / len(gen_arr), 6)
    return {
        "status": "ok",
        "num_genuine": int(len(gen_arr)),
        "num_impostor": int(len(imp_arr)),
        "min_genuine": round(float(gen_arr.min()), 4),
        "median_genuine": round(float(np.median(gen_arr)), 4),
        "max_genuine": round(float(gen_arr.max()), 4),
        "min_impostor": round(float(imp_arr.min()), 4),
        "median_impostor": round(float(np.median(imp_arr)), 4),
        "max_impostor": round(float(imp_arr.max()), 4),
        "eer": eer,
        "T_low": t_low,
        "T_high": t_high,
        "far_step": far_step,
        "frr_step": frr_step,
        "resolvable": bool(far_step <= target_far and frr_step <= target_frr),
    }


def _save_plots(
    scores_by_model: dict[str, tuple[list[float], list[float]]],
    out_dir: Path,
    t_low: float,
    t_high: float,
    primary_key: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [k for k, (g, i) in scores_by_model.items() if g and i]
    if not names:
        return

    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        gen, imp = scores_by_model[name]
        ax.hist(imp, bins=20, alpha=0.6, label="Impostor", color="#c03232", density=True)
        ax.hist(gen, bins=20, alpha=0.6, label="Genuine", color="#1d8a4e", density=True)
        if name == primary_key:
            ax.axvline(t_low, color="#8a5300", linestyle="--", label=f"T_low={t_low:.2f}")
            ax.axvline(t_high, color="#1d5bd6", linestyle="--", label=f"T_high={t_high:.2f}")
        ax.set_title(f"{name} scores")
        ax.set_xlabel("Cosine similarity")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "histograms.png", dpi=140)
    plt.close(fig)

    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    for name in names:
        gen, imp = scores_by_model[name]
        fars, tprs, _thrs, eer, _ = compute_roc_and_eer(np.asarray(gen), np.asarray(imp))
        ax_roc.plot(fars, tprs, label=f"{name} (EER={eer:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Accept Rate (FAR)")
    ax_roc.set_ylabel("True Accept Rate (TAR)")
    ax_roc.set_title("Face Comparison ROC")
    ax_roc.legend(fontsize=8)
    fig_roc.tight_layout()
    fig_roc.savefig(out_dir / "roc_curve.png", dpi=140)
    plt.close(fig_roc)


def _extract_entry(
    spec: dict[str, Any],
    detector: Any,
    embedders: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None, float]:
    arc_cfg = cfg.get("models", {}).get("arcface", {})
    dom_cfg = cfg.get("domain_matching", {})
    qual_cfg = cfg.get("quality", {})

    front = cv2.imread(str(spec["front_path"]), cv2.IMREAD_COLOR)
    back = cv2.imread(str(spec["back_path"]), cv2.IMREAD_COLOR)
    if front is None or back is None:
        return None, "IMAGE_READ_ERROR", 0.0

    qr_photo, qr_err = _extract_qr_photo(
        front,
        back,
        doc_type=spec.get("doc_type", "auto"),
        same_image=(spec["front_path"] == spec["back_path"]),
    )
    if qr_photo is None:
        return None, qr_err or "NO_QR_PHOTO", 0.0

    t0 = time.monotonic()
    qr_up, qr_scale = upscale_qr_preserving_aspect(
        qr_photo,
        target_min_side=int(dom_cfg.get("qr_upscale_target_min_side", 160)),
        max_factor=float(dom_cfg.get("qr_upscale_max_factor", 4.0)),
    )
    card_face = detector.detect_and_align(
        front, det_thresh=float(arc_cfg.get("det_thresh", 0.5)), is_qr=False
    )
    if card_face.aligned_112 is None:
        return None, "CARD_FACE_NOT_FOUND", 0.0

    qr_face = detector.detect_and_align(
        qr_up,
        det_thresh=float(arc_cfg.get("det_thresh", 0.5)),
        is_qr=True,
        qr_low_thresh=float(arc_cfg.get("qr_low_det_thresh", 0.15)),
        scale_from_native=qr_scale,
    )
    if qr_face.aligned_112 is None:
        return None, "QR_FACE_NOT_FOUND", 0.0

    qr_quality = estimate_quality(qr_photo, qr_face.native_face_px, qr_face.det_conf, qual_cfg)
    card_quality = estimate_quality(
        card_face.aligned_112, card_face.native_face_px, card_face.det_conf, qual_cfg
    )
    card_degr = make_degraded_card_face(
        card_face.aligned_112,
        qr_face.native_face_px,
        jpeg_quality=int(dom_cfg.get("degrade_jpeg_quality", 65)),
    )
    card_orig_embs = {name: embed_with_flip(m, card_face.aligned_112) for name, m in embedders.items()}
    card_degr_embs = {name: embed_with_flip(m, card_degr) for name, m in embedders.items()}
    qr_embs = {name: embed_with_flip(m, qr_face.aligned_112) for name, m in embedders.items()}
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    limited = bool(qr_face.used_fallback or qr_quality["low_quality"] or card_quality["low_quality"])
    return (
        {
            "id": spec["id"],
            "identity_key": spec["identity_key"],
            "doc_type": spec.get("doc_type", "auto"),
            "cohort": spec.get("cohort", "genuine"),
            "card_orig": card_orig_embs,
            "card_degr": card_degr_embs,
            "qr": qr_embs,
            "used_fallback": bool(qr_face.used_fallback),
            "low_qr_quality": bool(qr_quality["low_quality"]),
            "low_card_quality": bool(card_quality["low_quality"]),
            "limited": limited,
            "qr_px_bucket": _qr_px_bucket(qr_face.native_face_px),
        },
        None,
        elapsed_ms,
    )


def _score_pair_by_model(
    entry_a: dict[str, Any],
    entry_b: dict[str, Any],
    model_names: list[str],
    weights: dict[str, float],
    mode: str,
) -> tuple[dict[str, float], float]:
    per_model: dict[str, float] = {}
    for name in model_names:
        if mode == "card_to_qr":
            s_orig = _cosine_similarity(entry_a["card_orig"][name], entry_b["qr"][name])
            s_degr = _cosine_similarity(entry_a["card_degr"][name], entry_b["qr"][name])
            per_model[name] = max(s_orig, s_degr)
        elif mode == "card_to_card":
            per_model[name] = _cosine_similarity(entry_a["card_orig"][name], entry_b["card_orig"][name])
        else:
            per_model[name] = _cosine_similarity(entry_a["qr"][name], entry_b["qr"][name])
    total_w = sum(weights[name] for name in model_names) or 1.0
    combined = sum(per_model[name] * (weights[name] / total_w) for name in model_names)
    return per_model, float(combined)


def _evaluate_swapped_attacks(
    attacks: list[dict[str, Any]],
    model_names: list[str],
    weights: dict[str, float],
    model_key: str,
    stats_by_model: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not attacks:
        return {"total": 0}
    scores: dict[str, list[float]] = {name: [] for name in model_names}
    if len(model_names) > 1:
        scores[model_key] = []
    for entry in attacks:
        per_model, combined = _score_pair_by_model(entry, entry, model_names, weights, "card_to_qr")
        for name, val in per_model.items():
            scores[name].append(val)
        if len(model_names) > 1:
            scores[model_key].append(combined)

    out: dict[str, Any] = {"total": len(attacks), "by_model": {}}
    for key, vals in scores.items():
        arr = np.asarray(vals, dtype=np.float64)
        st = stats_by_model.get(key) or {}
        t_low = st.get("T_low")
        t_high = st.get("T_high")
        out["by_model"][key] = {
            "count": len(vals),
            "min": round(float(arr.min()), 4),
            "median": round(float(np.median(arr)), 4),
            "max": round(float(arr.max()), 4),
            "below_t_low": int(np.sum(arr <= float(t_low))) if isinstance(t_low, (int, float)) else None,
            "below_t_high": int(np.sum(arr < float(t_high))) if isinstance(t_high, (int, float)) else None,
        }
    return out


def calibrate(
    cards_dir: Path | None = None,
    *,
    manifest_path: Path | None = None,
    dataset_root: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_dir: Path = _DEFAULT_OUT_DIR,
    target_far: float = 0.01,
    target_frr: float = 0.01,
    min_identities: int = 20,
    modes: tuple[str, ...] = ("card_to_qr",),
    apply: bool = False,
    include_tampered_non_portrait: bool = False,
    sweep_weights: tuple[float, ...] = (),
    detector: Any | None = None,
    embedders: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate genuine/impostor face similarity distributions and optionally update config.json."""
    if manifest_path is None and cards_dir is None:
        raise ValueError("Provide either cards_dir or manifest_path.")

    cfg = load_face_config(config_path)
    if detector is None or embedders is None:
        loaded_det, loaded_embs, flags = _load_local_models(cfg)
        if detector is None:
            detector = loaded_det
        if embedders is None:
            embedders = loaded_embs
    else:
        flags = []
    if detector is None or not embedders:
        raise RuntimeError(f"Required local face models unavailable: {flags}")

    models_cfg = cfg.get("models", {})
    model_names = sorted(embedders.keys())
    model_key = "+".join(model_names)
    weights = {name: float(models_cfg.get(name, {}).get("weight", 1.0)) for name in model_names}

    skipped: Counter[str] = Counter()
    if manifest_path is not None:
        root = dataset_root if dataset_root is not None else manifest_path.parent
        genuine_specs, attack_specs, manifest_skipped = _load_manifest_samples(
            manifest_path, root, include_tampered_non_portrait=include_tampered_non_portrait
        )
        skipped.update(manifest_skipped)
    else:
        assert cards_dir is not None
        genuine_specs = [
            {
                "id": _hash_id(card_id),
                "identity_key": _hash_id(card_id),
                "doc_type": "auto",
                "front_path": front_p,
                "back_path": back_p,
                "cohort": "genuine",
            }
            for card_id, front_p, back_p in _discover_cards(cards_dir)
        ]
        attack_specs = []

    entries: list[dict[str, Any]] = []
    attack_entries: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    qr_buckets: Counter[str] = Counter()
    doc_counts: Counter[str] = Counter()
    fallback_count = 0
    low_qr_count = 0
    low_card_count = 0

    for spec in genuine_specs:
        entry, err, ms = _extract_entry(spec, detector, embedders, cfg)
        if entry is None:
            skipped[err or "UNKNOWN"] += 1
            continue
        entries.append(entry)
        latencies_ms.append(ms)
        qr_buckets[entry["qr_px_bucket"]] += 1
        doc_counts[entry["doc_type"]] += 1
        fallback_count += int(entry["used_fallback"])
        low_qr_count += int(entry["low_qr_quality"])
        low_card_count += int(entry["low_card_quality"])

    attack_skipped: Counter[str] = Counter()
    for spec in attack_specs:
        entry, err, _ms = _extract_entry(spec, detector, embedders, cfg)
        if entry is None:
            attack_skipped[err or "UNKNOWN"] += 1
            continue
        attack_entries.append(entry)

    unique_identities = len({e["identity_key"] for e in entries})
    if unique_identities < 2:
        raise RuntimeError(
            f"Need at least 2 distinct identities with usable card and QR faces; got {unique_identities}."
        )

    score_keys = list(model_names) + ([model_key] if len(model_names) > 1 else [])
    mode_results: dict[str, Any] = {}
    primary_plot_scores: dict[str, tuple[list[float], list[float]]] = {}
    primary_stats_by_model: dict[str, dict[str, Any]] = {}

    for mode in modes:
        if mode not in {"card_to_qr", "card_to_card", "qr_to_qr"}:
            raise ValueError(f"Unsupported calibration mode: {mode}")
        overall: dict[str, tuple[list[float], list[float]]] = {k: ([], []) for k in score_keys}
        clean: dict[str, tuple[list[float], list[float]]] = {k: ([], []) for k in score_keys}
        limited: dict[str, tuple[list[float], list[float]]] = {k: ([], []) for k in score_keys}
        by_doc: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
        by_bucket: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

        for i, entry_a in enumerate(entries):
            for j, entry_b in enumerate(entries):
                if mode != "card_to_qr" and i == j:
                    continue
                if entry_a["doc_type"] != entry_b["doc_type"]:
                    continue
                is_genuine = entry_a["identity_key"] == entry_b["identity_key"]
                idx = 0 if is_genuine else 1
                per_model, combined = _score_pair_by_model(entry_a, entry_b, model_names, weights, mode)
                for name, val in per_model.items():
                    overall[name][idx].append(val)
                if len(model_names) > 1:
                    overall[model_key][idx].append(combined)

                primary_val = combined if len(model_names) > 1 else per_model[model_names[0]]
                pair_limited = bool(entry_a["limited"] or entry_b["limited"])
                target = limited if pair_limited else clean
                for name, val in per_model.items():
                    target[name][idx].append(val)
                if len(model_names) > 1:
                    target[model_key][idx].append(combined)

                by_doc[entry_a["doc_type"]][idx].append(primary_val)
                if mode == "card_to_qr":
                    by_bucket[entry_b["qr_px_bucket"]][idx].append(primary_val)

        stats_by_model = {
            k: _summarize_distribution(g, imp, target_far=target_far, target_frr=target_frr)
            for k, (g, imp) in overall.items()
        }
        mode_results[mode] = {
            "by_model": stats_by_model,
            "clean": {
                k: _summarize_distribution(g, imp, target_far=target_far, target_frr=target_frr)
                for k, (g, imp) in clean.items()
            },
            "quality_limited": {
                k: _summarize_distribution(g, imp, target_far=target_far, target_frr=target_frr)
                for k, (g, imp) in limited.items()
            },
            "by_doc_type": {
                doc: _summarize_distribution(g, imp, target_far=target_far, target_frr=target_frr)
                for doc, (g, imp) in sorted(by_doc.items())
            },
            "by_qr_face_px": {
                b: _summarize_distribution(g, imp, target_far=target_far, target_frr=target_frr)
                for b, (g, imp) in sorted(by_bucket.items())
            },
        }
        if mode == "card_to_qr":
            primary_plot_scores = overall
            primary_stats_by_model = stats_by_model

    if not primary_stats_by_model and modes:
        first_mode = modes[0]
        primary_stats_by_model = mode_results[first_mode]["by_model"]

    primary_stats = primary_stats_by_model.get(model_key, {})
    swapped_report = _evaluate_swapped_attacks(
        attack_entries, model_names, weights, model_key, primary_stats_by_model
    )

    sweep_results: list[dict[str, Any]] = []
    if sweep_weights and "adaface" in embedders and "arcface" in embedders and "card_to_qr" in modes:
        for w_ada in sweep_weights:
            w_ada = float(np.clip(w_ada, 0.0, 1.0))
            w_map = {"adaface": w_ada, "arcface": 1.0 - w_ada}
            gen_s: list[float] = []
            imp_s: list[float] = []
            for entry_a in entries:
                for entry_b in entries:
                    if entry_a["doc_type"] != entry_b["doc_type"]:
                        continue
                    _, comb = _score_pair_by_model(entry_a, entry_b, model_names, w_map, "card_to_qr")
                    (gen_s if entry_a["identity_key"] == entry_b["identity_key"] else imp_s).append(comb)
            summary = _summarize_distribution(gen_s, imp_s, target_far=target_far, target_frr=target_frr)
            swapped_below_low = None
            if attack_entries and isinstance(summary.get("T_low"), (int, float)):
                atk_scores = [
                    _score_pair_by_model(e, e, model_names, w_map, "card_to_qr")[1]
                    for e in attack_entries
                ]
                swapped_below_low = int(sum(s <= float(summary["T_low"]) for s in atk_scores))
            sweep_results.append({
                "weight_adaface": round(w_ada, 3),
                "weight_arcface": round(1.0 - w_ada, 3),
                "swapped_below_t_low": swapped_below_low,
                **summary,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    if primary_plot_scores and primary_stats.get("status") == "ok":
        _save_plots(
            primary_plot_scores,
            out_dir,
            float(primary_stats["T_low"]),
            float(primary_stats["T_high"]),
            model_key,
        )

    meets_identity_gate = unique_identities >= min_identities
    if apply:
        if not meets_identity_gate:
            raise RuntimeError(
                f"Refusing to apply calibration: found {unique_identities} unique identities "
                f"(< required min_identities={min_identities}). Re-run without --apply for a dry-run pilot."
            )
        if primary_stats.get("status") != "ok":
            raise RuntimeError("Refusing to apply calibration: card_to_qr lacks genuine/impostor pairs.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = config_path.with_name(f"{config_path.name}.bak.{stamp}")
        shutil.copy2(config_path, backup_path)

        margin = float(cfg.get("thresholds", {}).get("uncertain_margin_low_quality", 0.1))
        cfg.setdefault("thresholds", {})
        cfg["thresholds"]["T_low"] = primary_stats["T_low"]
        cfg["thresholds"]["T_high"] = primary_stats["T_high"]

        thr_by_model = cfg.setdefault("thresholds_by_model", {})
        for key, st in primary_stats_by_model.items():
            if st.get("status") != "ok":
                continue
            thr_by_model[key] = {
                "T_low": st["T_low"],
                "T_high": st["T_high"],
                "uncertain_margin_low_quality": margin,
                "eer": st["eer"],
                "num_genuine": st["num_genuine"],
                "num_impostor": st["num_impostor"],
                "calibrated": True,
            }

        cfg["calibration"] = {
            "calibrated": True,
            "active_models": model_names,
            "model_key": model_key,
            "num_identities": unique_identities,
            "num_genuine": primary_stats["num_genuine"],
            "num_impostor": primary_stats["num_impostor"],
            "eer": primary_stats["eer"],
            "target_far": target_far,
            "target_frr": target_frr,
            "far_step": primary_stats["far_step"],
            "frr_step": primary_stats["frr_step"],
            "doc_types": sorted(doc_counts.keys()),
            "modes": list(modes),
        }
        config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    report: dict[str, Any] = {
        "applied": bool(apply),
        "calibrated": bool(apply),
        "active_models": model_names,
        "model_key": model_key,
        "model_flags": flags,
        "target_far": target_far,
        "target_frr": target_frr,
        "min_identities": min_identities,
        "meets_identity_gate": meets_identity_gate,
        "dataset": {
            "total_genuine_specs": len(genuine_specs),
            "valid_entries": len(entries),
            "unique_identities": unique_identities,
            "by_doc_type": dict(sorted(doc_counts.items())),
            "skipped": dict(sorted(skipped.items())),
            "alignment_fallback_count": fallback_count,
            "low_qr_quality_count": low_qr_count,
            "low_card_quality_count": low_card_count,
            "qr_face_px_buckets": dict(sorted(qr_buckets.items())),
            "attack_specs": len(attack_specs),
            "valid_swapped_attacks": len(attack_entries),
            "attack_skipped": dict(sorted(attack_skipped.items())),
            "median_extract_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else None,
        },
        "modes": mode_results,
        "swapped_attacks": swapped_report,
        "weight_sweep": sweep_results,
        "privacy": "Aggregate metrics and hashed identifiers only; no images, embeddings, or raw names persisted.",
    }
    (out_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if not meets_identity_gate:
        print(
            f"WARNING: Only {unique_identities} unique identities found (< {min_identities}). "
            "Results are a pilot diagnostic only and NOT statistically calibrated."
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate face comparison thresholds on sample cards.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cards-dir", type=Path, help="Folder of consented/dummy card images.")
    source.add_argument("--manifest", type=Path, help="CSV manifest matching ssim_dataset schema.")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Base folder for manifest image_path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json.")
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR, help="Output dir for report/plots.")
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--target-frr", type=float, default=0.01)
    parser.add_argument("--min-identities", type=int, default=20)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["card_to_qr"],
        choices=["card_to_qr", "card_to_card", "qr_to_qr"],
    )
    parser.add_argument(
        "--include-tampered-non-portrait",
        action="store_true",
        help="Include tampered rows that do not alter portrait/QR in genuine identity pairs.",
    )
    parser.add_argument(
        "--sweep-weights",
        type=str,
        default="",
        help="Comma-separated AdaFace weights (e.g. 0.0,0.4,0.5,0.6,0.7,1.0) for A/B analysis.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write calibrated thresholds to config.json (refuses if unique_identities < --min-identities).",
    )
    args = parser.parse_args()

    sweep = tuple(float(x.strip()) for x in args.sweep_weights.split(",") if x.strip())
    report = calibrate(
        args.cards_dir,
        manifest_path=args.manifest,
        dataset_root=args.dataset_root,
        config_path=args.config,
        out_dir=args.out_dir,
        target_far=args.target_far,
        target_frr=args.target_frr,
        min_identities=args.min_identities,
        modes=tuple(args.modes),
        apply=args.apply,
        include_tampered_non_portrait=args.include_tampered_non_portrait,
        sweep_weights=sweep,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
