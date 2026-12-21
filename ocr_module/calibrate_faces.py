"""Calibrate AdaFace/ArcFace/combined similarity thresholds on consented sample cards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .face_compare import (
    DEFAULT_CONFIG_PATH,
    _cosine_similarity,
    _load_local_models,
    embed_with_flip,
    load_face_config,
    make_degraded_card_face,
    upscale_qr_preserving_aspect,
)
from .qr_aadhaar import detect_and_decode_qr, extract_secure_qr_photo

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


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


def _save_plots(
    scores_by_model: dict[str, tuple[list[float], list[float]]],
    out_dir: Path,
    t_low: float,
    t_high: float,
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
        if name == "combined":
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


def calibrate(
    cards_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_dir: Path = Path("calibration_out"),
    target_far: float = 0.01,
    target_frr: float = 0.01,
) -> dict[str, Any]:
    """Compute genuine/impostor similarity distributions and update config.json thresholds."""
    cfg = load_face_config(config_path)
    detector, embedders, flags = _load_local_models(cfg)
    if detector is None or not embedders:
        raise RuntimeError(f"Required local face models unavailable: {flags}")

    arc_cfg = cfg.get("models", {}).get("arcface", {})
    dom_cfg = cfg.get("domain_matching", {})
    models_cfg = cfg.get("models", {})

    entries: list[dict[str, Any]] = []
    for card_id, front_path, back_path in _discover_cards(cards_dir):
        front = cv2.imread(str(front_path), cv2.IMREAD_COLOR)
        back = cv2.imread(str(back_path), cv2.IMREAD_COLOR)
        if front is None or back is None:
            continue
        raw_qr = detect_and_decode_qr(back) or (detect_and_decode_qr(front) if back_path != front_path else None)
        if not raw_qr:
            continue
        qr_photo = extract_secure_qr_photo(raw_qr)
        if qr_photo is None:
            continue

        qr_up, qr_scale = upscale_qr_preserving_aspect(
            qr_photo,
            target_min_side=int(dom_cfg.get("qr_upscale_target_min_side", 160)),
            max_factor=float(dom_cfg.get("qr_upscale_max_factor", 4.0)),
        )
        card_face = detector.detect_and_align(front, det_thresh=float(arc_cfg.get("det_thresh", 0.5)), is_qr=False)
        qr_face = detector.detect_and_align(
            qr_up,
            det_thresh=float(arc_cfg.get("det_thresh", 0.5)),
            is_qr=True,
            qr_low_thresh=float(arc_cfg.get("qr_low_det_thresh", 0.15)),
            scale_from_native=qr_scale,
        )
        if card_face.aligned_112 is None or qr_face.aligned_112 is None:
            continue

        card_degr = make_degraded_card_face(
            card_face.aligned_112,
            qr_face.native_face_px,
            jpeg_quality=int(dom_cfg.get("degrade_jpeg_quality", 65)),
        )
        card_orig_embs = {name: embed_with_flip(m, card_face.aligned_112) for name, m in embedders.items()}
        card_degr_embs = {name: embed_with_flip(m, card_degr) for name, m in embedders.items()}
        qr_embs = {name: embed_with_flip(m, qr_face.aligned_112) for name, m in embedders.items()}
        entries.append({
            "id": card_id,
            "card_orig": card_orig_embs,
            "card_degr": card_degr_embs,
            "qr": qr_embs,
        })

    if len(entries) < 2:
        raise RuntimeError(
            f"Need at least 2 valid cards with both card face and QR photo to build impostor pairs; got {len(entries)}."
        )

    if len(entries) < 20:
        print(
            f"WARNING: Only {len(entries)} genuine pairs found (< 20). "
            "Recommended T_low/T_high thresholds are NOT statistically meaningful."
        )

    scores_by_model: dict[str, tuple[list[float], list[float]]] = {
        name: ([], []) for name in list(embedders.keys()) + ["combined"]
    }
    weights = {name: float(models_cfg.get(name, {}).get("weight", 1.0)) for name in embedders}
    total_w = sum(weights.values()) or 1.0

    for i, c_entry in enumerate(entries):
        for j, q_entry in enumerate(entries):
            is_genuine = i == j
            combined = 0.0
            for name in embedders:
                s_orig = _cosine_similarity(c_entry["card_orig"][name], q_entry["qr"][name])
                s_degr = _cosine_similarity(c_entry["card_degr"][name], q_entry["qr"][name])
                sim = max(s_orig, s_degr)
                scores_by_model[name][0 if is_genuine else 1].append(sim)
                combined += sim * (weights[name] / total_w)
            scores_by_model["combined"][0 if is_genuine else 1].append(combined)

    gen_arr = np.asarray(scores_by_model["combined"][0])
    imp_arr = np.asarray(scores_by_model["combined"][1])
    t_low, t_high, eer = recommend_thresholds(
        gen_arr, imp_arr, target_far=target_far, target_frr=target_frr
    )
    _save_plots(scores_by_model, out_dir, t_low, t_high)

    cfg.setdefault("thresholds", {})
    cfg["thresholds"]["T_low"] = t_low
    cfg["thresholds"]["T_high"] = t_high
    cfg["calibration"] = {
        "calibrated": True,
        "num_genuine": int(len(gen_arr)),
        "num_impostor": int(len(imp_arr)),
        "eer": eer,
        "target_far": target_far,
        "target_frr": target_frr,
    }
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg["calibration"] | {"T_low": t_low, "T_high": t_high}


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate face comparison thresholds on sample cards.")
    parser.add_argument("--cards-dir", type=Path, required=True, help="Folder of consented/dummy card images.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json.")
    parser.add_argument("--out-dir", type=Path, default=Path("calibration_out"), help="Output dir for plots.")
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--target-frr", type=float, default=0.01)
    args = parser.parse_args()

    summary = calibrate(
        args.cards_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        target_far=args.target_far,
        target_frr=args.target_frr,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
