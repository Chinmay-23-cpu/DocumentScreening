"""Full precision measurements. The offline backend is also the numerical oracle."""

import cv2
import numpy as np

from .layers import similarity_map
from .ssim_preprocessing import DEFAULT, SIZE, mask_for, register

ALGORITHM = "gaussian-11-population-1"
CALIBRATION = "grouped-1"


def reference_ssim(a, b):
    from skimage.metrics import structural_similarity

    return structural_similarity(
        a.astype(float),
        b.astype(float),
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        win_size=11,
        use_sample_covariance=False,
        full=True,
    )


def localize(sim, eligible):
    """Otsu between-class variance on a histogram of floating point dissimilarities."""
    diff = 1 - sim
    values = diff[eligible]
    if np.ptp(values) < 1e-10:
        return np.zeros_like(eligible), None
    count, edges = np.histogram(values, bins=512)
    centers = (edges[1:] + edges[:-1]) / 2
    p = np.cumsum(count) / len(values)
    mu = np.cumsum(count * centers) / len(values)
    variance = (mu[-1] * p - mu) ** 2 / np.maximum(p * (1 - p), 1e-14)
    cutoff = float(edges[np.argmax(variance[:-1]) + 1])
    return (diff >= cutoff) & eligible, cutoff


def measure(a, b, boxes, valid, *, oracle=False, cfg=DEFAULT):
    """Both inputs are aligned. All 121 pixels must be inside the same valid region."""
    if oracle:
        raw, sim = reference_ssim(a, b)
    else:
        sim = similarity_map(a, b)
        raw = sim[5:-5, 5:-5].mean()
    kernel = np.ones((11, 11), np.uint8)

    def interior(m):
        return cv2.erode(
            m, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)

    inside = interior(valid.astype(np.uint8))
    eligible = np.zeros_like(valid, bool)
    regional = {}
    total = 0
    for name, rect in boxes.items():
        area = interior(mask_for({name: rect}))
        total += int(area.sum())
        area &= inside
        if area.any():
            regional[name] = float(sim[area].mean())
            eligible |= area
    pixels = int(eligible.sum())
    if not pixels or pixels < total * cfg.min_coverage or len(regional) != len(boxes):
        raise ValueError("insufficient coverage")
    changed, cutoff = localize(sim, eligible)
    scores = list(regional.values())
    return {
        "raw_mean": float(raw),
        "masked": float(sim[eligible].mean()),
        "regional": regional,
        "min_region": min(scores),
        "median_region": float(np.median(scores)),
        "std_region": float(np.std(scores)),
        "pixel_std": float(sim[eligible].std()),
        "difference_ratio": float(changed.sum() / pixels),
        "difference_regions": cv2.connectedComponents(changed.astype(np.uint8))[0] - 1,
        "segmentation_cutoff": cutoff,
        "eligible_pixels": pixels,
        "eligible_fraction": pixels / eligible.size,
        "coverage": pixels / total,
    }


def compare(card, ref, *, original=None, oracle=False, cfg=DEFAULT):
    aligned, valid, confidence = register(card, ref, cfg)
    if original is None:
        # Neutral canvas for the raw diagnostic. Only the eroded header contributes to the score.
        aligned = np.where(mask_for(ref.boxes), aligned, 128.0)
        a, boxes = ref.image, ref.boxes
    else:
        a, boxes = original.image, {"document": (0, 0, *SIZE)}
        valid &= original.valid.astype(bool)
    return dict(
        alignment_confidence=confidence,
        **measure(a, aligned, boxes, valid, oracle=oracle, cfg=cfg),
    )
