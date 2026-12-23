"""Image loading and preprocessing (grayscale, denoise, deskew, upscale)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .schemas import TransformMeta


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk in BGR color format."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Unable to decode image file: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA image to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, *, h: float = 7.0) -> np.ndarray:
    """Apply gentle non-local means denoising preserving thin text strokes."""
    if h <= 0:
        return gray
    return cv2.fastNlMeansDenoising(
        gray, None, h=h, templateWindowSize=7, searchWindowSize=21
    )


def estimate_skew_angle(
    gray: np.ndarray,
    *,
    max_angle: float = 12.0,
    coarse_step: float = 1.0,
    fine_step: float = 0.25,
    min_angle_threshold: float = 0.5,
) -> float:
    """Estimate document skew angle (degrees) via horizontal projection variance."""
    h, w = gray.shape[:2]
    if h < 20 or w < 20:
        return 0.0

    # Downscale to keep angle search fast and robust to fine pixel noise.
    probe_scale = min(1.0, 480.0 / float(max(h, w)))
    if probe_scale < 1.0:
        small = cv2.resize(
            gray,
            (max(1, int(round(w * probe_scale))), max(1, int(round(h * probe_scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    binary = cv2.threshold(
        small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    if int(np.count_nonzero(binary)) < 50:
        return 0.0

    sh, sw = binary.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    def _score(angle: float) -> float:
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            binary, rot, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0
        )
        profile = rotated.sum(axis=1, dtype=np.float64)
        return float(np.var(profile))

    base_score = _score(0.0)
    best_angle = 0.0
    best_score = base_score

    angle = -max_angle
    while angle <= max_angle + 1e-6:
        score = _score(angle)
        if score > best_score:
            best_score = score
            best_angle = angle
        angle += coarse_step

    fine_start = max(-max_angle, best_angle - coarse_step)
    fine_end = min(max_angle, best_angle + coarse_step)
    angle = fine_start
    while angle <= fine_end + 1e-6:
        score = _score(angle)
        if score > best_score:
            best_score = score
            best_angle = angle
        angle += fine_step

    # Avoid introducing tiny unnecessary rotation on already upright cards.
    if abs(best_angle) < min_angle_threshold or best_score < base_score * 1.03:
        return 0.0
    return float(best_angle)


def deskew(
    gray: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate image by angle_deg expanding the canvas so no corners are clipped."""
    h, w = gray.shape[:2]
    if abs(angle_deg) < 1e-6:
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return gray.copy(), identity

    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a = abs(rot[0, 0])
    sin_a = abs(rot[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    rot[0, 2] += (new_w / 2.0) - center[0]
    rot[1, 2] += (new_h / 2.0) - center[1]

    bg = int(np.median(gray))
    rotated = cv2.warpAffine(
        gray,
        rot,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg,
    )
    return rotated, rot


def upscale(
    gray: np.ndarray,
    *,
    target_min_side: int = 800,
    max_scale: float = 3.0,
) -> tuple[np.ndarray, float, float]:
    """Upscale low-resolution images while returning exact (sx, sy) factors applied."""
    h, w = gray.shape[:2]
    min_side = min(h, w)
    if min_side <= 0 or min_side >= target_min_side:
        return gray, 1.0, 1.0

    scale = min(max_scale, float(target_min_side) / float(min_side))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, new_w / float(w), new_h / float(h)


def preprocess_image(
    image: np.ndarray,
    *,
    target_min_side: int = 800,
    max_scale: float = 3.0,
    denoise_strength: float = 0.0,
    deskew_enabled: bool = True,
) -> tuple[np.ndarray, TransformMeta]:
    """Run grayscale -> denoise -> deskew -> upscale and return (image, TransformMeta)."""
    orig_h, orig_w = image.shape[:2]
    gray = to_grayscale(image)
    clean = denoise(gray, h=denoise_strength)
    angle_deg = estimate_skew_angle(clean) if deskew_enabled else 0.0
    deskewed, rot_matrix = deskew(clean, angle_deg)
    processed, sx, sy = upscale(
        deskewed, target_min_side=target_min_side, max_scale=max_scale
    )

    scale_matrix = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0]], dtype=np.float64)
    rot_3x3 = np.vstack([rot_matrix, [0.0, 0.0, 1.0]])
    forward_matrix = scale_matrix @ rot_3x3
    inverse_matrix = cv2.invertAffineTransform(forward_matrix)

    meta = TransformMeta(
        original_shape=(orig_h, orig_w),
        processed_shape=(processed.shape[0], processed.shape[1]),
        scale=float((sx + sy) / 2.0),
        rotation_deg=angle_deg,
        rotation_matrix=rot_matrix.tolist(),
        forward_matrix=forward_matrix.tolist(),
        inverse_matrix=inverse_matrix.tolist(),
    )
    return processed, meta
