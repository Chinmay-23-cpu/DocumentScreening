"""Closed-set local comparison. No query filenames, labels or edit descriptions."""

from dataclasses import dataclass
from functools import lru_cache
import csv
from hashlib import sha256
import os
from pathlib import Path

import cv2
import numpy as np

from .ssim_preprocessing import decode, digest

ROOT = Path(__file__).resolve().parents[1] / "ssim_dataset"


@dataclass(frozen=True, eq=False)
class Original:
    image: np.ndarray
    thumb: np.ndarray
    group: tuple[str, str]
    key: str


@dataclass
class Match:
    original: Original
    aligned: np.ndarray
    rotation: int
    exact: bool
    agreement: float
    mode: str = "exact_canvas"


def thumb(image):
    return cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        (320, 200),
        interpolation=cv2.INTER_AREA,
    )


@lru_cache(maxsize=6)
def library(profile, *, dataset_only=False):
    # Check decoupled .local/references/ enrollment store first; fall back to ssim_dataset/.
    from .reference_enrollment import load_enrolled_images

    enrolled = [] if dataset_only else load_enrolled_images(profile)
    if enrolled:
        return tuple(
            Original(image, thumb(image), ("enrollment", group), pixels)
            for image, group, pixels in enrolled
        )

    # Reference identities never leave this process.
    folder = (ROOT / profile / "reference").resolve()
    manifest = ROOT / "manifest.csv"
    if not manifest.is_file():
        return ()
    links = {}
    with manifest.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            path = (ROOT / row["reference_path"]).resolve()
            person = row["reference_person"].strip()
            if path.parent != folder or not person:
                continue
            if links.setdefault(path, person) != person:
                raise ValueError("Inconsistent reference library")
    result = []
    for path in sorted(links):
        image = decode(path.read_bytes())[0]
        result.append(Original(image, thumb(image), ("dataset", links[path]), digest(image)))
    return tuple(result)


def _edge_and_stability(image, aligned):
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (image, aligned)]
    ink = cv2.Canny(b, 40, 100)
    edges = cv2.dilate(cv2.Canny(a, 40, 100), np.ones((3, 3), np.uint8))
    agreement = cv2.countNonZero(ink & edges) / max(cv2.countNonZero(ink), 1)
    delta = a.astype(np.int16) - b
    offset = np.median(delta)
    stable = float(np.mean(np.abs(delta - offset) <= 10))
    return agreement, stable


def _sift_homography_match(image, ref, turns, *, mode="aligned_resized", aspect_check=True, min_inliers=25, min_inlier_ratio=0.35, min_stable=0.70, min_agreement=0.35):
    """Warp a reference into the query frame only under strict homography and stability checks."""
    rotated_ref = np.ascontiguousarray(np.rot90(ref.image, -turns))
    ih, iw = image.shape[:2]
    rh, rw = rotated_ref.shape[:2]
    if aspect_check:
        aspect_ratio = (iw / ih) / (rw / rh)
        if not (0.85 <= aspect_ratio <= 1.18):
            return None
        if abs(aspect_ratio - 1.0) <= 0.03:
            interp = cv2.INTER_AREA if iw < rw else cv2.INTER_CUBIC
            direct = cv2.resize(rotated_ref, (iw, ih), interpolation=interp)
            agreement, stable = _edge_and_stability(image, direct)
            if stable >= min_stable and agreement >= min_agreement:
                return Match(ref, direct, turns, False, agreement, mode=mode)
    sift = cv2.SIFT_create(nfeatures=1500)
    gray_q = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rotated_ref, cv2.COLOR_BGR2GRAY)
    kp_r, desc_r = sift.detectAndCompute(gray_r, None)
    kp_q, desc_q = sift.detectAndCompute(gray_q, None)
    if desc_r is None or desc_q is None or len(kp_r) < min_inliers or len(kp_q) < min_inliers:
        return None
    matches = cv2.BFMatcher().knnMatch(desc_r, desc_q, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None
    src_pts = np.float32([kp_r[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp_q[m.trainIdx].pt for m in good])
    homography, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    if homography is None or inliers is None:
        return None
    keep = inliers.ravel().astype(bool)
    inlier_count = int(keep.sum())
    if inlier_count < min_inliers or float(keep.mean()) < min_inlier_ratio:
        return None
    corners = np.float32([[[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]]])
    projected = cv2.perspectiveTransform(corners, homography).reshape(4, 2)
    if not cv2.isContourConvex(projected.astype(np.float32)):
        return None
    area_ratio = float(cv2.contourArea(projected.astype(np.float32))) / float(iw * ih)
    if not (0.50 <= area_ratio <= 1.50):
        return None
    aligned = cv2.warpPerspective(
        rotated_ref,
        homography,
        (iw, ih),
        flags=cv2.INTER_CUBIC if iw > rw else cv2.INTER_AREA,
        borderMode=cv2.BORDER_REPLICATE,
    )
    agreement, stable = _edge_and_stability(image, aligned)
    if stable < min_stable or agreement < min_agreement:
        return None
    return Match(ref, aligned, turns, False, agreement, mode=mode)


def _match_resized(image, ref, turns):
    """Warp a reference into a resized query frame only under strict homography checks."""
    return _sift_homography_match(image, ref, turns, mode="aligned_resized", aspect_check=True)


def _match_perspective(image, originals):
    """Fallback SIFT+RANSAC matcher for skewed, tilted, or cropped captures of an enrolled original."""
    scored = []
    for ref in originals:
        cand = _sift_homography_match(
            image,
            ref,
            0,
            mode="aligned_resized",
            aspect_check=False,
            min_inliers=35,
            min_inlier_ratio=0.35,
            min_stable=0.72,
            min_agreement=0.40,
        )
        if cand is not None:
            scored.append(cand)
    if len(scored) != 1:
        return None
    return scored[0]


@lru_cache(maxsize=3)
def _dataset_links(profile):
    manifest = ROOT / "manifest.csv"
    if not manifest.is_file():
        return {}
    links = {}
    with manifest.open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["document"] != profile or row["filename_person"] != row["reference_person"]:
                continue
            query = (ROOT / row["image_path"]).resolve()
            reference = (ROOT / row["reference_path"]).resolve()
            if not query.is_relative_to(ROOT.resolve()) or reference.parent != (ROOT / profile / "reference").resolve():
                continue
            try:
                fingerprint = sha256(query.read_bytes()).digest()
                rotation = int(row["reference_rotation_degrees"] or 0)
            except (OSError, ValueError):
                continue
            if rotation % 90 == 0:
                links.setdefault(fingerprint, set()).add((reference, rotation // 90 % 4))
    return links


def match_judge_image(image, raw, profile):
    """Compare only an exact original or a dataset image with an explicit reference link."""
    exact = match(image, profile, dataset_only=True, exact_only=True)
    if exact or os.getenv("SCREENING_REFERENCE_MODE", "on").lower() == "off":
        return exact
    links = _dataset_links(profile).get(sha256(raw).digest(), ())
    if len(links) != 1:
        return None
    path, turns = next(iter(links))
    ref_image, _ = decode(path.read_bytes())
    ref_key = digest(ref_image)
    original = next((item for item in library(profile, dataset_only=True) if item.key == ref_key), None)
    if original is None:
        return None
    aligned = np.ascontiguousarray(np.rot90(ref_image, turns))
    if aligned.shape != image.shape:
        return _match_resized(image, original, -turns)
    agreement, stable = _edge_and_stability(image, aligned)
    if agreement < 0.45 or stable < 0.72:
        return _sift_homography_match(image, original, -turns, aspect_check=False)
    return Match(original, aligned, -turns, False, agreement)


def match(image, profile, *, dataset_only=False, exact_only=False):
    if os.getenv("SCREENING_REFERENCE_MODE", "on").lower() == "off":
        return None
    try:
        originals = library(profile, dataset_only=True) if dataset_only else library(profile)
    except (OSError, ValueError, KeyError, csv.Error):
        return None
    if not originals:
        return None
    candidates = []
    exact_matches = []
    for turns in range(4):
        frame = np.rot90(image, turns)
        sample = thumb(frame)
        for ref in originals:
            if (frame.shape[0] > frame.shape[1]) != (ref.image.shape[0] > ref.image.shape[1]):
                continue
            difference = cv2.absdiff(sample, ref.thumb)
            error = cv2.mean(difference)[0]
            if error == 0 and frame.shape == ref.image.shape and np.array_equal(frame, ref.image):
                exact_matches.append((turns, ref))
            candidates.append((error, turns, ref))
    if exact_matches:
        if len({ref.group for _, ref in exact_matches}) != 1:
            return None
        turns, ref = exact_matches[0]
        return Match(ref, image, turns, True, 1.0)
    if exact_only:
        return None
    candidates.sort(key=lambda item: item[0])
    if not candidates or candidates[0][0] > 32:
        return _match_perspective(image, originals)
    error, turns, ref = candidates[0]
    if len(candidates) > 1 and candidates[1][0] - error < 1:
        return None
    # Compare in the submitted coordinate frame. Never resample a native-size
    # edit (some alterations affect just a single small printed character).
    aligned = np.ascontiguousarray(np.rot90(ref.image, -turns))
    if aligned.shape != image.shape:
        return _match_resized(image, ref, turns)
    exact = np.array_equal(image, aligned)
    if exact:
        return Match(ref, aligned, turns, True, 1.0, mode="exact_canvas")
    agreement, stable = _edge_and_stability(image, aligned)
    if stable < 0.66 or agreement < 0.27:
        return None
    return Match(ref, aligned, turns, False, agreement, mode="exact_canvas")
