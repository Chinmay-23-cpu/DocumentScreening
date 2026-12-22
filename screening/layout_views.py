"""Display layers use the same registered images, valid pixels and scores as calibration."""

import json
from hashlib import sha256
from .ssim_analysis import ALGORITHM
import re
import time
import cv2
import numpy as np
from .ssim_analysis import CALIBRATION, measure, similarity_map
from .ssim_preprocessing import (
    LAYOUTS,
    VERSION,
    Template,
    digest,
    features,
    mask_for,
    prepare,
    register,
)


def inspect_layout(image, kind, directory, progress=None):
    started = time.monotonic()
    result = dict(
        kind=kind,
        status="UNAVAILABLE",
        calibration="unavailable",
        threshold=None,
        masked=None,
        raw_mean=None,
        regional={},
        profile=None,
        coverage=None,
        alignment_confidence=None,
        difference_ratio=None,
        regions=[],
    )
    views = {}

    def finish(reason):
        result.update(
            explanation=reason,
            duration_ms=round(1000 * (time.monotonic() - started), 1),
        )
        return result, views

    if kind not in LAYOUTS:
        return finish("Unsupported layout.")
    if progress:
        progress(3)
    layout, boxes = LAYOUTS[kind]
    result["layout"] = layout
    try:
        card = prepare(image, kind)
        result["quality"] = card.quality
        views["normalized"] = card.gray
        index = json.loads((directory / "reference_index.json").read_text())
        config = None
        version = sha256(
            json.dumps([r["integrity"] for r in index if r["kind"] == kind]).encode()
        ).hexdigest()
        config_path = directory / "thresholds.json"
        if config_path.is_file():
            config = next(
                (
                    r
                    for r in json.loads(config_path.read_text())
                    if r["kind"] == kind
                    and r["layout"] == layout
                    and r["mode"] == "generic"
                    and r["reference_version"] == version
                    and r["algorithm_version"] == ALGORITHM
                    and r["calibration_version"] == CALIBRATION
                    and r["preprocessing_version"] == VERSION
                ),
                None,
            )
        if config:
            result.update(
                calibration=config["status"],
                independent_sources=config["independent_sources"],
            )
        subject = digest(image)
        mask = mask_for(boxes)
        candidates = []
        count = expected_count = 0
        measuring = False
        for item in index:
            if item["kind"] != kind or item["source_digest"] == subject:
                continue
            expected_count += 1
            if (
                item["layout"] != layout
                or item["regions"] != {k: list(v) for k, v in boxes.items()}
                or item["preprocessing_version"] != VERSION
                or item["calibration_version"] != CALIBRATION
                or not re.fullmatch(r"[A-Za-z0-9_-]+", item["id"])
            ):
                continue
            path = directory / "references" / (item["id"] + ".npy")
            if not path.is_file():
                continue
            a = np.load(path, allow_pickle=False)
            if (
                a.shape != mask.shape
                or digest(a) != item["integrity"]
                or np.any(a[mask == 0] != 128)
            ):
                continue
            ref = Template(a, boxes, *features(a.astype(np.uint8), mask))
            count += 1
            try:
                aligned, valid, confidence, transform = register(
                    card, ref, with_transform=True
                )
                if progress and not measuring:
                    progress(12)
                    measuring = True
                scores = measure(a, np.where(mask, aligned, 128.0), boxes, valid)
            except ValueError:
                continue
            candidates.append(
                (scores, item["id"], confidence, transform, a, aligned, valid)
            )
        result.update(references=count, registered=len(candidates))
        if not count:
            return finish("Missing independent reference for this layout.")
        if not candidates:
            return finish(
                "Insufficient alignment to this profile. Inspect the capture or check for a different layout."
            )
        median = float(np.median([c[0]["masked"] for c in candidates]))
        scores, profile, confidence, matrix, a, aligned, valid = min(
            candidates, key=lambda c: abs(c[0]["masked"] - median)
        )
        result.update(
            scores,
            profile=profile,
            alignment_confidence=confidence,
            median_ssim=median,
            status="UNCERTAIN",
        )
        sim = similarity_map(a, np.where(mask, aligned, 128.0))
        kernel = np.ones((11, 11), np.uint8)
        eligible = np.zeros_like(mask, dtype=bool)
        for name, box in boxes.items():
            eligible |= (
                cv2.erode(
                    (mask_for({name: box}) * valid).astype(np.uint8),
                    kernel,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 0
            )
        cutoff = scores["segmentation_cutoff"]
        binary = (
            (eligible & ((1 - sim) >= cutoff)).astype(np.uint8) * 255
            if cutoff is not None
            else np.zeros_like(mask)
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        gray = aligned.clip(0, 255).astype(np.uint8)
        boxed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        contour_view = cv2.drawContours(boxed.copy(), contours, -1, (40, 140, 255), 1)
        inverse = np.linalg.inv(matrix)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(boxed, (x, y), (x + w - 1, y + h - 1), (40, 100, 255), 1)
            points = cv2.perspectiveTransform(c.astype(np.float32), inverse)
            x, y, w, h = cv2.boundingRect(points)
            result["regions"].append(
                [
                    max(x, 0),
                    max(y, 0),
                    min(x + w, image.shape[1]),
                    min(y + h, image.shape[0]),
                ]
            )
        visual = np.uint8(np.clip(sim, 0, 1) * 255)
        heat = cv2.applyColorMap(255 - visual, cv2.COLORMAP_INFERNO)
        heat[~eligible] = boxed[~eligible] // 3
        views.update(
            aligned=gray,
            reference=a.astype(np.uint8),
            similarity=np.where(eligible, visual, 128).astype(np.uint8),
            heatmap=heat,
            binary=binary,
            contours=contour_view,
            boxes=boxed,
            comparison=np.hstack([gray, a.astype(np.uint8)]),
        )
        if (
            config
            and config.get("enabled") is True
            and config["status"] == "validated"
            and len(candidates) == count == expected_count
        ):
            threshold = config.get("selected_threshold")
            if type(threshold) in (float, int) and -1 <= threshold <= 1:
                result["threshold"] = threshold
                if median >= threshold:
                    result["status"] = "PASS"
                    return finish(
                        "Structural match against the calibrated reference set."
                    )
                return finish(
                    "Structural discrepancy. Review the differences with the original."
                )
        return finish(
            "Provisional structural comparison. The displayed reference is nearest the median. No decision threshold is active."
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        EOFError,
        cv2.error,
        np.linalg.LinAlgError,
    ):
        return finish("Reference or structural analysis unavailable.")
