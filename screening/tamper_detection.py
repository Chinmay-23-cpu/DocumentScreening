"""Localize changes in known digital originals at native pixel resolution."""

import cv2
import numpy as np

from .layers import similarity_map
from .region_comparison import (
    LABELS,
    correlate_region_evidence,
    detect_displaced_pairs,
    detect_in_place_shift,
    field_at,
    region_metrics,
    repeated_patch,
)


def _draw_dashed_rect(img, p1, p2, color, thickness=2, dash=8, gap=4):
    x1, y1 = p1
    x2, y2 = p2
    for (ax, ay), (bx, by) in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        dist = float(np.hypot(bx - ax, by - ay))
        if dist < 1:
            continue
        dx, dy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            s = (int(round(ax + dx * pos)), int(round(ay + dy * pos)))
            e = (int(round(ax + dx * end)), int(round(ay + dy * end)))
            cv2.line(img, s, e, color, thickness, cv2.LINE_AA)
            pos += dash + gap


def _boxes_close(box_a, box_b, pad_x, pad_y):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (
        ax2 + pad_x < bx1
        or bx2 + pad_x < ax1
        or ay2 + pad_y < by1
        or by2 + pad_y < ay1
    )


def analyze(image, kind, match, evidence, *, preview=True, advisory=False):
    ref = match.aligned
    match_mode = getattr(match, "mode", "exact_canvas")
    resized = match_mode == "aligned_resized"
    a, b = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (image, ref)]
    h, w = a.shape
    diff_a = cv2.GaussianBlur(a, (3, 3), 0.7) if resized else a
    diff_b = cv2.GaussianBlur(b, (3, 3), 0.7) if resized else b
    # Compensate a global brightness shift before isolating coherent local edits.
    signed = diff_a.astype(np.int16) - diff_b
    offset = int(np.median(signed))
    diff = np.minimum(255, np.abs(signed - offset)).astype(np.uint8)
    mask = (diff > (48 if resized else 35)).astype(np.uint8)
    smooth = cv2.blur(mask.astype(np.float32), (5, 5))
    mask[smooth < (0.28 if resized else 0.16)] = 0
    kernel = np.ones((max(3, h // 55), max(5, w // 36)), np.uint8)
    groups = cv2.dilate(mask, kernel)
    contours = cv2.findContours(groups, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    scale = min(1.0, 1000 / w)

    def resize(im):
        return cv2.resize(
            im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )

    small_a, small_b = resize(a), resize(b)
    sim = similarity_map(small_a, small_b)
    # Dispersed residuals are not reliable evidence for a specific field.
    tiles = cv2.resize(mask.astype(np.float32), (6, 4), interpolation=cv2.INTER_AREA)
    widespread = advisory and np.count_nonzero(tiles > 0.07) >= 12
    if widespread:
        contours = ()
    candidates = []
    min_pixels = max(24, w * h * 0.00010) if resized else max(12, w * h * 0.00003)
    min_sim_ceil = 0.72 if resized else 0.86
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw * bh < max(16, w * h * 0.00008):
            continue
        part = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(part, [contour], -1, 1, -1, offset=(-x, -y))
        part &= mask[y : y + bh, x : x + bw]
        count = cv2.countNonZero(part)
        if count < min_pixels or count < 0.008 * bw * bh:
            continue
        xx, yy, cw, ch = cv2.boundingRect(part)
        left = max(0, x + xx - 3)
        top = max(0, y + yy - 3)
        right = min(w, x + xx + cw + 3)
        bottom = min(h, y + yy + ch + 3)
        box = [left, top, right, bottom]
        sub = sim[
            int(top * scale) : int(np.ceil(bottom * scale)),
            int(left * scale) : int(np.ceil(right * scale)),
        ]
        if not sub.size or sub.min() > min_sim_ceil:
            continue
        key = field_at(kind, box, w, h, evidence)
        candidates.append((box, count, float(sub.mean()), key, part, (x, y, bw, bh), float(sub.min())))

    # Suppress tiny satellite fragments next to or sharing the key of a main edit box.
    pad_x, pad_y = int(round(w * 0.06)), int(round(h * 0.06))
    major = [c for c in candidates if c[1] >= 250]
    kept = []
    for cand in candidates:
        box, count, _, key, _, _, _ = cand
        bw_box, bh_box = box[2] - box[0], box[3] - box[1]
        if (
            count < 80
            and min(bw_box, bh_box) < 26
            and any(
                m[3] == key or _boxes_close(box, m[0], pad_x, pad_y)
                for m in major
            )
        ):
            continue
        kept.append(cand)
        if len(kept) >= 16:
            break

    changes = []
    accepted = np.zeros_like(mask)
    for box, count, ssim_raw, key, part, (x, y, bw, bh), ssim_min in kept:
        left, top, right, bottom = box
        region = np.s_[top:bottom, left:right]
        before, after = region_metrics(b, region), region_metrics(a, region)
        action = "Removed" if after["edges"] < before["edges"] * 0.12 else "Changed"
        repeated = (
            False
            if (advisory or action == "Removed" or after["edges"] < before["edges"] * 0.20)
            else repeated_patch(small_a, small_b, [round(v * scale) for v in box])
        )
        ssim_mean = round(ssim_raw, 5)
        if advisory:
            action = "Visual difference"
            correlated = {
                "reason_code": "VISUAL_DIFFERENCE",
                "severity": "low",
                "methods": ["Regional SSIM", "Pixel difference"],
                "edge_delta": after["edges"] - before["edges"],
                "stroke_delta": round(after["stroke_px"] - before["stroke_px"], 2),
                "noise_delta": round(after["noise"] - before["noise"], 2),
                "ocr_qr_conflict": False,
                "portrait_conflict": False,
                "explanation": f"Visual difference near {LABELS[key].lower()}. {count:,} pixels exceeded the difference threshold. Mean regional SSIM {ssim_mean:.3f}.",
            }
        else:
            correlated = correlate_region_evidence(
                key=key,
                action=action,
                count=count,
                ssim_mean=ssim_mean,
                before=before,
                after=after,
                repeated=repeated,
                evidence=evidence,
                kind=kind,
            )
        changes.append(
            dict(
                repeated_patch=repeated,
                key=key,
                label=LABELS[key],
                action=action,
                reason_code=correlated["reason_code"],
                box=box,
                pixels=count,
                ssim=ssim_mean,
                ssim_min=round(ssim_min, 5),
                before=before,
                after=after,
                severity=correlated["severity"],
                methods=correlated["methods"],
                edge_delta=correlated["edge_delta"],
                stroke_delta=correlated["stroke_delta"],
                noise_delta=correlated["noise_delta"],
                ocr_qr_conflict=correlated["ocr_qr_conflict"],
                portrait_conflict=correlated["portrait_conflict"],
                explanation=correlated["explanation"],
            )
        )
        accepted[y : y + bh, x : x + bw] |= part

    if not advisory and len(changes) >= 2:
        from .discard_reasons import reason_code_for_change

        detect_displaced_pairs(changes, a, b, 1.0)
        for item in changes:
            if item["action"] in {"Moved", "Relocated element"}:
                item["reason_code"] = reason_code_for_change(
                    action=item["action"],
                    repeated=bool(item.get("repeated_patch")),
                    qr_mismatch=bool(item.get("ocr_qr_conflict")),
                    face_mismatch=bool(item.get("portrait_conflict")),
                    key=item["key"],
                )

    # Identify single-box in-place translations (e.g., shifted header, QR, or Aadhaar line).
    if not advisory and not resized:
        for item in changes:
            if item["action"] != "Changed" or item.get("moved_to") or item.get("moved_from"):
                continue
            shift = detect_in_place_shift(item["box"], a, b)
            if shift is None:
                continue
            item["action"] = "Shifted"
            item["shift"] = shift
            correlated = correlate_region_evidence(
                key=item["key"],
                action="Shifted",
                count=item["pixels"],
                ssim_mean=item["ssim"],
                before=item["before"],
                after=item["after"],
                repeated=item["repeated_patch"],
                evidence=evidence,
                kind=kind,
                shift=shift,
            )
            item["reason_code"] = correlated["reason_code"]
            item["methods"] = correlated["methods"]
            item["explanation"] = correlated["explanation"]

    ssim_global = round(float(sim.mean()), 6)
    sim_u8 = np.clip(sim * 255.0, 0, 255).astype(np.uint8)
    if int(np.ptp(sim_u8)) > 0:
        otsu_raw, otsu_mask = cv2.threshold(
            sim_u8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        otsu_cutoff: float | None = round(float(1.0 - otsu_raw / 255.0), 4)
        otsu_diff_ratio: float | None = round(
            float(cv2.countNonZero(otsu_mask)) / float(otsu_mask.size), 5
        )
    else:
        otsu_mask = np.zeros_like(sim_u8)
        otsu_cutoff = None
        otsu_diff_ratio = 0.0

    recompressed_or_shifted = (
        not match.exact
        and not changes
        and (ssim_global >= 0.985 or (abs(offset) >= 1 and ssim_global >= 0.96))
    )
    status = "PASS" if match.exact else "FAIL" if changes and not advisory else "UNCERTAIN"
    if status == "PASS":
        explanation = "Every decoded pixel matches the enrolled original."
    elif widespread:
        explanation = "Differences span much of the card. Registration or capture changes can cause this pattern, so individual fields were not labeled."
    elif advisory and changes:
        explanation = f"{len(changes)} visual regions to compare with the dataset reference."
    elif status == "FAIL":
        explanation = (
            f"{len(changes)} localized difference{'s' if len(changes) != 1 else ''} "
            f"detected against the enrolled original"
            + (" (resized alignment)." if resized else ".")
        )
    elif recompressed_or_shifted:
        explanation = (
            f"No localized edits detected against the enrolled original (SSIM {ssim_global:.4f}). "
            f"Differences are consistent with uniform recompression, resizing, or a brightness shift ({offset:+d}). "
            "Manual review is required because the decoded pixels differ."
        )
    else:
        explanation = "The image differs, but no coherent edit was isolated."
    result = dict(
        mode="local_original",
        advisory=advisory,
        widespread_differences=bool(widespread),
        match_mode=match_mode,
        recompressed_or_shifted=recompressed_or_shifted,
        status=status,
        exact=match.exact,
        alignment_confidence=round(match.agreement, 4),
        rotation=match.rotation * 90,
        width=w,
        height=h,
        brightness_shift=offset,
        ssim=ssim_global,
        ssim_frame=f"{small_a.shape[1]} × {small_a.shape[0]} px",
        ssim_window="11 × 11 Gaussian window (σ 1.5)",
        regional_min_ssim_limit=min_sim_ceil,
        changed_pixel_floor=round(min_pixels),
        otsu_cutoff=otsu_cutoff,
        otsu_diff_ratio=otsu_diff_ratio,
        changes=changes,
        regions=[c["box"] for c in changes],
        explanation=explanation,
    )
    views = {}
    if preview:
        # Limit full-resolution originals and crops to the one-time live preview.
        left, right = resize(image), resize(ref)
        heat = cv2.applyColorMap(
            np.clip((1 - sim) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
        small_accepted = resize(accepted * 255)
        diff_mask = left.copy()
        red_layer = np.zeros_like(left)
        red_layer[:, :] = (65, 65, 255)
        mask_bool = small_accepted > 40
        if np.any(mask_bool):
            diff_mask[mask_bool] = cv2.addWeighted(
                left[mask_bool], 0.45, red_layer[mask_bool], 0.55, 0
            )
        # PDF Section A views: contours on upload (Fig. 4), boxes on original (Fig. 3),
        # dark-edit difference map (Fig. 5), and Otsu white threshold mask (Fig. 6).
        contour_img = left.copy()
        accepted_cnts = cv2.findContours(
            (small_accepted > 40).astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]
        if accepted_cnts:
            cv2.drawContours(contour_img, accepted_cnts, -1, (0, 220, 255), 2)
        boxes = left.copy()
        ref_boxes = right.copy()
        for idx, item in enumerate(changes, 1):
            lx, ty, rx, by = [round(v * scale) for v in item["box"]]
            roi = boxes[ty:by, lx:rx]
            if roi.size:
                tint = np.full_like(roi, (65, 65, 255))
                boxes[ty:by, lx:rx] = cv2.addWeighted(roi, 0.74, tint, 0.26, 0)
            _draw_dashed_rect(boxes, (lx, ty), (rx, by), (67, 67, 255), thickness=2)
            _draw_dashed_rect(ref_boxes, (lx, ty), (rx, by), (255, 196, 56), thickness=2)
            tag = f"#{idx}"
            tw = 10 * len(tag) + 10
            by_tag = max(18, ty)
            cv2.rectangle(boxes, (lx, by_tag - 18), (min(boxes.shape[1], lx + tw), by_tag), (43, 20, 173), -1)
            cv2.rectangle(ref_boxes, (lx, by_tag - 18), (min(ref_boxes.shape[1], lx + tw), by_tag), (18, 92, 138), -1)
            cv2.putText(
                boxes,
                tag,
                (lx + 4, by_tag - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                ref_boxes,
                tag,
                (lx + 4, by_tag - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        views = dict(
            reference=right,
            aligned=left,
            comparison=np.hstack([left, right]),
            heatmap=heat,
            binary=small_accepted,
            diff_mask=diff_mask,
            similarity=sim_u8,
            diff_black=sim_u8,
            threshold_otsu=otsu_mask,
            contours=contour_img,
            reference_boxes=ref_boxes,
            boxes=boxes,
        )
    return result, views
