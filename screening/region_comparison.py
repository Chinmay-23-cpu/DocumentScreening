"""Per-region forensic metrics, field localization, and evidence correlation."""

from __future__ import annotations

import cv2
import numpy as np

LABELS = {
    "name": "Name",
    "dob": "Date of birth",
    "gender": "Gender",
    "portrait": "Photograph",
    "last4": "Aadhaar number",
    "qr": "QR code",
    "address": "Address",
    "header": "Header",
    "emblem": "Emblem",
    "logo": "Logo",
    "footer": "Footer",
    "issue": "Issue date",
    "signature": "Signature",
    "parent_name": "Parent name",
    "pan": "PAN number",
    "details": "Personal details",
    "print": "Printed area",
}

_OCR_TO_REGION_KEY = {
    "pan_number": "pan",
    "aadhaar_number": "last4",
    "year_of_birth": "dob",
}


def field_at(kind: str, box: list[int], w: int, h: int, ocr: dict) -> str:
    """Map a pixel bounding box to the most likely document field label."""
    l, t, r, b = box
    x, y = (l + r) / (2 * w), (t + b) / (2 * h)
    bh_rel = (b - t) / h
    if kind == "pan":
        # Central Ashoka emblem / department logo sits at top-center on Indian PAN cards.
        if 0.38 <= x <= 0.62 and y < 0.34:
            return "emblem"
        if y < 0.20:
            return "header"
        if x > 0.67 and y < 0.85:
            return "qr"
        if x > 0.84 and y >= 0.85:
            return "qr"
        if x < 0.26 and y < 0.56:
            return "portrait"
        if 0.28 <= x <= 0.72 and y > 0.78:
            return "signature"
        default = (
            "dob"
            if y > 0.81
            else "parent_name"
            if y > 0.68
            else "name"
            if y > 0.52
            else "pan"
            if 0.28 <= x <= 0.67 and 0.34 <= y <= 0.52
            else "print"
        )
    else:
        if y < 0.18:
            if x < 0.20:
                return "emblem"
            if kind == "aadhaar_back" and x > 0.80:
                return "logo"
            return "header"
        if y > 0.92:
            return "footer"
        if y > 0.76:
            return "last4"
        if kind == "aadhaar_back":
            return "qr" if x > 0.60 else "address"
        if x < 0.07:
            return "issue"
        if x < 0.31:
            return "portrait"
        if bh_rel > 0.11:
            return "details"
        default = (
            "name"
            if y < 0.35
            else "dob"
            if y < 0.42
            else "gender"
            if y < 0.49
            else "details"
        )

    expected_side = "back" if kind == "aadhaar_back" else "front"
    for raw_key, field in ocr.get("fields", {}).items():
        region = field.get("region")
        key = _OCR_TO_REGION_KEY.get(raw_key, raw_key)
        if key not in LABELS or not region or field.get("side", "front") != expected_side:
            continue
        left, top, right, bottom = region
        if left <= x * w <= right and top <= y * h <= bottom:
            # Guard against a misread OCR field box hijacking a clear adjacent text band
            # on Aadhaar front (e.g., DOB line OCR-tagged as gender when DOB is unreadable).
            if kind == "aadhaar_front" and default == "dob" and key == "gender":
                continue
            if kind == "aadhaar_front" and default == "gender" and key == "dob":
                continue
            if kind == "pan" and default == "emblem" and key in {"print", "signature"}:
                continue
            return key
    return default


def region_metrics(frame: np.ndarray, region: tuple[slice, slice]) -> dict[str, float | int]:
    """Measure edge density, approximate stroke width, local noise, and brightness stats."""
    roi = frame[region]
    if not roi.size:
        return {"edges": 0, "stroke_px": 0.0, "noise": 0.0, "mean": 0.0, "std": 0.0}
    ink = (roi < cv2.blur(roi, (15, 15)).astype(np.int16) - 20).astype(np.uint8)
    edges = cv2.Canny(roi, 50, 120)
    strokes = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return {
        "edges": int(cv2.countNonZero(edges)),
        "stroke_px": round(float(cv2.mean(strokes, mask=ink)[0]) * 2, 2),
        "noise": round(float(cv2.absdiff(roi, cv2.medianBlur(roi, 3)).mean()), 2),
        "mean": round(float(roi.mean()), 1),
        "std": round(float(roi.std()), 1),
    }


def repeated_patch(image: np.ndarray, original: np.ndarray, box: list[int]) -> bool:
    """Report a copy-move cue only for a newly duplicated textured patch."""
    x, y, r, b = box
    if min(r - x, b - y) < 18:
        return False
    patch = image[y:b, x:r]
    if not patch.size or float(patch.std()) < 20:
        return False
    # Exclude thin card-border rims so blanked/inpainted strips do not trigger copy-move.
    inner = patch[2:-2, 2:-2] if min(patch.shape[:2]) >= 22 else patch
    if float(inner.std()) < 16:
        return False
    if cv2.countNonZero(cv2.Canny(inner, 50, 120)) < 12:
        return False
    if float(cv2.absdiff(inner, cv2.medianBlur(inner, 3)).mean()) < 1.0:
        return False
    response = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
    response[max(0, 2 * y - b) : b, max(0, 2 * x - r) : r] = 0
    _, best, _, (u, v) = cv2.minMaxLoc(response)
    if best < 0.97:
        return False
    previous = original[v : v + b - y, u : u + r - x]
    if previous.shape != original[y:b, x:r].shape:
        return False
    return (
        float(cv2.matchTemplate(previous, original[y:b, x:r], cv2.TM_CCOEFF_NORMED)[0, 0])
        < 0.80
    )


def detect_in_place_shift(
    box: list[int], image: np.ndarray, original: np.ndarray
) -> dict[str, int | float] | None:
    """Detect whether an altered region contains the original element translated in-place."""
    left, top, right, bottom = box
    h, w = image.shape[:2]
    roi_a = image[top:bottom, left:right]
    roi_b = original[top:bottom, left:right]
    if roi_a.size == 0 or roi_b.size == 0 or min(roi_b.shape[:2]) < 16:
        return None
    edge_b = cv2.Canny(roi_b, 50, 120)
    edge_a = cv2.Canny(roi_a, 50, 120)
    gone = (edge_b > 0) & (cv2.dilate(edge_a, np.ones((3, 3), np.uint8)) == 0)
    if int(gone.sum()) < 30:
        return None
    row_c = gone.sum(axis=1)
    col_c = gone.sum(axis=0)
    ys = np.where(row_c >= max(1, row_c.max() * 0.05))[0]
    xs = np.where(col_c >= max(1, col_c.max() * 0.05))[0]
    if not ys.size or not xs.size:
        return None
    tx1 = max(0, int(xs.min()) - 2)
    tx2 = min(right - left, int(xs.max()) + 3)
    ty1 = max(0, int(ys.min()) - 2)
    ty2 = min(bottom - top, int(ys.max()) + 3)
    tmpl = roi_b[ty1:ty2, tx1:tx2]
    if min(tmpl.shape[:2]) < 10 or float(tmpl.std()) < 16:
        return None
    pad = max(16, int(max(tmpl.shape[:2]) * 0.35))
    sx1, sy1 = max(0, left - pad), max(0, top - pad)
    sx2, sy2 = min(w, right + pad), min(h, bottom + pad)
    search = image[sy1:sy2, sx1:sx2]
    if search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
        return None
    res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, (mx, my) = cv2.minMaxLoc(res)
    ux = left + tx1 - sx1
    uy = top + ty1 - sy1
    if not (0 <= uy < res.shape[0] and 0 <= ux < res.shape[1]):
        return None
    unshifted = float(res[uy, ux])
    dx, dy = int(mx - ux), int(my - uy)
    if best < 0.88 or (best - unshifted) < 0.15 or float(np.hypot(dx, dy)) < 3.0:
        return None
    # Verify the shifted target actually contains new edges rather than matching blank space.
    tgt = image[sy1 + my : sy1 + my + tmpl.shape[0], sx1 + mx : sx1 + mx + tmpl.shape[1]]
    if tgt.shape != tmpl.shape or cv2.countNonZero(cv2.Canny(tgt, 50, 120)) < 15:
        return None
    return {"dx": dx, "dy": dy, "match": round(float(best), 4)}


def detect_displaced_pairs(
    changes: list[dict], image: np.ndarray, original: np.ndarray, scale: float
) -> None:
    """Annotate pairs where an element removed/altered at one spot appears at another."""
    for r_idx, src in enumerate(changes):
        if src.get("moved_to") is not None or src.get("moved_from") is not None:
            continue
        if int(src.get("before", {}).get("edges", 0)) < 20:
            continue
        sx1, sy1, sx2, sy2 = [round(v * scale) for v in src["box"]]
        if min(sx2 - sx1, sy2 - sy1) < 16:
            continue
        template = original[sy1:sy2, sx1:sx2]
        if not template.size or float(template.std()) < 16:
            continue
        min_score = 0.82 if src.get("action") == "Removed" else 0.88
        for a_idx, dst in enumerate(changes):
            if a_idx == r_idx or dst.get("moved_from") is not None or dst.get("moved_to") is not None:
                continue
            dx1, dy1, dx2, dy2 = [round(v * scale) for v in dst["box"]]
            need_y = max(0, template.shape[0] - (dy2 - dy1))
            need_x = max(0, template.shape[1] - (dx2 - dx1))
            if need_y > max(24, round(template.shape[0] * 0.25)) or need_x > max(24, round(template.shape[1] * 0.25)):
                continue
            pad_y = max(6, round(6 * scale)) + need_y
            pad_x = max(6, round(6 * scale)) + need_x
            y0, y1 = max(0, dy1 - pad_y), min(image.shape[0], dy2 + pad_y)
            x0, x1 = max(0, dx1 - pad_x), min(image.shape[1], dx2 + pad_x)
            search = image[y0:y1, x0:x1]
            if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
                continue
            score = float(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED).max())
            if score < min_score:
                continue
            prev_search = original[y0:y1, x0:x1]
            prev_score = float(cv2.matchTemplate(prev_search, template, cv2.TM_CCOEFF_NORMED).max())
            if src.get("action") != "Removed" and prev_score >= 0.72:
                continue
            src["action"] = "Moved"
            src["moved_to"] = a_idx + 1
            dst["action"] = "Relocated element"
            dst["moved_from"] = r_idx + 1
            # Inherit the semantic identity of the displaced element (e.g., emblem/logo).
            if dst["key"] in {"print", "signature"} and src["key"] in {
                "emblem",
                "logo",
                "qr",
                "header",
            }:
                dst["key"] = src["key"]
                dst["label"] = LABELS[src["key"]]
            dst["explanation"] = (
                f"{dst['label']} moved from region #{r_idx + 1} "
                f"(template match {score:.2f}) relative to the local original."
            )
            src["explanation"] = (
                f"{src['label']} removed from its original position and relocated to region #{a_idx + 1}."
            )
            break


_QR_COMPARISON_LABELS = {
    "name": "name",
    "name_other": "name",
    "dob": "date of birth",
    "dob_or_doi": "date of birth",
    "dob_other": "date of birth",
    "gender": "gender",
    "gender_other": "gender",
    "last4": "Aadhaar ending",
    "last4_other": "Aadhaar ending",
    "pincode": "postal PIN",
    "pan": "PAN number",
    "parent_name": "parent name",
}


def correlate_region_evidence(
    *,
    key: str,
    action: str,
    count: int,
    ssim_mean: float,
    before: dict[str, float | int],
    after: dict[str, float | int],
    repeated: bool,
    evidence: dict,
    kind: str,
    shift: dict[str, int | float] | None = None,
    ref_portrait_match: dict | None = None,
    qr_ref_portrait_match: dict | None = None,
) -> dict:
    """Combine pixel, structural, edge, stroke, noise, OCR/QR, and portrait cues."""
    from .discard_reasons import reason_code_for_change

    side = "back" if kind == "aadhaar_back" else "front"
    edge_delta = int(after["edges"]) - int(before["edges"])
    stroke_delta = round(float(after["stroke_px"]) - float(before["stroke_px"]), 2)
    noise_delta = round(float(after["noise"]) - float(before["noise"]), 2)

    methods = ["Full-document SSIM", "Regional SSIM", "Pixel difference"]
    if shift is not None:
        methods.append("Displacement analysis")
    if abs(edge_delta) >= 20 or action == "Removed":
        methods.append("Edge analysis")
    if abs(stroke_delta) >= 0.35 and int(after["edges"]) > 10 and int(before["edges"]) > 10:
        methods.append("Font/stroke analysis")
    if abs(noise_delta) >= 1.5:
        methods.append("Local noise analysis")
    if repeated:
        methods.append("Copy-move analysis")

    qr = evidence.get("qr") or {}
    comparisons = qr.get("comparisons") or {}
    qr_decoded = bool(qr.get("decoded"))
    if key == "qr":
        mismatched_keys = [k for k, v in comparisons.items() if v == "MISMATCH"]
        qr_mismatch = qr_decoded and bool(mismatched_keys)
    else:
        qr_key_candidates = {
            "name": ("name", "name_other"),
            "dob": ("dob", "dob_or_doi", "dob_other"),
            "gender": ("gender", "gender_other"),
            "last4": ("last4", "last4_other"),
            "pan": ("pan",),
            "parent_name": ("parent_name",),
            "address": ("pincode",),
        }.get(key, ())
        mismatched_keys = [k for k in qr_key_candidates if comparisons.get(k) == "MISMATCH"]
        qr_mismatch = qr_decoded and bool(mismatched_keys)
    if qr_mismatch:
        methods.append("OCR & QR consistency")

    face = evidence.get("face") or {}
    face_status = face.get("status")
    face_score = face.get("combined")
    ref_face = ref_portrait_match or face.get("original_face_match") or {}
    qr_ref_face = qr_ref_portrait_match or face.get("qr_original_face_match") or {}
    ref_face_mismatch = (
        key == "portrait" and ref_face.get("status") == "DIFFERENT_PERSON_LIKELY"
    )
    qr_ref_face_mismatch = (
        key == "qr" and qr_ref_face.get("status") == "DIFFERENT_PERSON_LIKELY"
    )
    face_mismatch = (
        (key in {"portrait", "qr"} and face_status == "DIFFERENT_PERSON_LIKELY")
        or ref_face_mismatch
        or qr_ref_face_mismatch
    )
    face_low_uncertain = (
        key in {"portrait", "qr"}
        and face_status == "UNCERTAIN"
        and face_score is not None
        and float(face_score) < 0.30
    )
    if key == "portrait" and (face_score is not None or ref_face.get("combined") is not None):
        methods.append("Portrait comparison")
    elif key == "qr" and (
        face_mismatch or face_low_uncertain or qr_ref_face.get("combined") is not None
    ):
        methods.append("Portrait comparison")

    label = LABELS[key]
    parts: list[str] = []
    if key == "qr" and qr_mismatch:
        mismatch_labels = list(
            dict.fromkeys(_QR_COMPARISON_LABELS.get(k, k) for k in mismatched_keys)
        )
        listed = (
            " and ".join([", ".join(mismatch_labels[:-1]), mismatch_labels[-1]])
            if len(mismatch_labels) > 1
            else mismatch_labels[0]
        )
        parts.append(
            f"Swapped or altered QR code: decoded QR disagrees with printed {listed} and differs from the local original."
        )
        if face_status == "DIFFERENT_PERSON_LIKELY" and face_score is not None:
            parts.append(
                f"Embedded QR portrait also differs from the card photograph (cosine {face_score:.3f})."
            )
        elif face_low_uncertain and face_score is not None:
            parts.append(
                f"Embedded QR portrait shows low similarity to the card photograph (cosine {face_score:.3f}; review manually)."
            )
        if qr_ref_face_mismatch and qr_ref_face.get("combined") is not None:
            parts.append(
                f"Embedded QR portrait also differs from the enrolled original QR portrait (cosine {float(qr_ref_face['combined']):.3f})."
            )
    elif key == "qr" and qr_ref_face_mismatch and qr_ref_face.get("combined") is not None:
        parts.append(
            f"QR code altered and its embedded portrait differs from the enrolled original QR portrait (cosine {float(qr_ref_face['combined']):.3f})."
        )
    elif qr_mismatch:
        parts.append(
            f"Printed {label.lower()} differs from the decoded QR and local original."
        )
    elif key == "portrait" and face_status == "DIFFERENT_PERSON_LIKELY" and face_score is not None:
        parts.append(
            f"Photograph differs from the local original and QR portrait comparison (cosine {face_score:.3f})."
        )
        if ref_face_mismatch and ref_face.get("combined") is not None:
            parts.append(
                f"Uploaded portrait also differs from the enrolled original portrait (cosine {float(ref_face['combined']):.3f})."
            )
    elif key == "portrait" and ref_face_mismatch and ref_face.get("combined") is not None:
        parts.append(
            f"Photograph differs from the enrolled original portrait (cosine {float(ref_face['combined']):.3f})."
        )
    elif key == "portrait" and face_low_uncertain and face_score is not None:
        parts.append(
            f"Photograph differs from the local original and shows low similarity to the QR portrait (cosine {face_score:.3f}; reduced portrait quality — manual review required)."
        )
    elif action == "Shifted" and shift is not None:
        parts.append(
            f"{label} shifted by ({shift['dx']:+d}, {shift['dy']:+d}) px (template match {shift['match']:.2f}) relative to the local original."
        )
    elif action == "Removed":
        parts.append(f"{label} missing or removed compared to the local original.")
    else:
        parts.append(f"{label} altered relative to the local original.")

    parts.append(f"{count:,} pixels differ above threshold (SSIM {ssim_mean:.3f}).")
    if abs(stroke_delta) >= 0.45 and int(after["edges"]) > 10 and int(before["edges"]) > 10:
        parts.append(f"Stroke thickness shifted ({before['stroke_px']} → {after['stroke_px']} px).")
    if abs(noise_delta) >= 2.0:
        parts.append(f"Local texture noise changed ({before['noise']} → {after['noise']}).")
    if repeated:
        parts.append("A similar textured patch also appears elsewhere on this image.")

    high_fields = {"portrait", "dob", "name", "pan", "last4", "qr", "parent_name", "signature", "address", "gender"}
    if qr_mismatch or face_mismatch or (key in high_fields and ssim_mean < 0.72) or count >= 1500:
        severity = "high"
    elif ssim_mean < 0.85 or count >= 250:
        severity = "medium"
    else:
        severity = "low"

    reason_code = reason_code_for_change(
        action=action,
        repeated=repeated,
        qr_mismatch=qr_mismatch,
        face_mismatch=face_mismatch,
        key=key,
    )

    return {
        "reason_code": reason_code,
        "severity": severity,
        "methods": methods,
        "edge_delta": edge_delta,
        "stroke_delta": stroke_delta,
        "noise_delta": noise_delta,
        "ocr_qr_conflict": qr_mismatch,
        "portrait_conflict": face_mismatch,
        "side": side,
        "explanation": " ".join(parts),
    }
