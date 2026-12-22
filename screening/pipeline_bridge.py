"""Connects the main screening app to ocr_module (Step 1: OCR) followed by SSIM (Step 2)."""

from __future__ import annotations

import base64
import os
import secrets
import hmac
import re
from . import transport
from .assessment import assess, collect
from .layout_views import inspect_layout
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from . import layers, samples, reference_matcher, tamper_detection
from .ssim_preprocessing import (
    ALLOWED_EXTENSIONS as _PREPROC_EXTENSIONS,
    ALLOWED_FORMATS as _PREPROC_FORMATS,
    FORMAT_META as _PREPROC_FORMAT_META,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT_DIR / ".local" / "ssim"
OCR_VENV_PYTHON = transport.PYTHON
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


ALLOWED_EXTENSIONS = set(_PREPROC_EXTENSIONS)
_EXT_TO_MIME = {ext: mime for ext, mime in _PREPROC_FORMAT_META.values()}
_EXT_TO_MIME.update({".jpeg": "image/jpeg", ".jfif": "image/jpeg"})
ALLOWED_DOC_TYPES = {"aadhaar", "pan"}
LAYER_PREVIEW_MAX_SIDE = 720


def _sniff_image_format(raw: bytes) -> str | None:
    from io import BytesIO
    from PIL import Image

    try:
        with Image.open(BytesIO(raw), formats=_PREPROC_FORMATS) as im:
            meta = _PREPROC_FORMAT_META.get(im.format or "")
            return meta[0] if meta else None
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        return None


def _mime_for_ext(ext: str) -> str:
    return _EXT_TO_MIME.get(ext.lower(), "application/octet-stream")


def validate_pair(front, front_name, back, back_name, kind):
    if kind not in ALLOWED_DOC_TYPES:
        raise ValueError("Choose Aadhaar or PAN.")
    if kind == "aadhaar" and not back:
        raise ValueError("Aadhaar requires two images.")
    if kind == "pan" and back is not None:
        raise ValueError("PAN requires only one image.")
    images = [transport.validate(front, front_name)[0]]
    if back is not None:
        images.append(transport.validate(back, back_name)[0])
        if np.array_equal(*images):
            raise ValueError("Duplicate images. Choose different document sides.")
    return images


def _encode_png_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode SSIM image preview.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _resize_for_preview(
    image: np.ndarray, max_side: int = LAYER_PREVIEW_MAX_SIDE
) -> np.ndarray:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side or longest == 0:
        return image
    scale = max_side / float(longest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _encode_jpeg_data_url(image: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return _encode_png_data_url(image)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


BLUR_LAPLACIAN_THRESHOLD = 45.0
MIN_MEAN_BRIGHTNESS = 20.0
MAX_MEAN_BRIGHTNESS = 250.0
MIN_CONTRAST_STD = 10.0
MIN_LONG_SIDE = 200
MIN_SHORT_SIDE = 120
GLARE_WARN_FRACTION = 0.88


def assess_image_clarity(
    image_bgr: np.ndarray,
    label: str = "front",
    threshold: float = BLUR_LAPLACIAN_THRESHOLD,
) -> dict[str, Any]:
    """Measure image sharpness via Laplacian variance to flag blurry uploads."""
    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )
    # Normalize extreme resolutions so sharpness scores remain comparable.
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > 1200:
        scale = 1200.0 / float(longest)
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blurry = lap_var < threshold
    return {
        "label": label,
        "laplacian_var": round(lap_var, 2),
        "threshold": float(threshold),
        "is_blurry": bool(is_blurry),
        "status": "BLURRY" if is_blurry else "SHARP",
        "message": (
            f"The {label} photo appears blurry (sharpness {lap_var:.1f}, minimum {threshold:.0f}). "
            "Please upload another clear, well-focused photo."
            if is_blurry
            else f"The {label} photo is clear (sharpness {lap_var:.1f})."
        ),
    }


def assess_image_prerequisites(
    image_bgr: np.ndarray,
    label: str = "front",
    threshold: float = BLUR_LAPLACIAN_THRESHOLD,
) -> dict[str, Any]:
    """Run fast upload prerequisites: blur, resolution, exposure, contrast, and glare."""
    clarity = assess_image_clarity(image_bgr, label, threshold)
    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )
    h, w = gray.shape[:2]
    mean_val = float(gray.mean())
    std_val = float(gray.std())
    glare_frac = float((gray >= 253).mean())
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    if clarity["is_blurry"]:
        issues.append({"code": "BLURRY", "message": clarity["message"]})
    if max(w, h) < MIN_LONG_SIDE or min(w, h) < MIN_SHORT_SIDE:
        issues.append(
            {
                "code": "TOO_SMALL",
                "message": (
                    f"The {label} image resolution ({w} × {h}) is too low for reliable OCR. "
                    "Please upload a clearer, higher-resolution photo."
                ),
            }
        )
    if mean_val < MIN_MEAN_BRIGHTNESS:
        issues.append(
            {
                "code": "TOO_DARK",
                "message": (
                    f"The {label} photo is too dark (brightness {mean_val:.0f}/255). "
                    "Please upload a well-lit, clear photo."
                ),
            }
        )
    elif mean_val > MAX_MEAN_BRIGHTNESS:
        issues.append(
            {
                "code": "OVEREXPOSED",
                "message": (
                    f"The {label} photo is overexposed or blank (brightness {mean_val:.0f}/255). "
                    "Please upload a clear photo without flash washout."
                ),
            }
        )
    if std_val < MIN_CONTRAST_STD and not clarity["is_blurry"]:
        issues.append(
            {
                "code": "LOW_CONTRAST",
                "message": (
                    f"The {label} photo has very low contrast (spread {std_val:.1f}). "
                    "Please upload a clear photo showing readable text."
                ),
            }
        )
    if glare_frac > GLARE_WARN_FRACTION and not issues:
        warnings.append(
            {
                "code": "POSSIBLE_GLARE",
                "message": (
                    f"The {label} photo has large bright white areas ({glare_frac * 100:.0f}% clipped). "
                    "Check that text is not washed out by glare."
                ),
            }
        )
    status = (
        "BLURRY"
        if clarity["is_blurry"]
        else "FAILED"
        if issues
        else "WARNING"
        if warnings
        else "PASS"
    )
    message = (
        issues[0]["message"]
        if issues
        else warnings[0]["message"]
        if warnings
        else clarity["message"]
    )
    return {
        **clarity,
        "width": w,
        "height": h,
        "resolution": f"{w} × {h}",
        "brightness": round(mean_val, 1),
        "contrast": round(std_val, 1),
        "glare_fraction": round(glare_frac, 3),
        "passed": not issues,
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "message": message,
    }


def run_precheck(
    front_bytes: bytes | None,
    front_name: str | None,
    back_bytes: bytes | None = None,
    back_name: str | None = None,
    doc_type: str = "pan",
) -> dict[str, Any]:
    """Validate uploaded images against fast prerequisites before OCR begins."""
    if doc_type not in ALLOWED_DOC_TYPES:
        raise ValueError("Choose Aadhaar or PAN.")
    if not front_bytes and not back_bytes:
        raise ValueError("Attach at least one image to check.")
    checks: list[dict[str, Any]] = []
    decoded: dict[str, np.ndarray] = {}
    slots = (
        [("front", front_bytes, front_name)]
        if doc_type == "pan"
        else [("front", front_bytes, front_name), ("back", back_bytes, back_name)]
    )
    for side, raw, name in slots:
        if not raw:
            continue
        try:
            image, _ext = transport.validate(raw, name)
        except ValueError as exc:
            checks.append(
                {
                    "label": side,
                    "passed": False,
                    "status": "INVALID",
                    "is_blurry": False,
                    "issues": [{"code": "INVALID_IMAGE", "message": str(exc)}],
                    "warnings": [],
                    "message": str(exc),
                }
            )
            continue
        decoded[side] = image
        checks.append(assess_image_prerequisites(image, side))
    duplicate = (
        doc_type == "aadhaar"
        and "front" in decoded
        and "back" in decoded
        and bool(np.array_equal(decoded["front"], decoded["back"]))
    )
    failed = [item for item in checks if not item["passed"]]
    blocked = bool(failed)
    if duplicate and not blocked:
        message = "Duplicate images. Choose different document sides."
    elif blocked:
        message = failed[0]["message"]
    else:
        warns = [w["message"] for item in checks for w in item["warnings"]]
        message = warns[0] if warns else "Image prerequisites passed."
    return {
        "ok": not blocked and not duplicate,
        "blocked": blocked,
        "duplicate": duplicate,
        "checks": checks,
        "message": message,
    }


def _build_blur_summary(
    front_bgr: np.ndarray,
    back_bgr: np.ndarray | None,
) -> dict[str, Any]:
    checks = [assess_image_clarity(front_bgr, "front")]
    if back_bgr is not None:
        checks.append(assess_image_clarity(back_bgr, "back"))
    blurry = [c for c in checks if c["is_blurry"]]
    if blurry:
        labels = " and ".join(c["label"] for c in blurry)
        message = (
            f"The uploaded {labels} photo is too blurry for reliable OCR verification. "
            "Please upload another clear, well-focused photo."
        )
    else:
        message = "All uploaded photos passed the clarity check."
    return {
        "is_blurry": bool(blurry),
        "prompt_reupload": bool(blurry),
        "threshold": float(BLUR_LAPLACIAN_THRESHOLD),
        "images": checks,
        "message": message,
    }


def build_processing_layers(
    front_bgr: np.ndarray,
    back_bgr: np.ndarray | None = None,
    *,
    ocr_result: dict[str, Any] | None = None,
    ssim_result: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build ordered, inspectable processing layer previews for the right-hand inspector."""
    result: list[dict[str, str]] = []

    front_prev = _resize_for_preview(front_bgr)
    result.append(
        {
            "id": "original_front",
            "stage": "ocr",
            "label": "Original Front",
            "description": "The submitted front-side document image before any preprocessing.",
            "src": _encode_jpeg_data_url(front_prev),
        }
    )

    if back_bgr is not None:
        back_prev = _resize_for_preview(back_bgr)
        result.append(
            {
                "id": "original_back",
                "stage": "ocr",
                "label": "Original Back",
                "description": "The submitted back-side image used for QR code decoding and address OCR.",
                "src": _encode_jpeg_data_url(back_prev),
            }
        )

    gray = cv2.cvtColor(front_prev, cv2.COLOR_BGR2GRAY)

    # Sharpness / Blur heatmap from absolute Laplacian response.
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    lap_norm = np.clip(
        lap * (255.0 / max(1.0, float(np.percentile(lap, 98)))), 0, 255
    ).astype(np.uint8)
    blur_heat = cv2.applyColorMap(lap_norm, cv2.COLORMAP_INFERNO)
    result.append(
        {
            "id": "blur_map",
            "stage": "ocr",
            "label": "Sharpness / Blur Map",
            "description": "Laplacian edge-energy map. Bright/warm strokes indicate sharp focus; dark/flat regions indicate blur.",
            "src": _encode_jpeg_data_url(blur_heat, quality=84),
        }
    )

    result.append(
        {
            "id": "grayscale",
            "stage": "ocr",
            "label": "Grayscale",
            "description": "Single-channel luminance image used as the baseline input for OCR preprocessing.",
            "src": _encode_png_data_url(gray),
        }
    )

    denoised = cv2.fastNlMeansDenoising(
        gray, None, h=7.0, templateWindowSize=7, searchWindowSize=21
    )
    result.append(
        {
            "id": "denoised",
            "stage": "ocr",
            "label": "Denoised",
            "description": "Non-local means denoising preserving thin printed character strokes.",
            "src": _encode_png_data_url(denoised),
        }
    )

    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 11
    )
    result.append(
        {
            "id": "threshold",
            "stage": "ocr",
            "label": "Adaptive Threshold",
            "description": "High-contrast binary text separation highlighting foreground ink against card background.",
            "src": _encode_png_data_url(thresh),
        }
    )

    edges = cv2.Canny(denoised, 60, 160)
    result.append(
        {
            "id": "edges",
            "stage": "ocr",
            "label": "Edge Detection",
            "description": "Canny edge contours tracing card boundaries, text lines, and photo regions.",
            "src": _encode_png_data_url(edges),
        }
    )

    return result


def _call_ocr_http(front_bytes, front_name, back_bytes, back_name, doc_type=None):
    base = os.getenv("OCR_MODULE_URL", "http://127.0.0.1:8001")
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", base):
        raise RuntimeError("OCR requires a loopback address.")
    key = transport.worker_key()
    challenge = secrets.token_hex(32)
    with httpx.Client(timeout=125, trust_env=False, follow_redirects=False) as client:
        info = client.get(
            base + "/health", params={"challenge": challenge}, timeout=3
        ).json()
        if not hmac.compare_digest(
            info.get("proof", ""), hmac.digest(key, challenge.encode(), "sha256").hex()
        ):
            raise RuntimeError("OCR service authentication failed.")

        def part(raw):
            ext = _sniff_image_format(raw)
            return ("image" + ext, raw, _mime_for_ext(ext))

        pan = doc_type == "pan"
        files = (
            {"file": part(front_bytes)}
            if pan
            else {"front": part(front_bytes), "back": part(back_bytes)}
        )
        response = client.post(
            base + ("/api/extract" if pan else "/api/aadhaar/verify"),
            headers={
                "Authorization": "Bearer " + key.decode(),
                "Accept": "application/vnd.forgecatch.review+json",
            },
            files=files,
        )
        if response.status_code == 422:
            raise ValueError("Check document type and sides.")
        if response.status_code != 200:
            raise RuntimeError("Worker unavailable.")
        return response.json()


def _encode_ref_bytes(image: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".png", image)
    if ok and len(buf) <= MAX_UPLOAD_BYTES:
        return buf.tobytes()
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return buf.tobytes() if ok and len(buf) <= MAX_UPLOAD_BYTES else None


def _call_ocr_subprocess(
    front_bytes,
    front_name,
    back_bytes,
    back_name,
    doc_type=None,
    *,
    ref_front: bytes | None = None,
    ref_back: bytes | None = None,
    ref_flags: dict | None = None,
    **hooks,
):
    if doc_type == "aadhaar" and back_bytes is None:
        raise ValueError("Aadhaar requires two images.")
    return transport.run_worker(
        OCR_VENV_PYTHON,
        front_bytes,
        back_bytes,
        doc_type,
        ref_front=ref_front,
        ref_back=ref_back,
        ref_flags=ref_flags,
        **hooks,
    )


def run_ocr_stage(
    *args,
    doc_type=None,
    ref_front: bytes | None = None,
    ref_back: bytes | None = None,
    ref_flags: dict | None = None,
    **hooks,
):
    if os.getenv("OCR_MODULE_URL"):
        try:
            return _call_ocr_http(*args, doc_type=doc_type), "ocr_module_service"
        except httpx.HTTPError:
            raise RuntimeError("OCR service unavailable.") from None
    return _call_ocr_subprocess(
        *args,
        doc_type=doc_type,
        ref_front=ref_front,
        ref_back=ref_back,
        ref_flags=ref_flags,
        **hooks,
    ), "ocr_module_subprocess"


_LAYER_LABELS = {
    "reference": "Enrolled original",
    "aligned": "Aligned upload",
    "comparison": "Side-by-side comparison",
    "heatmap": "Difference heatmap",
    "binary": "Binary difference mask",
    "diff_mask": "Highlighted diff overlay",
    "similarity": "SSIM similarity map",
    "diff_black": "Difference map (dark = altered)",
    "threshold_otsu": "Otsu threshold mask (white = altered)",
    "contours": "Detected contours",
    "reference_boxes": "Original with edit boxes",
    "boxes": "Upload with edit boxes",
    "normalized": "Normalized frame",
}


def add_reference_preview(matches, values, ocr, kind, front):
    """Thumbnails travel exclusively in the live, single-use preview."""
    front_match = matches[0] if matches else None
    if front_match is not None:
        h, w = front_match.aligned.shape[:2]
        box = ocr.get("portrait_region")
        if not box or box[2] - box[0] < 12 or box[3] - box[1] < 12:
            box = (
                [int(w * 0.08), int(h * 0.22), int(w * 0.30), int(h * 0.65)]
                if kind == "aadhaar"
                else [int(w * 0.035), int(h * 0.22), int(w * 0.24), int(h * 0.54)]
            )
        l, t, r, b = box
        crop = front_match.aligned[max(t, 0) : b, max(l, 0) : r]
        if crop.size:
            portrait = values.setdefault("portrait", {"ocr": None, "qr": None})
            if not portrait.get("reference"):
                portrait["reference"] = _encode_jpeg_data_url(
                    _resize_for_preview(crop, 180)
                )
            if not portrait.get("ocr"):
                portrait["ocr"] = _encode_jpeg_data_url(
                    _resize_for_preview(front[max(t, 0) : b, max(l, 0) : r], 180)
                )
    exact_sides = set()
    if front_match is not None and front_match.exact:
        exact_sides.add("front")
    if len(matches) > 1 and matches[1] is not None and matches[1].exact:
        exact_sides.add("back")
    if exact_sides:
        fields = ocr.get("fields") or {}
        for key, pair in values.items():
            if key == "portrait" or pair.get("reference") is not None:
                continue
            field_name = {
                "pan": "pan_number",
                "dob_or_doi": "dob",
                "pincode": "address",
            }.get(key, key.removesuffix("_other"))
            side = (fields.get(field_name) or {}).get(
                "side", "back" if key == "pincode" else "front"
            )
            if side in exact_sides and pair.get("ocr") is not None:
                pair["reference"] = pair.get("ocr")


def run_ocr_then_ssim(
    front_bytes,
    front_name,
    back_bytes=None,
    back_name=None,
    doc_type=None,
    *,
    progress=None,
    checkpoint=None,
):
    begin = time.monotonic()
    hooks = dict(progress=progress, checkpoint=checkpoint) if progress else {}
    mark = progress or (lambda *_: None)
    inputs = front_bytes, front_name, back_bytes, back_name
    images = validate_pair(*inputs, doc_type)
    profiles = ["pan"] if doc_type == "pan" else ["aadhaar_front", "aadhaar_back"]
    matches = [
        reference_matcher.match(image, profile)
        for image, profile in zip(images, profiles)
    ]
    mark(2)
    blur = _build_blur_summary(images[0], images[1] if back_bytes else None)
    for q, image in zip(blur["images"], images):
        q["resolution"] = f"{image.shape[1]} × {image.shape[0]}"
    early = collect(doc_type, blur["images"], {}, [])
    mark(4, [c for c in early if c.stage in (1, 2)])
    visual = []
    for side, image in zip(["front", "back"], images):
        for layer in build_processing_layers(image):
            if not layer["id"].startswith("original") or not progress:
                visual.append(dict(layer, side=side))
    mark(6, [c for c in early if c.stage in (1, 2, 4)])

    ref_kwargs: dict[str, Any] = {}
    if progress and any(matches):
        ref_front = (
            _encode_ref_bytes(matches[0].aligned)
            if matches[0] is not None and not matches[0].exact
            else None
        )
        ref_back = (
            _encode_ref_bytes(matches[1].aligned)
            if len(matches) > 1 and matches[1] is not None and not matches[1].exact
            else None
        )
        ref_flags = {
            "front_matched": matches[0] is not None,
            "front_exact": bool(matches[0] is not None and matches[0].exact),
            "back_matched": len(matches) > 1 and matches[1] is not None,
            "back_exact": bool(len(matches) > 1 and matches[1] is not None and matches[1].exact),
        }
        ref_kwargs = {
            "ref_front": ref_front,
            "ref_back": ref_back,
            "ref_flags": ref_flags,
        }

    started = time.monotonic()
    failed = False
    try:
        ocr, source = run_ocr_stage(*inputs, doc_type=doc_type, **ref_kwargs, **hooks)
    except ValueError:
        if not progress:
            raise
        ocr, source = {"sides": {"front": "UNCONFIRMED"}}, "worker"
    except (RuntimeError, TimeoutError):
        if not progress:
            raise
        failed = OCR_VENV_PYTHON.is_file()
        ocr, source = {}, "unavailable"
    if doc_type == "pan" and ocr.get("doc_type") == "AADHAAR":
        if not progress:
            raise ValueError("Detected Aadhaar. Choose both sides.")
        ocr = {"sides": {"front": "AADHAAR"}}
    review_values = ocr.pop("review_values", {})
    if progress and any(matches):
        add_reference_preview(matches, review_values, ocr, doc_type, images[0])
    stage1 = dict(
        source=source,
        duration_ms=round(1000 * (time.monotonic() - started), 1),
        blur_check=blur,
    )
    mark(
        3,
        [
            c
            for c in collect(doc_type, blur["images"], ocr, [])
            if c.stage not in (3, 12, 13)
        ],
    )
    layouts = []
    for side, image in zip(["front", "back"], images):
        selected = matches[len(layouts)]
        if selected:
            mark(12)
            layout, views = tamper_detection.analyze(
                image, profiles[len(layouts)], selected, ocr, preview=bool(progress)
            )
        else:
            profile = "pan" if doc_type == "pan" else "aadhaar_" + side
            layout, views = inspect_layout(
                image, profile, PROFILE_DIR, progress if progress else None
            )
        layouts.append(layout)
        for key, view in views.items():
            visual.append(
                dict(
                    id=key,
                    label=_LAYER_LABELS.get(key, key.replace("_", " ").capitalize()),
                    side=side,
                    src=_encode_png_data_url(view),
                )
            )
    mark(13)
    paired = (
        matches[0].original.group == matches[1].original.group
        if len(matches) == 2 and all(matches)
        else None
    )
    assessment = assess(doc_type, blur["images"], ocr, layouts, failed, paired=paired)
    assessment.duration_ms = round((time.monotonic() - begin) * 1000)
    private = (
        {"_originals": [m.original.key if m else None for m in matches]}
        if progress and any(matches)
        else {}
    )
    return dict(
        **private,
        pipeline=["ocr", "ssim"],
        doc_type=doc_type.upper(),
        stage_1_ocr=stage1,
        stage_2_ssim=layouts[0],
        layouts=layouts,
        layers=visual,
        review_values=review_values if progress else {},
        assessment=assessment.model_dump(),
    )
