"""Connects the main screening app to ocr_module (Step 1: OCR) followed by SSIM (Step 2)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from . import layers, samples

ROOT_DIR = Path(__file__).resolve().parent.parent
REFERENCES_DIR = Path(__file__).resolve().parent / "data" / "references"
OCR_VENV_PYTHON = ROOT_DIR / ".venv-ocr" / "bin" / "python"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_DOC_TYPES = {"aadhaar", "pan"}
BLUR_LAPLACIAN_THRESHOLD = 45.0
LAYER_PREVIEW_MAX_SIDE = 720


def _sniff_image_format(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    return None


def _mime_for_ext(ext: str) -> str:
    return "image/png" if ext == ".png" else "image/jpeg"


def _decode_bgr(raw: bytes, label: str, filename: str | None = None) -> tuple[np.ndarray, str]:
    if not raw:
        raise ValueError(f"Uploaded '{label}' file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded '{label}' file exceeds 10 MiB limit.")
    suffix = Path(filename or "").suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {suffix!r} for '{label}'. Upload PNG, JPG, or JPEG."
        )
    sniffed = _sniff_image_format(raw)
    if sniffed is None:
        raise ValueError(
            f"Unsupported or unreadable image format for '{label}'. Upload PNG, JPG, or JPEG."
        )
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Unable to decode uploaded '{label}' image.")
    return image, sniffed


def _decode_data_url_bgr(data_url: str | None) -> np.ndarray | None:
    if not data_url or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def _encode_png_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode SSIM image preview.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _resize_for_preview(image: np.ndarray, max_side: int = LAYER_PREVIEW_MAX_SIDE) -> np.ndarray:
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


def assess_image_clarity(
    image_bgr: np.ndarray,
    label: str = "front",
    threshold: float = BLUR_LAPLACIAN_THRESHOLD,
) -> dict[str, Any]:
    """Measure image sharpness via Laplacian variance to flag blurry uploads."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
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
    lap_norm = np.clip(lap * (255.0 / max(1.0, float(np.percentile(lap, 98)))), 0, 255).astype(np.uint8)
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

    denoised = cv2.fastNlMeansDenoising(gray, None, h=7.0, templateWindowSize=7, searchWindowSize=21)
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

    photo_match = (ocr_result or {}).get("photo_match") or {}
    if photo_match.get("card_photo"):
        result.append(
            {
                "id": "card_photo",
                "stage": "ocr",
                "label": "Card Portrait",
                "description": "Face portrait cropped from the printed identity card for QR comparison.",
                "src": str(photo_match["card_photo"]),
            }
        )
    if photo_match.get("qr_photo"):
        result.append(
            {
                "id": "qr_photo",
                "stage": "ocr",
                "label": "QR Portrait",
                "description": "Embedded portrait extracted from the Aadhaar Secure QR payload.",
                "src": str(photo_match["qr_photo"]),
            }
        )

    if ssim_result:
        if ssim_result.get("reference_preview"):
            result.append(
                {
                    "id": "ssim_reference",
                    "stage": "ssim",
                    "label": "SSIM Clean Reference",
                    "description": "Clean layout reference used by Stage 2 SSIM.",
                    "src": str(ssim_result["reference_preview"]),
                }
            )
        if ssim_result.get("diff_preview"):
            result.append(
                {
                    "id": "ssim_diff",
                    "stage": "ssim",
                    "label": "SSIM Difference Map",
                    "description": "Stage 2 SSIM similarity map (white = matching, dark = difference).",
                    "src": str(ssim_result["diff_preview"]),
                }
            )
        if ssim_result.get("boxes_preview"):
            result.append(
                {
                    "id": "ssim_boxes",
                    "stage": "ssim",
                    "label": "SSIM Diff Boxes",
                    "description": "Stage 2 detected difference bounding boxes overlaid on the card.",
                    "src": str(ssim_result["boxes_preview"]),
                }
            )

    return result


def _call_ocr_http(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
    doc_type: str | None = None,
) -> dict[str, Any] | None:
    """Forward to the warm local ocr_module HTTP service if reachable."""
    base_url = os.getenv("OCR_MODULE_URL", "http://127.0.0.1:8001").rstrip("/")
    f_ext = _sniff_image_format(front_bytes) or ".png"
    f_label = front_name or f"front{f_ext}"
    f_mime = _mime_for_ext(f_ext)
    files: dict[str, Any] = {
        "front": (f_label, front_bytes, f_mime)
    }
    if back_bytes is not None:
        b_ext = _sniff_image_format(back_bytes) or ".png"
        b_label = back_name or f"back{b_ext}"
        files["back"] = (b_label, back_bytes, _mime_for_ext(b_ext))
    try:
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            if doc_type == "pan":
                resp = client.post(
                    f"{base_url}/api/extract",
                    files={"file": (f_label, front_bytes, f_mime)},
                )
            elif doc_type == "aadhaar" or back_bytes is not None:
                resp = client.post(f"{base_url}/api/aadhaar/verify", files=files)
            else:
                # Prefer /api/aadhaar/verify if it classifies as Aadhaar; otherwise /api/extract.
                resp = client.post(f"{base_url}/api/aadhaar/verify", files=files)
                if resp.status_code == 422:
                    resp = client.post(
                        f"{base_url}/api/extract",
                        files={"file": (f_label, front_bytes, f_mime)},
                    )
            if resp.status_code >= 400:
                raise ValueError(resp.json().get("detail", f"OCR service returned {resp.status_code}."))
            payload = resp.json()
            if doc_type == "aadhaar":
                payload.setdefault("doc_type", "AADHAAR")
            else:
                payload.setdefault("doc_type", "AADHAAR" if "match" in payload else "UNKNOWN")
            return payload
    except httpx.RequestError:
        return None


def _parse_last_json_line(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    return None


def _call_ocr_subprocess(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
    doc_type: str | None = None,
) -> dict[str, Any]:
    """Fallback executing ocr_module.bridge inside .venv-ocr when port 8001 is down."""
    if not OCR_VENV_PYTHON.is_file():
        raise RuntimeError(
            "OCR module unavailable: neither OCR_MODULE_URL (port 8001) nor .venv-ocr/bin/python is ready."
        )
    f_ext = _sniff_image_format(front_bytes) or ".png"
    b_ext = _sniff_image_format(back_bytes) if back_bytes is not None else ".png"
    with tempfile.TemporaryDirectory(prefix="forgecatch_ocr_") as tmp:
        front_path = Path(tmp) / f"front{f_ext}"
        front_path.write_bytes(front_bytes)
        cmd = [str(OCR_VENV_PYTHON), "-m", "ocr_module.bridge", "--front", str(front_path)]
        if back_bytes is not None:
            back_path = Path(tmp) / f"back{b_ext or '.png'}"
            back_path.write_bytes(back_bytes)
            cmd.extend(["--back", str(back_path)])
        if doc_type is not None:
            cmd.extend(["--doc-type", doc_type])
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    payload = _parse_last_json_line(proc.stdout)
    if proc.returncode == 2 and payload and "error" in payload:
        raise ValueError(str(payload["error"]))
    if proc.returncode != 0:
        raise RuntimeError(f"OCR bridge failed (exit {proc.returncode}): {proc.stderr[-300:].strip()}")
    if payload is not None:
        return payload
    raise RuntimeError("OCR bridge returned no JSON output.")


def run_ocr_stage(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
    doc_type: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute Stage 1 OCR via warm HTTP service, falling back to .venv-ocr subprocess."""
    http_result = _call_ocr_http(front_bytes, front_name, back_bytes, back_name, doc_type=doc_type)
    if http_result is not None:
        return http_result, "ocr_module_service"
    return (
        _call_ocr_subprocess(front_bytes, front_name, back_bytes, back_name, doc_type=doc_type),
        "ocr_module_subprocess",
    )


def _compute_reference_ssim(subject_bgr: np.ndarray, ref_bgr: np.ndarray) -> dict[str, Any]:
    """Run screening.layers.similarity_image against a clean reference layout and box differences."""
    rh, rw = ref_bgr.shape[:2]
    subj_resized = cv2.resize(subject_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    subj_gray = cv2.cvtColor(subj_resized, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)

    sim_map = layers.similarity_image(ref_gray, subj_gray)
    mean_ssim = round(float(sim_map.mean()) / 255.0, 4)

    _, thresh = cv2.threshold(sim_map, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(100, int(0.001 * rh * rw))
    boxed = subj_resized.copy()
    regions: list[list[int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < min_area:
            continue
        regions.append([int(x), int(y), int(w), int(h)])
        cv2.rectangle(boxed, (x, y), (x + w - 1, y + h - 1), (47, 57, 213), 2)

    return {
        "mode": "reference_template",
        "mean_ssim": mean_ssim,
        "diff_regions": regions,
        "diff_preview": _encode_png_data_url(sim_map),
        "boxes_preview": _encode_png_data_url(boxed),
        "note": "Grayscale SSIM against clean reference layout (white = matching, dark = difference).",
    }


def run_ssim_stage(
    front_bytes: bytes,
    front_bgr: np.ndarray,
    ocr_result: dict[str, Any],
) -> dict[str, Any]:
    """Execute Stage 2 SSIM strictly after Stage 1 OCR using screening.layers.similarity_image."""
    # 1. Registered synthetic sample with built-in clean reference (Passport / Visa).
    sample_id = samples.identify(front_bytes)
    if sample_id:
        kind = next((row["type"] for row in samples.catalog() if row["id"] == sample_id), None)
        if kind in {"Passport", "Visa"}:
            ref_png = layers.render(sample_id, "reference")
            diff_png = layers.render(sample_id, "difference")
            boxes_png = layers.render(sample_id, "boxes")
            diff_gray = cv2.imdecode(np.frombuffer(diff_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            mean_ssim = round(float(diff_gray.mean()) / 255.0, 4) if diff_gray is not None else None
            return {
                "mode": "reference_template",
                "mean_ssim": mean_ssim,
                "diff_regions": [],
                "diff_preview": "data:image/png;base64," + base64.b64encode(diff_png).decode("ascii"),
                "boxes_preview": "data:image/png;base64," + base64.b64encode(boxes_png).decode("ascii"),
                "reference_preview": "data:image/png;base64," + base64.b64encode(ref_png).decode("ascii"),
                "note": f"SSIM against registered synthetic {kind} clean reference.",
            }

    # 2. Optional user-supplied clean template for the OCR-detected document type.
    doc_type = str(ocr_result.get("doc_type") or "").lower()
    ref_path = REFERENCES_DIR / f"{doc_type}.png"
    if doc_type in {"aadhaar", "pan"} and ref_path.is_file():
        ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if ref_bgr is not None and ref_bgr.size > 0:
            return _compute_reference_ssim(front_bgr, ref_bgr)

    # 3. Real Aadhaar with embedded QR portrait: run SSIM between card portrait and QR portrait.
    photo_match = ocr_result.get("photo_match") or {}
    card_crop = _decode_data_url_bgr(photo_match.get("card_photo"))
    qr_crop = _decode_data_url_bgr(photo_match.get("qr_photo"))
    if card_crop is not None and qr_crop is not None:
        def _sq128(img: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            side = min(h, w)
            x1, y1 = (w - side) // 2, (h - side) // 2
            sq = img[y1 : y1 + side, x1 : x1 + side]
            return cv2.cvtColor(cv2.resize(sq, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

        sim_map = layers.similarity_image(_sq128(card_crop), _sq128(qr_crop))
        return {
            "mode": "card_vs_qr_photo",
            "mean_ssim": round(float(sim_map.mean()) / 255.0, 4),
            "diff_regions": [],
            "diff_preview": _encode_png_data_url(sim_map),
            "boxes_preview": None,
            "note": (
                "No clean layout reference template present; ran local SSIM between the "
                "card portrait and the QR embedded portrait (white = matching)."
            ),
        }

    return {
        "mode": "unavailable",
        "mean_ssim": None,
        "diff_regions": [],
        "diff_preview": None,
        "boxes_preview": None,
        "note": (
            f"No layout reference template at screening/data/references/{doc_type or 'document'}.png "
            "and no embedded QR portrait available for SSIM."
        ),
    }


def run_ocr_then_ssim(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None = None,
    back_name: str | None = None,
    doc_type: str | None = None,
) -> dict[str, Any]:
    """Run Stage 1 (OCR + QR + face compare) strictly before Stage 2 (SSIM)."""
    normalized_type = doc_type.strip().lower() if doc_type and doc_type.strip() else None
    if normalized_type is not None and normalized_type not in ALLOWED_DOC_TYPES:
        raise ValueError("Invalid document type. Choose 'aadhaar' or 'pan'.")
    if normalized_type == "aadhaar" and back_bytes is None:
        raise ValueError("Aadhaar screening requires two images (front and back).")
    if normalized_type == "pan" and back_bytes is not None:
        raise ValueError("PAN screening requires only one image.")

    front_bgr, _ = _decode_bgr(front_bytes, "front", front_name)
    back_bgr = None
    if back_bytes is not None:
        back_bgr, _ = _decode_bgr(back_bytes, "back", back_name)

    blur_summary = _build_blur_summary(front_bgr, back_bgr)

    t0 = time.perf_counter()
    if normalized_type is None:
        ocr_result, source = run_ocr_stage(front_bytes, front_name, back_bytes, back_name)
    else:
        ocr_result, source = run_ocr_stage(
            front_bytes, front_name, back_bytes, back_name, doc_type=normalized_type
        )
    ocr_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if normalized_type == "pan" and str(ocr_result.get("doc_type") or "").upper() == "AADHAAR":
        raise ValueError(
            "Detected an Aadhaar card. Select Aadhaar and upload both front and back images."
        )

    t1 = time.perf_counter()
    ssim_result = run_ssim_stage(front_bytes, front_bgr, ocr_result)
    ssim_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    stage_1 = dict(ocr_result)
    stage_1["source"] = source
    stage_1["duration_ms"] = ocr_ms
    stage_1["blur_check"] = blur_summary
    stage_2 = dict(ssim_result)
    stage_2["duration_ms"] = ssim_ms

    processing_layers = build_processing_layers(
        front_bgr,
        back_bgr,
        ocr_result=ocr_result,
        ssim_result=ssim_result,
    )

    return {
        "pipeline": ["ocr", "ssim"],
        "doc_type": ocr_result.get("doc_type", "UNKNOWN"),
        "stage_1_ocr": stage_1,
        "stage_2_ssim": stage_2,
        "layers": processing_layers,
    }
