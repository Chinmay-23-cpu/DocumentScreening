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


def _decode_bgr(raw: bytes, label: str) -> np.ndarray:
    if not raw:
        raise ValueError(f"Uploaded '{label}' file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded '{label}' file exceeds 10 MiB limit.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Unable to decode uploaded '{label}' image.")
    return image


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


def _call_ocr_http(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
) -> dict[str, Any] | None:
    """Forward to the warm local ocr_module HTTP service if reachable."""
    base_url = os.getenv("OCR_MODULE_URL", "http://127.0.0.1:8001").rstrip("/")
    files: dict[str, Any] = {
        "front": (front_name or "front.png", front_bytes, "application/octet-stream")
    }
    if back_bytes is not None:
        files["back"] = (back_name or "back.png", back_bytes, "application/octet-stream")
    try:
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            if back_bytes is not None:
                resp = client.post(f"{base_url}/api/aadhaar/verify", files=files)
            else:
                # Prefer /api/aadhaar/verify if it classifies as Aadhaar; otherwise /api/extract.
                resp = client.post(f"{base_url}/api/aadhaar/verify", files=files)
                if resp.status_code == 422:
                    resp = client.post(
                        f"{base_url}/api/extract",
                        files={"file": (front_name or "file.png", front_bytes, "application/octet-stream")},
                    )
            if resp.status_code >= 400:
                raise ValueError(resp.json().get("detail", f"OCR service returned {resp.status_code}."))
            payload = resp.json()
            payload.setdefault("doc_type", "AADHAAR" if "match" in payload else "UNKNOWN")
            return payload
    except httpx.RequestError:
        return None


def _call_ocr_subprocess(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
) -> dict[str, Any]:
    """Fallback executing ocr_module.bridge inside .venv-ocr when port 8001 is down."""
    if not OCR_VENV_PYTHON.is_file():
        raise RuntimeError(
            "OCR module unavailable: neither OCR_MODULE_URL (port 8001) nor .venv-ocr/bin/python is ready."
        )
    f_ext = Path(front_name or "front.png").suffix.lower() or ".png"
    b_ext = Path(back_name or "back.png").suffix.lower() or ".png"
    with tempfile.TemporaryDirectory(prefix="forgecatch_ocr_") as tmp:
        front_path = Path(tmp) / f"front{f_ext}"
        front_path.write_bytes(front_bytes)
        cmd = [str(OCR_VENV_PYTHON), "-m", "ocr_module.bridge", "--front", str(front_path)]
        if back_bytes is not None:
            back_path = Path(tmp) / f"back{b_ext}"
            back_path.write_bytes(back_bytes)
            cmd.extend(["--back", str(back_path)])
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"OCR bridge failed (exit {proc.returncode}): {proc.stderr[-300:].strip()}")
    # Parse the last JSON line emitted by bridge.py (libraries may print warnings earlier).
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise RuntimeError("OCR bridge returned no JSON output.")


def run_ocr_stage(
    front_bytes: bytes,
    front_name: str,
    back_bytes: bytes | None,
    back_name: str | None,
) -> tuple[dict[str, Any], str]:
    """Execute Stage 1 OCR via warm HTTP service, falling back to .venv-ocr subprocess."""
    http_result = _call_ocr_http(front_bytes, front_name, back_bytes, back_name)
    if http_result is not None:
        return http_result, "ocr_module_service"
    return _call_ocr_subprocess(front_bytes, front_name, back_bytes, back_name), "ocr_module_subprocess"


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
) -> dict[str, Any]:
    """Run Stage 1 (OCR + QR + face compare) strictly before Stage 2 (SSIM)."""
    front_bgr = _decode_bgr(front_bytes, "front")
    if back_bytes is not None:
        _decode_bgr(back_bytes, "back")

    t0 = time.perf_counter()
    ocr_result, source = run_ocr_stage(front_bytes, front_name, back_bytes, back_name)
    ocr_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    ssim_result = run_ssim_stage(front_bytes, front_bgr, ocr_result)
    ssim_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    stage_1 = dict(ocr_result)
    stage_1["source"] = source
    stage_1["duration_ms"] = ocr_ms
    stage_2 = dict(ssim_result)
    stage_2["duration_ms"] = ssim_ms

    return {
        "pipeline": ["ocr", "ssim"],
        "doc_type": ocr_result.get("doc_type", "UNKNOWN"),
        "stage_1_ocr": stage_1,
        "stage_2_ssim": stage_2,
    }
