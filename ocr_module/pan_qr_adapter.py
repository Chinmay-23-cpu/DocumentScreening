"""Adapter isolating OPANqr CLI invocation for PAN v2 enhanced QR decoding.

This is the ONLY module in the repository that invokes third_party/OPANqr.
It never raises; every error maps to a structured PanQrResult status and
sanitized message. Raw QR strings and photo bytes are never logged or persisted.
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .pan_qr_decode import QrDecodeResult, classify_qr_string, decode_qr_image
from .schemas import mask_pan, parse_dob

logger = logging.getLogger(__name__)

_DEFAULT_OPANQR_MAIN = (
    Path(__file__).resolve().parent.parent / "third_party" / "OPANqr" / "main.py"
)
_VERIFY_SUCCESS_LINE = "Signature successfully verified!"
_SUBPROCESS_TIMEOUT_S = 20.0

_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_UPPER_NAME_DOT_RE = re.compile(r"^[A-Z][A-Z.]*(?: [A-Z.]+)*$")
_PAN_LIKE_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

# Key names for legacy unsigned v1 QRs MUST be derived from a real v1 sample.
# With no real sample available, this remains empty and v1 returns QR_FORMAT_UNSUPPORTED.
_V1_KEY_MAP: dict[str, str] = {}


@dataclass
class PanQrResult:
    """Normalized output from PAN QR decoding, verification, and parsing."""

    status: str  # OK | PARTIAL_FIELDS | QR_NOT_PRESENT | QR_NOT_FOUND | QR_DECODE_FAILED | QR_FORMAT_UNSUPPORTED | LIBRARY_ERROR
    version: str | None = None  # v1 | v2 | None
    fields: dict[str, str | None] = field(
        default_factory=lambda: {
            "pan": None,
            "name": None,
            "parent_name": None,
            "dob_or_doi": None,
        }
    )
    photo_bytes: bytes | None = None  # PNG-encoded portrait bytes
    photo_size: tuple[int, int] | None = None  # (width, height)
    signature_verified: bool | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)


def _empty_fields() -> dict[str, str | None]:
    return {
        "pan": None,
        "name": None,
        "parent_name": None,
        "dob_or_doi": None,
    }


def _sanitize_error_message(text: str | None, max_len: int = 240) -> str:
    """Return a short single-line sanitized error message without raw QR payload or PAN."""
    if not text:
        return "Unknown OPANqr error"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    summary = lines[-1] if lines else "Unknown OPANqr error"
    # Redact any long digit sequences (possible QR payload fragments) and PAN strings.
    summary = re.sub(r"[0-9]{20,}", "<redacted-digits>", summary)
    summary = _PAN_LIKE_RE.sub(lambda m: mask_pan(m.group(0)), summary)
    if len(summary) > max_len:
        summary = summary[: max_len - 3] + "..."
    return summary


def _decode_webp_to_png(webp_path: Path) -> tuple[bytes | None, tuple[int, int] | None, str | None]:
    """Decode OPANqr image.webp using PIL (fallback OpenCV) and re-encode as PNG."""
    if not webp_path.is_file():
        return None, None, "QR_PHOTO_MISSING"
    try:
        raw = webp_path.read_bytes()
        if not raw:
            return None, None, "QR_PHOTO_CORRUPT"
        try:
            with Image.open(io.BytesIO(raw)) as pil_img:
                pil_img.load()
                rgb = pil_img.convert("RGB")
                width, height = rgb.size
                if width <= 0 or height <= 0:
                    return None, None, "QR_PHOTO_CORRUPT"
                out = io.BytesIO()
                rgb.save(out, format="PNG")
                return out.getvalue(), (int(width), int(height)), None
        except Exception:
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return None, None, "QR_PHOTO_CORRUPT"
            height, width = img.shape[:2]
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                return None, None, "QR_PHOTO_CORRUPT"
            return buf.tobytes(), (int(width), int(height)), None
    except Exception:
        return None, None, "QR_PHOTO_CORRUPT"


def _find_single_output_folder(base_dir: Path) -> tuple[Path | None, int, str | None]:
    """Find the timestamp folder created by OPANqr under <tmp>/output/."""
    out_root = base_dir / "output"
    if not out_root.is_dir():
        return None, 0, "OPANqr produced no output directory."
    folders = sorted(p for p in out_root.iterdir() if p.is_dir())
    if not folders:
        return None, 0, "OPANqr produced no output folder."
    if len(folders) > 1:
        # Take the latest folder deterministically and record count.
        return folders[-1], len(folders), None
    return folders[0], 1, None


def _validate_and_map_pii(
    raw_json: Any,
) -> tuple[dict[str, str | None], list[str], bool]:
    """Map OPANqr output.json keys (FName -> parent_name) and sanity-check values.

    Returns (mapped_fields, issues, is_non_individual).
    """
    fields = _empty_fields()
    issues: list[str] = []
    is_non_individual = False

    if not isinstance(raw_json, dict):
        issues.append("OUTPUT_JSON_NOT_OBJECT")
        return fields, issues, False

    raw_pan = raw_json.get("PAN")
    raw_name = raw_json.get("Name")
    raw_fname = raw_json.get("FName")
    raw_dob = raw_json.get("DOB")

    pan_str = raw_pan.strip().upper() if isinstance(raw_pan, str) else None
    name_str = raw_name.strip() if isinstance(raw_name, str) else None
    parent_str = raw_fname.strip() if isinstance(raw_fname, str) else None
    dob_str = raw_dob.strip() if isinstance(raw_dob, str) else None

    fields["pan"] = pan_str or None
    fields["name"] = name_str or None
    fields["parent_name"] = parent_str or None
    fields["dob_or_doi"] = dob_str or None

    if not pan_str or not _PAN_RE.match(pan_str):
        issues.append("PAN_FORMAT_INVALID")
    elif pan_str[3] != "P":
        is_non_individual = True
        issues.append("NON_INDIVIDUAL_PAN")

    if not name_str or not _UPPER_NAME_DOT_RE.match(name_str):
        issues.append("NAME_FORMAT_INVALID")

    if not parent_str or not _UPPER_NAME_DOT_RE.match(parent_str):
        issues.append("PARENT_NAME_FORMAT_INVALID")

    if not dob_str:
        issues.append("DOB_MISSING")
    else:
        _dt, _yr, _canon, valid = parse_dob(dob_str, allow_ymd=True)
        if not valid:
            issues.append("DOB_INVALID")

    return fields, issues, is_non_individual


def _read_opanqr_output(
    work_dir: Path,
    *,
    signature_verified: bool | None,
    warnings: list[str],
    meta: dict[str, Any],
) -> PanQrResult:
    """Read output.json and image.webp from an OPANqr temp working directory."""
    folder, folder_count, err = _find_single_output_folder(work_dir)
    meta["output_folder_count"] = folder_count
    if folder is None:
        meta["message"] = err
        return PanQrResult(
            status="QR_DECODE_FAILED",
            version="v2",
            signature_verified=signature_verified,
            raw_meta={**meta, "warnings": warnings},
        )

    json_path = folder / "output.json"
    webp_path = folder / "image.webp"
    field_issues: list[str] = []
    fields = _empty_fields()
    is_non_individual = False

    if not json_path.is_file():
        field_issues.append("OUTPUT_JSON_MISSING")
    else:
        try:
            raw_json = json.loads(json_path.read_text(encoding="utf-8"))
            fields, field_issues, is_non_individual = _validate_and_map_pii(raw_json)
        except Exception as exc:
            field_issues.append("OUTPUT_JSON_INVALID")
            meta["message"] = _sanitize_error_message(str(exc))

    photo_bytes, photo_size, photo_err = _decode_webp_to_png(webp_path)
    if photo_err:
        warnings.append(photo_err)
        field_issues.append(photo_err)

    if is_non_individual and "NON_INDIVIDUAL_PAN" not in warnings:
        warnings.append("NON_INDIVIDUAL_PAN")

    meta["field_issues"] = field_issues
    meta["warnings"] = warnings
    meta["photo_bytes_len"] = len(photo_bytes) if photo_bytes else 0

    if not json_path.is_file() and photo_bytes is None:
        return PanQrResult(
            status="QR_DECODE_FAILED",
            version="v2",
            fields=fields,
            photo_bytes=None,
            photo_size=None,
            signature_verified=signature_verified,
            raw_meta=meta,
        )

    status = "PARTIAL_FIELDS" if field_issues else "OK"
    return PanQrResult(
        status=status,
        version="v2",
        fields=fields,
        photo_bytes=photo_bytes,
        photo_size=photo_size,
        signature_verified=signature_verified,
        raw_meta=meta,
    )


def _run_opanqr_subprocess(
    main_py: Path,
    payload_file: Path,
    work_dir: Path,
    *,
    verify: bool,
    timeout_s: float = _SUBPROCESS_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(main_py), "--file", str(payload_file)]
    if verify:
        cmd.append("--verify")
    return subprocess.run(
        cmd,
        shell=False,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def decode_v2_string(
    qr_string: str,
    *,
    opanqr_main_path: Path | None = None,
    raw_meta: dict[str, Any] | None = None,
    timeout_s: float = _SUBPROCESS_TIMEOUT_S,
) -> PanQrResult:
    """Invoke OPANqr CLI on a raw v2 QR digit string in an isolated temp directory."""
    meta: dict[str, Any] = dict(raw_meta or {})
    meta["payload_length"] = len(qr_string.strip()) if qr_string else 0
    warnings: list[str] = list(meta.get("warnings", []))

    main_py = Path(opanqr_main_path) if opanqr_main_path is not None else _DEFAULT_OPANQR_MAIN
    if not main_py.is_file():
        meta["message"] = f"OPANqr entrypoint not found: {main_py}"
        meta["warnings"] = warnings
        return PanQrResult(
            status="LIBRARY_ERROR",
            version="v2",
            signature_verified=None,
            raw_meta=meta,
        )

    cleaned = qr_string.strip()
    if not cleaned:
        meta["message"] = "Empty v2 QR payload."
        meta["warnings"] = warnings
        return PanQrResult(
            status="QR_DECODE_FAILED",
            version="v2",
            signature_verified=None,
            raw_meta=meta,
        )

    tmp_dir_str = tempfile.mkdtemp(prefix="opanqr_")
    tmp_dir = Path(tmp_dir_str)
    try:
        payload_file = tmp_dir / "qr_payload.txt"
        payload_file.write_text(cleaned, encoding="utf-8")

        try:
            proc = _run_opanqr_subprocess(
                main_py, payload_file, tmp_dir, verify=True, timeout_s=timeout_s
            )
        except subprocess.TimeoutExpired:
            meta["message"] = f"OPANqr timed out after {timeout_s:.0f}s."
            meta["warnings"] = warnings
            return PanQrResult(
                status="QR_DECODE_FAILED",
                version="v2",
                signature_verified=None,
                raw_meta=meta,
            )
        except (FileNotFoundError, OSError) as exc:
            meta["message"] = _sanitize_error_message(str(exc))
            meta["warnings"] = warnings
            return PanQrResult(
                status="LIBRARY_ERROR",
                version="v2",
                signature_verified=None,
                raw_meta=meta,
            )

        logs = f"{proc.stdout or ''}\n{proc.stderr or ''}"

        if proc.returncode == 0:
            if _VERIFY_SUCCESS_LINE in logs:
                sig_verified: bool | None = True
            else:
                sig_verified = None
                warnings.append("SIGNATURE_NOT_CHECKED")
            return _read_opanqr_output(
                tmp_dir,
                signature_verified=sig_verified,
                warnings=warnings,
                meta=meta,
            )

        # Non-zero exit: check for signature failure first.
        if "BadSignatureError" in (proc.stderr or "") or "BadSignatureError" in logs:
            warnings.append("SIGNATURE_INVALID")
            meta["signature_error"] = "BadSignatureError"
            # OPANqr writes NO files on BadSignatureError -> rerun WITHOUT --verify.
            rerun_dir_str = tempfile.mkdtemp(prefix="opanqr_noverify_")
            rerun_dir = Path(rerun_dir_str)
            try:
                rerun_payload = rerun_dir / "qr_payload.txt"
                rerun_payload.write_text(cleaned, encoding="utf-8")
                rerun_proc = _run_opanqr_subprocess(
                    main_py, rerun_payload, rerun_dir, verify=False, timeout_s=timeout_s
                )
                if rerun_proc.returncode != 0:
                    meta["message"] = _sanitize_error_message(
                        rerun_proc.stderr or rerun_proc.stdout
                    )
                    meta["warnings"] = warnings
                    return PanQrResult(
                        status="QR_DECODE_FAILED",
                        version="v2",
                        signature_verified=False,
                        raw_meta=meta,
                    )
                return _read_opanqr_output(
                    rerun_dir,
                    signature_verified=False,
                    warnings=warnings,
                    meta=meta,
                )
            except subprocess.TimeoutExpired:
                meta["message"] = f"OPANqr rerun without --verify timed out after {timeout_s:.0f}s."
                meta["warnings"] = warnings
                return PanQrResult(
                    status="QR_DECODE_FAILED",
                    version="v2",
                    signature_verified=False,
                    raw_meta=meta,
                )
            finally:
                shutil.rmtree(rerun_dir, ignore_errors=True)

        # IndexError typically happens inside OPANqr's positional PII regex (e.g. business PAN).
        if "IndexError" in logs:
            meta["message"] = _sanitize_error_message(proc.stderr or proc.stdout)
            warnings.append("OPANQR_PII_INDEX_ERROR")
            meta["warnings"] = warnings
            return PanQrResult(
                status="PARTIAL_FIELDS",
                version="v2",
                signature_verified=None,
                raw_meta=meta,
            )

        # StreamError, ValidationError, or any other non-zero exit.
        meta["message"] = _sanitize_error_message(proc.stderr or proc.stdout)
        meta["warnings"] = warnings
        return PanQrResult(
            status="QR_DECODE_FAILED",
            version="v2",
            signature_verified=None,
            raw_meta=meta,
        )
    except Exception as exc:
        meta["message"] = _sanitize_error_message(f"{type(exc).__name__}: {exc}")
        meta["warnings"] = warnings
        return PanQrResult(
            status="LIBRARY_ERROR",
            version="v2",
            signature_verified=None,
            raw_meta=meta,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_v1_string(
    qr_string: str,
    *,
    raw_meta: dict[str, Any] | None = None,
) -> PanQrResult:
    """Handle legacy unsigned v1 plaintext key-value PAN QR payloads.

    Key mappings must come from a real v1 sample. Without a verified key map,
    return QR_FORMAT_UNSUPPORTED with warning QR_V1_UNSIGNED.
    """
    meta = dict(raw_meta or {})
    meta["payload_length"] = len(qr_string.strip()) if qr_string else 0
    warnings = list(meta.get("warnings", []))
    warnings.append("QR_V1_UNSIGNED")
    meta["warnings"] = warnings

    if not _V1_KEY_MAP:
        meta["message"] = (
            "Legacy v1 PAN QR detected, but no real v1 sample is available to verify key names."
        )
        return PanQrResult(
            status="QR_FORMAT_UNSUPPORTED",
            version="v1",
            signature_verified=None,
            raw_meta=meta,
        )

    # Tolerant key-value parser for future verified key maps.
    fields = _empty_fields()
    for line in re.split(r"[\r\n;|]+", qr_string):
        if ":" not in line and "=" not in line:
            continue
        sep = ":" if ":" in line else "="
        key, value = line.split(sep, 1)
        norm_key = re.sub(r"[^a-z0-9]", "", key.strip().lower())
        target = _V1_KEY_MAP.get(norm_key)
        if target and value.strip():
            fields[target] = value.strip()

    missing = [k for k, v in fields.items() if not v]
    status = "PARTIAL_FIELDS" if missing else "OK"
    return PanQrResult(
        status=status,
        version="v1",
        fields=fields,
        photo_bytes=None,
        photo_size=None,
        signature_verified=None,
        raw_meta=meta,
    )


def decode_qr_string(
    qr_string: str,
    *,
    opanqr_main_path: Path | None = None,
    raw_meta: dict[str, Any] | None = None,
    timeout_s: float = _SUBPROCESS_TIMEOUT_S,
) -> PanQrResult:
    """Classify and decode a raw PAN QR string (v1 or v2). Never raises."""
    try:
        version = classify_qr_string(qr_string)
        meta = dict(raw_meta or {})
        meta["payload_length"] = len(qr_string.strip()) if qr_string else 0
        if version == "v2":
            return decode_v2_string(
                qr_string,
                opanqr_main_path=opanqr_main_path,
                raw_meta=meta,
                timeout_s=timeout_s,
            )
        if version == "v1":
            return parse_v1_string(qr_string, raw_meta=meta)
        meta["message"] = "QR string does not match v1 or v2 PAN format."
        return PanQrResult(
            status="QR_FORMAT_UNSUPPORTED",
            version=None,
            signature_verified=None,
            raw_meta=meta,
        )
    except Exception as exc:
        return PanQrResult(
            status="LIBRARY_ERROR",
            raw_meta={
                "message": _sanitize_error_message(f"{type(exc).__name__}: {exc}"),
                "warnings": [],
            },
        )


def decode(
    image_bgr: np.ndarray,
    *,
    debug_qr: bool | None = None,
    opanqr_main_path: Path | None = None,
    time_budget_s: float = 8.0,
    timeout_s: float = _SUBPROCESS_TIMEOUT_S,
) -> PanQrResult:
    """Decode and verify a PAN QR directly from a BGR card image. Never raises."""
    del debug_qr  # Debug printing is centralized in pan_debug.py.
    try:
        dec: QrDecodeResult = decode_qr_image(image_bgr, time_budget_s=time_budget_s)
        meta: dict[str, Any] = {
            "decoder": dec.decoder,
            "variant": dec.variant,
            "region": dec.region,
            "qr_bbox": list(dec.bbox) if dec.bbox is not None else None,
            "payload_length": dec.payload_length,
            "elapsed_s": round(dec.elapsed_s, 4),
            "attempts_count": len(dec.attempts),
            "message": dec.message,
            "warnings": [],
        }
        if dec.status != "OK" or not dec.payload:
            return PanQrResult(
                status=dec.status if dec.status != "OK" else "QR_DECODE_FAILED",
                version=dec.version,
                signature_verified=None,
                raw_meta=meta,
            )

        if dec.version == "v2":
            return decode_v2_string(
                dec.payload,
                opanqr_main_path=opanqr_main_path,
                raw_meta=meta,
                timeout_s=timeout_s,
            )
        if dec.version == "v1":
            return parse_v1_string(dec.payload, raw_meta=meta)

        return PanQrResult(
            status="QR_FORMAT_UNSUPPORTED",
            version=None,
            signature_verified=None,
            raw_meta=meta,
        )
    except Exception as exc:
        logger.warning("pan_qr_adapter.decode caught exception: %s", type(exc).__name__)
        return PanQrResult(
            status="LIBRARY_ERROR",
            raw_meta={
                "message": _sanitize_error_message(f"{type(exc).__name__}: {exc}"),
                "warnings": [],
            },
        )
