"""Removable DEBUG_QR=1 helper for PAN QR inspection.

Off by default. Never prints or persists raw QR strings, photo bytes, or
signature bytes (lengths only). Debug artifacts are written only under
./debug_out/.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .schemas import mask_pan

DEBUG_OUT_DIR = Path("debug_out")


def is_debug_qr(explicit: bool | None = None) -> bool:
    """Return True only when debug_qr is explicitly True or DEBUG_QR=1/true/yes/on."""
    if explicit is not None:
        return bool(explicit)
    return os.getenv("DEBUG_QR", "").strip().lower() in {"1", "true", "yes", "on"}


def mask_pan_for_log(pan: str | None, *, debug_qr: bool | None = None) -> str:
    """Mask PAN as ABCDE****F in logs unless DEBUG_QR=1 is active."""
    if is_debug_qr(debug_qr):
        return pan if pan else "<none>"
    return mask_pan(pan)


def emit_debug_summary(
    *,
    adapter_status: str,
    decoder: str | None,
    variant: str | None,
    version: str | None,
    qr_fields: dict[str, str | None],
    payload_length: int,
    photo_bytes_len: int,
    photo_size: tuple[int, int] | list[int] | None,
    match_fields: dict[str, dict[str, Any]],
    overall_match: str,
    signature_verified: bool | None,
    face_match: dict[str, Any] | None,
    signature_bbox: list[int] | tuple[int, int, int, int] | None,
    debug_qr: bool | None = None,
) -> None:
    """Print PAN QR debug summary only when DEBUG_QR=1. Never dumps raw payload or bytes."""
    if not is_debug_qr(debug_qr):
        return

    pan_display = qr_fields.get("pan") if qr_fields.get("pan") else "<none>"
    print("=== DEBUG_QR PAN ===")
    print(f"adapter_status: {adapter_status}")
    print(f"decoder: {decoder or '<none>'} | variant: {variant or '<none>'}")
    print(f"qr_version: {version or '<none>'} | payload_length: {payload_length}")
    print(f"qr_pan: {pan_display}")
    print(f"qr_name: {qr_fields.get('name') or '<none>'}")
    print(f"qr_parent_name: {qr_fields.get('parent_name') or '<none>'}")
    print(f"qr_dob_or_doi: {qr_fields.get('dob_or_doi') or '<none>'}")
    print(f"qr_photo_bytes_len: {photo_bytes_len} | qr_photo_size: {photo_size}")
    print(f"signature_bbox: {list(signature_bbox) if signature_bbox else None}")
    print(f"signature_verified: {signature_verified}")
    print(f"overall_match: {overall_match}")
    print("field_match_table:")
    print(f"  {'field':<12} {'status':<12} {'score':<7} {'ocr':<24} {'qr':<24}")
    for field_name, info in match_fields.items():
        ocr_val = str(info.get("ocr")) if info.get("ocr") is not None else "<none>"
        qr_val = str(info.get("qr")) if info.get("qr") is not None else "<none>"
        score_val = f"{info['score']:.1f}" if info.get("score") is not None else "-"
        print(f"  {field_name:<12} {str(info.get('status')):<12} {score_val:<7} {ocr_val:<24} {qr_val:<24}")
    if face_match is not None:
        print(
            f"face_similarity: combined={face_match.get('combined')} "
            f"arcface={face_match.get('score_arcface')} "
            f"adaface={face_match.get('score_adaface')} "
            f"status={face_match.get('status')}"
        )
    else:
        print("face_similarity: <none>")
    print("====================")
