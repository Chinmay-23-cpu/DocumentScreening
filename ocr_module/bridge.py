"""Single-use, memory-only OCR process. Emit only minimized evidence."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


def _read_framed_chunks(stream, max_total: int = 44 * 1024 * 1024 + 1024) -> list[bytes]:
    data = stream.read(max_total)
    if len(data) < 4:
        raise ValueError("Truncated worker input.")
    count = int.from_bytes(data[:4], "big")
    if count < 1 or count > 8:
        raise ValueError("Invalid frame count.")
    chunks: list[bytes] = []
    pos = 4
    for _ in range(count):
        if pos + 4 > len(data):
            raise ValueError("Truncated chunk header.")
        size = int.from_bytes(data[pos : pos + 4], "big")
        pos += 4
        if size < 0 or pos + size > len(data):
            raise ValueError("Truncated chunk body.")
        chunks.append(data[pos : pos + size])
        pos += size
    return chunks


def _decode_ref_bytes(raw: bytes | None):
    if not raw:
        return None
    import cv2
    import numpy as np

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img if img is not None and img.size > 0 else None


def _decode_photo_bytes(raw: bytes | None):
    if not raw:
        return None
    import cv2
    import numpy as np

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img if img is not None and img.size > 0 else None


def _extract_reference_values(kind, ref_front, ref_back, *, raw=None, ref_flags=None):
    """Extract allowlisted original printed values from matched reference side images."""
    from .api import _compact_ocr_main, _merge_aadhaar_fields, _run_aadhaar_side_ocr
    from .evidence import comparison_values

    ref_flags = ref_flags or {}
    front_exact = bool(ref_flags.get("front_exact"))
    back_exact = bool(ref_flags.get("back_exact"))

    if kind == "pan":
        if ref_front is None or front_exact:
            return {}, None, None
        from .ocr_engine import retry_fields, run_ocr
        from .pan_extractor import extract_pan
        from .preprocess import preprocess_image

        tokens, _ = run_ocr(*preprocess_image(ref_front))
        fields, _, _ = retry_fields(
            ref_front,
            extract_pan(tokens, ref_front),
            extract_pan,
            ("name", "pan_number", "dob"),
        )
        ref = comparison_values(
            dict(
                doc_type="PAN",
                fields={k: f.model_dump_compact() for k, f in fields.items()},
            )
        )
        return (
            {k: item["ocr"] for k, item in ref.items() if item.get("ocr") is not None},
            fields,
            None,
        )

    front_ref_fields = (
        _run_aadhaar_side_ocr(ref_front, ocr_backend=None)[1]
        if ref_front is not None and not front_exact
        else None
    )
    back_ref_fields = (
        _run_aadhaar_side_ocr(ref_back, ocr_backend=None)[1]
        if ref_back is not None and not back_exact
        else None
    )
    if front_ref_fields is None and back_ref_fields is None:
        return {}, None, None

    if front_ref_fields is not None and back_ref_fields is not None:
        merged, _ = _merge_aadhaar_fields(front_ref_fields, back_ref_fields)
    else:
        merged = front_ref_fields if front_ref_fields is not None else back_ref_fields

    ref = comparison_values({"ocr": _compact_ocr_main(merged)})
    addr_field = merged.get("address")
    if addr_field and addr_field.value:
        pins = set(re.findall(r"(?<![0-9])[1-9][0-9]{5}(?![0-9])", str(addr_field.value)))
        if len(pins) == 1:
            ref["pincode"] = {"ocr": pins.pop()}

    extracted = {
        k: item["ocr"] for k, item in ref.items() if item.get("ocr") is not None
    }
    if raw:
        for key, info in (raw.get("additional") or {}).items():
            side_fields = (
                front_ref_fields if info.get("side") == "front" else back_ref_fields
            )
            if not side_fields:
                continue
            side_ref = comparison_values({"ocr": _compact_ocr_main(side_fields)})
            if key == "pincode" and side_fields.get("address") and side_fields["address"].value:
                pins = set(
                    re.findall(
                        r"(?<![0-9])[1-9][0-9]{5}(?![0-9])",
                        str(side_fields["address"].value),
                    )
                )
                if len(pins) == 1:
                    side_ref["pincode"] = {"ocr": pins.pop()}
            if key in side_ref and side_ref[key].get("ocr") is not None:
                extracted[key + "_other"] = side_ref[key]["ocr"]
    return extracted, front_ref_fields, back_ref_fields


def _fill_reference_text(kind, raw, values, ref_front, ref_back, ref_flags) -> None:
    """Populate live review_values[key]['reference'] without re-OCRing exact sides."""
    sources = raw.get("sources") or {}
    front_exact = bool(ref_flags.get("front_exact"))
    back_exact = bool(ref_flags.get("back_exact"))

    # Copy OCR values straight across for fields sourced from pixel-exact sides.
    if kind == "pan":
        if front_exact:
            for item in values.values():
                if isinstance(item, dict) and item.get("ocr") is not None:
                    item["reference"] = item.get("ocr")
            return
        extracted, _, _ = _extract_reference_values(
            kind, ref_front, ref_back, raw=raw, ref_flags=ref_flags
        )
        for key, val in extracted.items():
            if key in values:
                values[key]["reference"] = val
        return

    # Aadhaar: handle exact, partial (front-only or back-only), and dual non-exact matches.
    field_to_source = {
        "name": sources.get("name") or "front",
        "dob": sources.get("dob") or sources.get("year_of_birth") or "front",
        "gender": sources.get("gender") or "front",
        "last4": sources.get("aadhaar_number") or "front",
        "pincode": sources.get("address") or "back",
    }
    for key, src_side in field_to_source.items():
        if key in values and ((src_side == "front" and front_exact) or (src_side == "back" and back_exact)):
            values[key]["reference"] = values[key].get("ocr")

    for key, info in (raw.get("additional") or {}).items():
        other_key = key + "_other"
        other_side = info.get("side")
        if other_key in values and (
            (other_side == "front" and front_exact) or (other_side == "back" and back_exact)
        ):
            values[other_key]["reference"] = values[other_key].get("ocr")

    extracted, _, _ = _extract_reference_values(
        kind, ref_front, ref_back, raw=raw, ref_flags=ref_flags
    )
    for key, val in extracted.items():
        if key in values and values[key].get("reference") is None:
            values[key]["reference"] = val



def _compare_reference_portraits(
    kind: str,
    upload_front,
    upload_qr_photo,
    ref_front,
    ref_back,
    ref_flags: dict,
    raw: dict,
    values: dict,
) -> None:
    """Compute Printed-vs-Original and QR-vs-Original-QR comparisons inside this worker."""
    from .face_compare import _encode_thumbnail_data_url, compare_face_pair

    front_exact = bool(ref_flags.get("front_exact"))
    back_exact = bool(ref_flags.get("back_exact"))

    # 1. Printed photo vs Enrolled original photo.
    if front_exact:
        raw["original_face_match"] = {
            "status": "EXACT_PIXEL_MATCH",
            "combined": None,
            "exact": True,
            "abstention_reason": None,
        }
    elif ref_front is not None:
        orig_res = compare_face_pair(upload_front, ref_front, mode="card_to_card")
        if orig_res.get("photo_b"):
            values.setdefault("portrait", {"ocr": None, "qr": None})["reference"] = orig_res.pop("photo_b")
        orig_res.pop("photo_a", None)
        raw["original_face_match"] = orig_res

    # 2. Embedded QR photo vs Enrolled original QR photo.
    if kind == "aadhaar":
        qr_side = (raw.get("match") or {}).get("qr_source")
        if qr_side == "back" and back_exact and upload_qr_photo is not None:
            raw["qr_original_face_match"] = {
                "status": "EXACT_PIXEL_MATCH",
                "combined": None,
                "exact": True,
                "abstention_reason": None,
            }
            return
        if qr_side == "front" and front_exact and upload_qr_photo is not None:
            raw["qr_original_face_match"] = {
                "status": "EXACT_PIXEL_MATCH",
                "combined": None,
                "exact": True,
                "abstention_reason": None,
            }
            return
        ref_qr_source = ref_back if ref_back is not None else ref_front
        if ref_qr_source is None or upload_qr_photo is None:
            return
        from .qr_aadhaar import detect_and_decode_qr, extract_secure_qr_photo

        ref_payload = detect_and_decode_qr(ref_qr_source)
        ref_qr_photo = extract_secure_qr_photo(ref_payload) if ref_payload else None
        if ref_qr_photo is None:
            return
        qr_res = compare_face_pair(upload_qr_photo, ref_qr_photo, mode="qr_to_qr")
        ref_qr_thumb = qr_res.pop("photo_b", None) or _encode_thumbnail_data_url(ref_qr_photo)
        qr_res.pop("photo_a", None)
        if ref_qr_thumb:
            values.setdefault("portrait", {"ocr": None, "qr": None})["reference_qr"] = ref_qr_thumb
        raw["qr_original_face_match"] = qr_res
    else:
        if front_exact and upload_qr_photo is not None:
            raw["qr_original_face_match"] = {
                "status": "EXACT_PIXEL_MATCH",
                "combined": None,
                "exact": True,
                "abstention_reason": None,
            }
            return
        if ref_front is None or upload_qr_photo is None:
            return
        from . import pan_qr_adapter

        ref_qr = pan_qr_adapter.decode(ref_front, debug_qr=False)
        ref_qr_photo = _decode_photo_bytes(ref_qr.photo_bytes)
        if ref_qr_photo is None:
            return
        qr_res = compare_face_pair(upload_qr_photo, ref_qr_photo, mode="qr_to_qr")
        ref_qr_thumb = qr_res.pop("photo_b", None) or _encode_thumbnail_data_url(ref_qr_photo)
        qr_res.pop("photo_a", None)
        if ref_qr_thumb:
            values.setdefault("portrait", {"ocr": None, "qr": None})["reference_qr"] = ref_qr_thumb
        raw["qr_original_face_match"] = qr_res


def _portrait_preview(raw, front, qr_photo, kind):
    import cv2

    from .face_compare import _encode_thumbnail_data_url
    from .pan_photo import detect_pan_card_photo

    face = (raw.get("photo") or {}).get("face_match") or raw.get("photo_match") or {}
    printed = face.get("card_photo")
    source = "Aligned printed face" if printed else None
    if not printed and front is not None:
        try:
            crop, _ = detect_pan_card_photo(front)
        except cv2.error:
            crop = None
        if crop is None and kind == "aadhaar" and (raw.get("sides") or {}).get("front") == "FRONT":
            h, w = front.shape[:2]
            if w > h:
                crop = front[int(h * 0.22):int(h * 0.65), int(w * 0.08):int(w * 0.30)]
                source = "Expected portrait area"
        printed = _encode_thumbnail_data_url(crop)
        if printed and not source:
            source = "Detected portrait area"
    return {
        "ocr": printed,
        "qr": face.get("qr_photo") or _encode_thumbnail_data_url(qr_photo),
        "ocr_source": source,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipe", action="store_true")
    parser.add_argument("--with-refs", action="store_true")
    parser.add_argument("--ref-text-only", action="store_true")
    parser.add_argument("--front", type=Path)
    parser.add_argument("--back", type=Path)
    parser.add_argument("--doc-type", choices=["pan", "aadhaar"])
    args = parser.parse_args(argv)

    def error(message):
        print(json.dumps({"error": message}))
        return 2

    try:
        ref_front_bytes = ref_back_bytes = None
        ref_flags: dict = {}
        if args.pipe:
            os.environ["FORGECATCH_PIPE"] = "1"
            if sys.platform == "linux":
                import resource

                resource.setrlimit(resource.RLIMIT_CPU, (110, 115))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
            if args.ref_text_only:
                chunks = _read_framed_chunks(sys.stdin.buffer)
                ref_front_bytes = chunks[0] or None if len(chunks) > 0 else None
                ref_back_bytes = chunks[1] or None if len(chunks) > 1 else None
                import cv2

                cv2.setNumThreads(2)
                ref_front_img = _decode_ref_bytes(ref_front_bytes)
                ref_back_img = _decode_ref_bytes(ref_back_bytes)
                extracted, _, _ = _extract_reference_values(
                    args.doc_type, ref_front_img, ref_back_img
                )
                print(json.dumps({"reference_values": extracted}, allow_nan=False))
                return 0
            if args.with_refs:
                chunks = _read_framed_chunks(sys.stdin.buffer)
                front = chunks[0]
                back = chunks[1] or None
                ref_front_bytes = chunks[2] or None if len(chunks) > 2 else None
                ref_back_bytes = chunks[3] or None if len(chunks) > 3 else None
                if len(chunks) > 4 and chunks[4]:
                    ref_flags = json.loads(chunks[4].decode("utf-8"))
            else:
                data = sys.stdin.buffer.read(20 * 1024**2 + 4)
                split = 4 + int.from_bytes(data[:4], "big")
                front, back = data[4:split], data[split:] or None
        else:
            if args.doc_type == "aadhaar" and not args.back:
                return error("Aadhaar requires two images.")
            if args.doc_type == "pan" and args.back:
                return error("PAN requires only one image.")
            front = args.front.read_bytes()
            back = args.back.read_bytes() if args.back else None
        import cv2

        cv2.setNumThreads(2)
        from .api import (
            _decode_uploaded_image,
            _run_single_extract,
            _verify_aadhaar_images,
        )
        from .evidence import comparison_values, minimize

        upload_front_img = None
        upload_qr_photo = None
        if args.doc_type == "aadhaar" or back:
            a = _decode_uploaded_image(front, None)[0]
            b = _decode_uploaded_image(back, None)[0] if back else None
            upload_front_img = a
            raw = _verify_aadhaar_images(
                a, b, ocr_backend=None, debug_qr=False, return_internal=args.pipe
            )
            upload_qr_photo = raw.pop("_qr_photo_bgr", None)
        else:
            raw = _run_single_extract(
                front, None, ocr_backend=None, debug_qr=False, return_internal=args.pipe
            )
            qr_photo_bytes = raw.pop("_qr_photo_bytes", None)
            upload_qr_photo = _decode_photo_bytes(qr_photo_bytes)

        values = comparison_values(raw) if args.pipe else {}
        if args.pipe:
            if upload_front_img is None:
                upload_front_img = _decode_uploaded_image(front, None)[0]
            portraits = _portrait_preview(raw, upload_front_img, upload_qr_photo, args.doc_type)
            if portraits["ocr"] or portraits["qr"]:
                values["portrait"] = portraits
            if ref_front_bytes or ref_back_bytes or ref_flags:
                ref_front_img = _decode_ref_bytes(ref_front_bytes)
                ref_back_img = _decode_ref_bytes(ref_back_bytes)
                if upload_front_img is None:
                    upload_front_img = _decode_uploaded_image(front, None)[0]
                if os.getenv("LOCAL_REFERENCE_TEXT") == "1":
                    try:
                        _fill_reference_text(
                            args.doc_type, raw, values, ref_front_img, ref_back_img, ref_flags
                        )
                    except (ValueError, RuntimeError, KeyError, OSError):
                        pass
                try:
                    _compare_reference_portraits(
                        args.doc_type,
                        upload_front_img,
                        upload_qr_photo,
                        ref_front_img,
                        ref_back_img,
                        ref_flags,
                        raw,
                        values,
                    )
                except (ValueError, RuntimeError, KeyError, OSError):
                    pass

        output = minimize(raw)
        if args.pipe:
            output["review_values"] = values
        print(json.dumps(output, allow_nan=False))
        return 0
    except Exception as exc:
        if getattr(exc, "status_code", None) in (400, 422):
            return error("Check document type.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
