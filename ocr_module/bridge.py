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


def _process_request(
    *,
    doc_type: str,
    front: bytes,
    back: bytes | None,
    ref_front_bytes: bytes | None,
    ref_back_bytes: bytes | None,
    ref_flags: dict,
    pipe: bool,
    ref_text_only: bool,
    local_ref_text: bool,
) -> tuple[int, dict]:
    import cv2

    cv2.setNumThreads(2)
    if ref_text_only:
        ref_front_img = _decode_ref_bytes(ref_front_bytes)
        ref_back_img = _decode_ref_bytes(ref_back_bytes)
        extracted, _, _ = _extract_reference_values(
            doc_type, ref_front_img, ref_back_img
        )
        return 0, {"reference_values": extracted}

    from .api import (
        _decode_uploaded_image,
        _run_single_extract,
        _verify_aadhaar_images,
    )
    from .evidence import comparison_values, minimize

    upload_front_img = None
    upload_qr_photo = None
    if doc_type == "aadhaar" or back:
        a = _decode_uploaded_image(front, None)[0]
        b = _decode_uploaded_image(back, None)[0] if back else None
        upload_front_img = a
        raw = _verify_aadhaar_images(
            a, b, ocr_backend=None, debug_qr=False, return_internal=pipe
        )
        upload_qr_photo = raw.pop("_qr_photo_bgr", None)
    else:
        raw = _run_single_extract(
            front, None, ocr_backend=None, debug_qr=False, return_internal=pipe
        )
        upload_front_img = raw.pop("_front_image", None)
        qr_photo_bytes = raw.pop("_qr_photo_bytes", None)
        upload_qr_photo = _decode_photo_bytes(qr_photo_bytes)

    values = comparison_values(raw) if pipe else {}
    if pipe:
        if upload_front_img is None:
            upload_front_img = _decode_uploaded_image(front, None)[0]
        portraits = _portrait_preview(raw, upload_front_img, upload_qr_photo, doc_type)
        if portraits["ocr"] or portraits["qr"]:
            values["portrait"] = portraits
        if ref_front_bytes or ref_back_bytes or ref_flags:
            ref_front_img = _decode_ref_bytes(ref_front_bytes)
            ref_back_img = _decode_ref_bytes(ref_back_bytes)
            if local_ref_text:
                try:
                    _fill_reference_text(
                        doc_type, raw, values, ref_front_img, ref_back_img, ref_flags
                    )
                except (ValueError, RuntimeError, KeyError, OSError):
                    pass
            try:
                _compare_reference_portraits(
                    doc_type,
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
    if pipe:
        output["review_values"] = values
    return 0, output


def _read_exact(stream, size: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            if not buf:
                return None
            raise EOFError("Truncated framed stream.")
        buf.extend(chunk)
    return bytes(buf)


def _read_frame_request(stream, max_total: int = 44 * 1024 * 1024 + 1024) -> list[bytes] | None:
    header = _read_exact(stream, 4)
    if header is None:
        return None
    count = int.from_bytes(header, "big")
    if count < 1 or count > 8:
        raise ValueError("Invalid frame count.")
    chunks: list[bytes] = []
    total = 4
    for _ in range(count):
        len_raw = _read_exact(stream, 4)
        if len_raw is None:
            raise EOFError("Truncated chunk header.")
        size = int.from_bytes(len_raw, "big")
        total += 4 + size
        if size < 0 or total > max_total:
            raise ValueError("Frame size limit exceeded.")
        body = _read_exact(stream, size) if size else b""
        if body is None:
            raise EOFError("Truncated chunk body.")
        chunks.append(body)
    return chunks


def _write_frame_response(proto_out, payload: dict) -> None:
    raw = json.dumps(payload, allow_nan=False).encode("utf-8")
    proto_out.write(len(raw).to_bytes(4, "big") + raw)
    proto_out.flush()


def _warmup_models() -> None:
    import cv2

    cv2.setNumThreads(2)
    try:
        from .ocr_engine import _get_paddle_backend

        _get_paddle_backend("en")._load()
    except Exception:
        pass
    try:
        from .face_compare import _load_local_models, load_face_config

        _load_local_models(load_face_config())
    except Exception:
        pass


def _serve_loop() -> int:
    os.environ["FORGECATCH_PIPE"] = "1"
    if sys.platform == "linux":
        import resource

        # Do not set cumulative RLIMIT_CPU in a resident worker; parent enforces per-request timeouts.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))

    # Isolate the binary response pipe from any stray Python or C++ stdout output.
    proto_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)
    stdin_buf = sys.stdin.buffer

    try:
        while True:
            chunks = _read_frame_request(stdin_buf)
            if chunks is None:
                return 0
            try:
                meta = json.loads(chunks[0].decode("utf-8"))
                op = meta.get("op")
                if op == "shutdown":
                    _write_frame_response(proto_out, {"code": 0, "payload": {"ok": True}})
                    return 0
                if op == "warmup":
                    _warmup_models()
                    _write_frame_response(proto_out, {"code": 0, "payload": {"ok": True}})
                    continue
                if op == "ref_text":
                    doc_type = meta.get("doc_type")
                    if doc_type not in ("pan", "aadhaar"):
                        _write_frame_response(proto_out, {"code": 2, "payload": {"error": "Check document type."}})
                        continue
                    ref_front_bytes = chunks[1] or None if len(chunks) > 1 else None
                    ref_back_bytes = chunks[2] or None if len(chunks) > 2 else None
                    code, payload = _process_request(
                        doc_type=doc_type,
                        front=b"",
                        back=None,
                        ref_front_bytes=ref_front_bytes,
                        ref_back_bytes=ref_back_bytes,
                        ref_flags={},
                        pipe=True,
                        ref_text_only=True,
                        local_ref_text=False,
                    )
                    _write_frame_response(proto_out, {"code": code, "payload": payload})
                    continue
                if op == "verify":
                    doc_type = meta.get("doc_type")
                    if doc_type not in ("pan", "aadhaar"):
                        _write_frame_response(proto_out, {"code": 2, "payload": {"error": "Check document type."}})
                        continue
                    front = chunks[1] if len(chunks) > 1 else b""
                    back = (chunks[2] or None) if len(chunks) > 2 else None
                    ref_front_bytes = (chunks[3] or None) if len(chunks) > 3 else None
                    ref_back_bytes = (chunks[4] or None) if len(chunks) > 4 else None
                    ref_flags = (
                        json.loads(chunks[5].decode("utf-8"))
                        if len(chunks) > 5 and chunks[5]
                        else {}
                    )
                    code, payload = _process_request(
                        doc_type=doc_type,
                        front=front,
                        back=back,
                        ref_front_bytes=ref_front_bytes,
                        ref_back_bytes=ref_back_bytes,
                        ref_flags=ref_flags,
                        pipe=True,
                        ref_text_only=False,
                        local_ref_text=bool(meta.get("local_ref_text", True)),
                    )
                    _write_frame_response(proto_out, {"code": code, "payload": payload})
                    continue
                _write_frame_response(proto_out, {"code": 2, "payload": {"error": "Unsupported op."}})
            except Exception as exc:
                if getattr(exc, "status_code", None) in (400, 422):
                    _write_frame_response(proto_out, {"code": 2, "payload": {"error": "Check document type."}})
                else:
                    _write_frame_response(proto_out, {"code": 1, "payload": {"error": "Processing failed."}})
    except (EOFError, BrokenPipeError, OSError):
        return 0
    finally:
        try:
            proto_out.close()
        except OSError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipe", action="store_true")
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--with-refs", action="store_true")
    parser.add_argument("--ref-text-only", action="store_true")
    parser.add_argument("--front", type=Path)
    parser.add_argument("--back", type=Path)
    parser.add_argument("--doc-type", choices=["pan", "aadhaar"])
    args = parser.parse_args(argv)

    def error(message):
        print(json.dumps({"error": message}))
        return 2

    if args.server:
        return _serve_loop()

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
                front = b""
                back = None
            elif args.with_refs:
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

        code, output = _process_request(
            doc_type=args.doc_type,
            front=front,
            back=back,
            ref_front_bytes=ref_front_bytes,
            ref_back_bytes=ref_back_bytes,
            ref_flags=ref_flags,
            pipe=args.pipe,
            ref_text_only=args.ref_text_only,
            local_ref_text=os.getenv("LOCAL_REFERENCE_TEXT") == "1",
        )
        print(json.dumps(output, allow_nan=False))
        return code
    except Exception as exc:
        if getattr(exc, "status_code", None) in (400, 422):
            return error("Check document type.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
