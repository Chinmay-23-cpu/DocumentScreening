"""Helper to build fabricated OPANqr v2 QR payloads signed with a throwaway test key.

Used solely by tests/pan/. Never edits third_party/OPANqr; copies it into a temp
directory and patches ECC_KEY_1 in that copy only.
"""

from __future__ import annotations

import base64
import io
import shutil
import struct
import zlib
from hashlib import sha384
from pathlib import Path

from ecdsa import NIST384p, SigningKey
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
OPANQR_SRC_DIR = REPO_ROOT / "third_party" / "OPANqr"


def pack_bits_13_to_decimal(data: bytes) -> str:
    """Inverse of OPANqr BitUnpacker.bit_unpack(int(s), 13)."""
    total_bits = len(data) * 8
    num_chunks = (total_bits + 12) // 13
    bit_int = int.from_bytes(data, byteorder="little")
    chunks: list[str] = []
    for i in range(num_chunks):
        val = (bit_int >> (i * 13)) & 0x1FFF
        chunks.append(f"{val:04d}")
    return "".join(chunks)


def make_test_webp(width: int = 96, height: int = 120, color: tuple[int, int, int] = (200, 210, 225)) -> bytes:
    """Create a valid synthetic WebP portrait image (no real person data)."""
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    # Simple synthetic avatar silhouette.
    draw.ellipse((width * 0.28, height * 0.14, width * 0.72, height * 0.56), fill=(180, 145, 120))
    draw.rectangle((width * 0.16, height * 0.60, width * 0.84, height * 0.98), fill=(55, 80, 125))
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=85)
    return buf.getvalue()


def _encode_inner_block(control_type: int, data: bytes) -> bytes:
    """Encode PAN_INNER_BLOCK_STRUCT matching BitsSwapped(BitStruct(...))."""
    exceed = 1 if len(data) >= 256 else 0
    character_set = 2  # Text
    # BitsSwapped reverses bit order inside the single metadata byte:
    # Logical fields: control_type (3 bits) | exceed_length_flag (1 bit) | character_set (4 bits)
    meta_logical = ((control_type & 0x07) << 5) | ((exceed & 0x01) << 4) | (character_set & 0x0F)
    meta_swapped = int(f"{meta_logical:08b}"[::-1], 2)
    length_bytes = struct.pack(">H", len(data)) if exceed else struct.pack(">B", len(data))
    return bytes([meta_swapped]) + length_bytes + data


def _build_ecc_key_b64(signing_key: SigningKey) -> str:
    """Encode verifying key in OPANqr's ECC_KEY_STRUCT base64 format."""
    vk_bytes = signing_key.verifying_key.to_string()  # 96 bytes for NIST384p
    curve_oid = b"1.3.132.0.34"
    key_payload = b"\x04\x61" + vk_bytes  # 2-byte prefix skipped by verifier.py (key[2:])
    blob = (
        b"\x03\x01"
        + b"\x00\x03"
        + b"ECC"
        + b"\x00\x00\x00\x00\x00"
        + struct.pack(">H", len(curve_oid))
        + curve_oid
        + struct.pack(">H", len(key_payload))
        + key_payload
    )
    return base64.b64encode(blob).decode("ascii")


def make_patched_opanqr_copy(tmp_path: Path) -> tuple[Path, SigningKey]:
    """Copy third_party/OPANqr into tmp_path and patch ONLY the copy's ECC_KEY_1."""
    sk = SigningKey.generate(curve=NIST384p, hashfunc=sha384)
    key_b64 = _build_ecc_key_b64(sk)

    copy_dir = tmp_path / "OPANqr_test_copy"
    shutil.copytree(OPANQR_SRC_DIR, copy_dir, ignore=shutil.ignore_patterns(".git", "__pycache__"))

    values_py = copy_dir / "constants" / "values.py"
    src = values_py.read_text(encoding="utf-8")
    marker = "ECC_KEY_1 = ("
    start = src.index(marker)
    end = src.index("\n", src.index(")", start))
    replacement = f'ECC_KEY_1 = "{key_b64}"'
    values_py.write_text(src[:start] + replacement + src[end:], encoding="utf-8")
    return copy_dir / "main.py", sk


def build_signed_v2_qr_string(
    signing_key: SigningKey,
    *,
    pan: str = "ABCPS1234K",
    name: str = "PRIYA SHARMA",
    fname: str = "RAJESH SHARMA",
    dob: str = "22/03/1995",
    webp_bytes: bytes | None = None,
    include_unknown_blob_in_part1: bool = True,
    tamper_signature: bool = False,
) -> str:
    """Build a valid OPANqr v2 decimal QR string (optionally with tampered signature)."""
    img_data = bytearray(webp_bytes if webp_bytes is not None else make_test_webp())
    # OPANqr ImageProcessor reads RIFF size from image_bytes[2:6] and writes
    # RIFF + image_bytes[2:6] + WEBP + b"VP8 " + image_bytes[16:].
    if len(img_data) >= 16:
        img_data[2:6] = img_data[4:8]
    image_blob = struct.pack(">H", 0x0102) + bytes(img_data)

    # PII entries use OPANqr's positional regex: b"\x08\x02" + len_byte + utf8 payload
    def _pii_item(val: str) -> bytes:
        enc = val.encode("utf-8")
        return b"\x08\x02" + bytes([len(enc)]) + enc

    pii_raw = b"\x00\x04" + _pii_item(pan) + _pii_item(name) + _pii_item(fname) + _pii_item(dob)
    pii_blob = struct.pack(">H", 0x0302) + zlib.compress(pii_raw)

    # Mirror real-card block layout: part 1 = image (+ optional unknown blob), part 2 = PII.
    blocks_1 = [_encode_inner_block(5, image_blob)]
    if include_unknown_blob_in_part1:
        unknown_blob = struct.pack(">H", 0x0301) + b"\x00\x01\x02\x03"
        blocks_1.append(_encode_inner_block(5, unknown_blob))
    blocks_2 = [_encode_inner_block(5, pii_blob)]

    # Build PAN_OUTER_BLOCK_STRUCT_MESSAGE with version 0x1E (WHITELISTED_VERSION_2 -> ECC_KEY_1).
    message = (
        struct.pack(">B", 3)          # code_type = SingleCode (3)
        + struct.pack(">B", 0)        # reserved_0
        + struct.pack(">I", 0x1E)     # reserved_1 (WHITELISTED_VERSION_2)
        + struct.pack(">B", 0)        # reserved_2
        + struct.pack(">H", 1)        # reserved_3 (<= 6)
        + struct.pack(">B", len(blocks_1))
        + b"".join(blocks_1)
        + struct.pack(">B", len(blocks_2))
        + b"".join(blocks_2)
    )

    sig = bytearray(signing_key.sign(message, hashfunc=sha384))
    if tamper_signature:
        sig[0] ^= 0xFF

    outer = (
        message
        + b"\x01"                           # reserved_4
        + struct.pack(">B", 0)              # signature_scheme = ECC (0)
        + b"\x00\x00"                       # Padding(2)
        + struct.pack(">H", len(sig))       # signature_length
        + bytes(sig)
    )
    return pack_bits_13_to_decimal(outer)
