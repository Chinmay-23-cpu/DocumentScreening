"""Generate synthetic dummy Aadhaar and PAN card images for tests (fabricated data only)."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

from ocr_module.aadhaar_extractor import verhoeff_checksum_digit

DATA_DIR = Path(__file__).parent / "data"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/gnu-free/FreeSansBold.ttf",
            "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
            "/usr/share/fonts/gnu-free/FreeSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_secure_qr_payload(
    *,
    reference_id: str,
    name: str,
    dob: str,
    gender: str,
    email_mobile_status: str = "0",
    version: str | None = None,
    last_4_mobile: str | None = None,
    include_ff_in_photo: bool = True,
) -> str:
    """Build a UIDAI-compliant gzip-compressed base-10 integer Secure QR payload.

    Embeds dummy JPEG2000-like bytes containing 0xFF bytes and a dummy 256-byte signature
    to verify the parser stops splitting after the text fields.
    """
    fields: list[str] = []
    if version is not None:
        fields.append(version)
    fields.extend([
        email_mobile_status,
        reference_id,
        name,
        dob,
        gender,
        "S/O Test Guardian",  # careof
        "Bengaluru Urban",  # district
        "Near Park",  # landmark
        "12A",  # house
        "Indiranagar",  # location
        "560038",  # pincode
        "Indiranagar PO",  # postoffice
        "Karnataka",  # state
        "100 Feet Road",  # street
        "Bengaluru East",  # subdistrict
        "Bengaluru",  # vtc
    ])
    if version is not None and last_4_mobile is not None:
        fields.append(last_4_mobile)

    text_blob = b"".join(f.encode("ISO-8859-1") + b"\xff" for f in fields)
    # Deliberate 0xFF bytes inside photo section to ensure naive split(b"\xff") breaks.
    photo_stub = b"\x00\x00\x00\x0cjP  \xff\x4f\xff\x51\xde\xad\xff\xd9" if include_ff_in_photo else b""
    signature_stub = bytes([0xAA]) * 256
    raw = text_blob + photo_stub + signature_stub

    # Compress with gzip header (wbits=31 == 16 + MAX_WBITS).
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz = comp.compress(raw) + comp.flush()
    return str(int.from_bytes(gz, byteorder="big"))


def _render_qr(payload: str, size: int) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=4,
        border=3,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return img.resize((size, size), resample=Image.NEAREST)


def _draw_text_with_box(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = (20, 24, 32),
) -> list[int]:
    draw.text(pos, text, font=font, fill=fill)
    bbox = draw.textbbox(pos, text, font=font)
    return [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]


def _draw_dummy_portrait(img: Image.Image, box: tuple[int, int, int, int]) -> None:
    arr = np.asarray(img).copy()
    x1, y1, x2, y2 = box
    # Textured background + simple geometric silhouette (no real face photo).
    cv2.rectangle(arr, (x1, y1), (x2, y2), (205, 215, 230), -1)
    cx = (x1 + x2) // 2
    head_cy = y1 + int((y2 - y1) * 0.36)
    cv2.circle(arr, (cx, head_cy), max(12, (x2 - x1) // 5), (120, 95, 80), -1)
    cv2.ellipse(
        arr,
        (cx, y2 - 6),
        ((x2 - x1) // 3, int((y2 - y1) * 0.35)),
        0,
        180,
        360,
        (60, 80, 125),
        -1,
    )
    cv2.rectangle(arr, (x1, y1), (x2, y2), (55, 65, 80), 2)
    img.paste(Image.fromarray(arr))


def _create_aadhaar_card(
    out_path: Path,
    *,
    uid_prefix11: str,
    name: str,
    dob_label_text: str,
    gender_text: str,
    vid_text: str | None,
    qr_payload: str | None,
) -> dict[str, Any]:
    check_digit = verhoeff_checksum_digit(uid_prefix11)
    uid = f"{uid_prefix11}{check_digit}"
    uid_grouped = f"{uid[:4]} {uid[4:8]} {uid[8:]}"

    width, height = 1000, 620
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Decorative header bands.
    draw.rectangle([0, 0, width, 16], fill=(235, 130, 52))
    draw.rectangle([0, 16, width, 32], fill=(255, 255, 255))
    draw.rectangle([0, 32, width, 48], fill=(38, 138, 72))

    f_hdr = _load_font(26, bold=True)
    f_sub = _load_font(18, bold=False)
    f_body = _load_font(24, bold=True)
    f_uid = _load_font(34, bold=True)
    f_small = _load_font(18, bold=False)

    tokens: list[dict[str, Any]] = []

    def emit(pos: tuple[int, int], text: str, font: Any, conf: float = 0.97) -> None:
        bbox = _draw_text_with_box(draw, pos, text, font)
        tokens.append({"text": text, "conf": conf, "bbox": bbox})

    emit((240, 62), "Government of India", f_hdr)
    emit((240, 96), "Unique Identification Authority of India", f_sub)
    draw.line([(20, 132), (width - 20, 132)], fill=(190, 198, 210), width=2)

    _draw_dummy_portrait(img, (40, 160, 200, 360))

    emit((230, 185), name, f_body)
    emit((230, 235), dob_label_text, f_body)
    emit((230, 285), gender_text, f_body)
    emit((230, 420), uid_grouped, f_uid)
    if vid_text:
        emit((230, 472), f"VID : {vid_text}", f_small)

    draw.rectangle([0, height - 48, width, height], fill=(242, 244, 247))
    draw.line([(0, height - 48), (width, height - 48)], fill=(180, 40, 40), width=3)
    emit((300, height - 36), "Mera Aadhaar, Meri Pehchan", f_small)

    if qr_payload is not None:
        qr_size = 330
        qr_img = _render_qr(qr_payload, qr_size)
        img.paste(qr_img, (width - qr_size - 28, 150))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return {
        "image": out_path.name,
        "uid": uid,
        "last4": uid[-4:],
        "tokens": tokens,
    }


def _create_pan_card(out_path: Path) -> dict[str, Any]:
    width, height = 1000, 620
    img = Image.new("RGB", (width, height), (218, 234, 248))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 108], fill=(35, 92, 150))
    f_hdr = _load_font(26, bold=True)
    f_label = _load_font(18, bold=False)
    f_body = _load_font(26, bold=True)
    f_pan = _load_font(34, bold=True)

    tokens: list[dict[str, Any]] = []

    def emit(
        pos: tuple[int, int],
        text: str,
        font: Any,
        fill: tuple[int, int, int] = (18, 24, 34),
        conf: float = 0.97,
    ) -> None:
        bbox = _draw_text_with_box(draw, pos, text, font, fill=fill)
        tokens.append({"text": text, "conf": conf, "bbox": bbox})

    emit((36, 22), "INCOME TAX DEPARTMENT", f_hdr, fill=(255, 255, 255))
    emit((690, 22), "GOVT. OF INDIA", f_hdr, fill=(255, 255, 255))
    emit((270, 66), "Permanent Account Number Card", _load_font(22, bold=False), fill=(235, 242, 250))

    # Photo region on left.
    _draw_dummy_portrait(img, (44, 150, 228, 375))

    # PAN number and separate-line Name / Father's Name labels.
    emit((290, 148), "ABCPS1234K", f_pan)
    emit((290, 220), "Name", f_label)
    emit((290, 250), "PRIYA SHARMA", f_body)
    emit((290, 310), "Father's Name", f_label)
    emit((290, 340), "RAJESH SHARMA", f_body)
    emit((44, 420), "Date of Birth", f_label)
    emit((44, 452), "22/03/1995", f_body)

    # Signature strip box at lower right.
    sig_box = (360, 445, 760, 535)
    draw.rectangle(sig_box, fill=(252, 252, 252), outline=(70, 82, 100), width=2)
    pts = [
        (395, 502),
        (430, 468),
        (465, 508),
        (510, 472),
        (555, 498),
        (615, 476),
        (680, 500),
        (725, 488),
    ]
    draw.line(pts, fill=(25, 35, 70), width=4)
    emit((510, 546), "Signature", f_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return {
        "image": out_path.name,
        "photo_box": [44, 150, 228, 375],
        "sig_box": list(sig_box),
        "tokens": tokens,
    }


def generate_all(output_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Generate all dummy test cards and write their OCR fixture manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean Aadhaar with V2 Secure QR matching OCR.
    uid1_prefix = "23456789012"
    uid1_last4 = f"{uid1_prefix}{verhoeff_checksum_digit(uid1_prefix)}"[-4:]
    qr_clean = build_secure_qr_payload(
        reference_id=f"{uid1_last4}20240101123045123",
        name="AARAV MEHTA",
        dob="14-05-1992",
        gender="M",
        email_mobile_status="0",
        version="V2",
        last_4_mobile="4321",
    )
    aadhaar_clean = _create_aadhaar_card(
        output_dir / "aadhaar_secure_clean.png",
        uid_prefix11=uid1_prefix,
        name="AARAV MEHTA",
        dob_label_text="DOB: 14/05/1992",
        gender_text="MALE",
        vid_text="9123 4567 8901 2345",
        qr_payload=qr_clean,
    )

    # 2. Tampered Aadhaar where printed name and DOB differ from Secure QR payload.
    qr_mismatch = build_secure_qr_payload(
        reference_id=f"{uid1_last4}20240101123045123",
        name="AARAV MEHTA",
        dob="14-05-1992",
        gender="M",
        email_mobile_status="0",
        version=None,  # standard 16-field layout
    )
    aadhaar_mismatch = _create_aadhaar_card(
        output_dir / "aadhaar_secure_mismatch.png",
        uid_prefix11=uid1_prefix,
        name="ROHAN VERMA",
        dob_label_text="DOB: 29/11/1988",
        gender_text="MALE",
        vid_text=None,
        qr_payload=qr_mismatch,
    )

    # 3. Year-of-Birth Aadhaar with legacy XML QR.
    uid2_prefix = "34567890123"
    uid2 = f"{uid2_prefix}{verhoeff_checksum_digit(uid2_prefix)}"
    xml_payload = (
        f'<PrintLetterBarcodeData uid="{uid2}" name="MEERA NAIR" '
        f'gender="F" yob="1990" />'
    )
    aadhaar_xml = _create_aadhaar_card(
        output_dir / "aadhaar_xml_yob.png",
        uid_prefix11=uid2_prefix,
        name="MEERA NAIR",
        dob_label_text="Year of Birth: 1990",
        gender_text="FEMALE",
        vid_text=None,
        qr_payload=xml_payload,
    )

    # 4. Synthetic PAN card.
    pan_clean = _create_pan_card(output_dir / "pan_clean.png")

    manifest = {
        "aadhaar_secure_clean": aadhaar_clean,
        "aadhaar_secure_mismatch": aadhaar_mismatch,
        "aadhaar_xml_yob": aadhaar_xml,
        "pan_clean": pan_clean,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    generate_all()
    print(f"Generated synthetic test samples in {DATA_DIR}")
