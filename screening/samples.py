"""Bounded decoding and admission of project-owned synthetic pixel arrays."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1] / "samples"
MAX_BYTES = 6 * 1024 * 1024
MAX_PIXELS = 4_000_000


def decode(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("The image exceeds the upload limit or is empty.")
    try:
        with Image.open(BytesIO(data)) as image:
            if (image.format not in {"JPEG", "PNG"} or image.width * image.height > MAX_PIXELS
                    or min(image.size) < 40 or max(image.size) > 3200 or getattr(image, "n_frames", 1) != 1):
                raise ValueError("Supply a single JPEG or PNG within the supported size limits.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The supplied image could not be decoded.") from exc


def pixel_hash(image):
    return sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


@lru_cache(maxsize=1)
def _index():
    return json.loads((ROOT / "index.json").read_text(encoding="utf-8"))


def catalog():
    return [{k: row[k] for k in ("id", "title", "type")} for row in _index()]


def sample_bytes(sample_id):
    for row in _index():
        if row["id"] == sample_id:
            return (ROOT / row["file"]).read_bytes()
    raise KeyError("Unknown sample.")


def identify(data):
    try:
        fingerprint = pixel_hash(decode(data))
    except ValueError:
        return None
    return next((row["id"] for row in _index() if fingerprint == row["sha256"]), None)


def approved(data):
    return identify(data) is not None

