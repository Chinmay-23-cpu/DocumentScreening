"""Private local enrollment registry for original PAN and Aadhaar reference images."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .ssim_preprocessing import decode, digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = ROOT / ".local" / "references"
PROFILES = ("pan", "aadhaar_front", "aadhaar_back")


def store_dir() -> Path:
    env = os.getenv("SCREENING_REFERENCE_DIR")
    return Path(env).resolve() if env else DEFAULT_STORE.resolve()


def _index_path(root: Path | None = None) -> Path:
    return (root or store_dir()) / "index.json"


def _ensure_dirs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for profile in PROFILES:
        sub = root / profile
        sub.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(sub, 0o700)
        except OSError:
            pass


def _load_index(root: Path | None = None) -> dict:
    path = _index_path(root)
    if not path.is_file():
        return {"version": 1, "entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("Invalid reference enrollment index.")
    return data


def _save_index(data: dict, root: Path) -> None:
    _ensure_dirs(root)
    path = _index_path(root)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enroll_image(
    profile: str,
    raw_bytes: bytes,
    *,
    group_id: str | None = None,
    label: str | None = None,
    root: Path | None = None,
) -> dict:
    """Validate and enroll one original reference image under private permissions."""
    if profile not in PROFILES:
        raise ValueError(f"Profile must be one of: {', '.join(PROFILES)}.")
    base = (root or store_dir()).resolve()
    _ensure_dirs(base)
    image, fmt = decode(raw_bytes)
    ext = ".png" if fmt == "PNG" else ".jpg"
    entry_id = "REF-" + uuid4().hex[:10].upper()
    rel = Path(profile) / f"{entry_id}{ext}"
    dest = base / rel
    if fmt in {"PNG", "JPEG"}:
        dest.write_bytes(raw_bytes)
    else:
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Failed to encode reference image as PNG.")
        dest.write_bytes(buf.tobytes())
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass
    data = _load_index(base)
    gid = group_id or ("GRP-" + uuid4().hex[:8].upper())
    record = {
        "id": entry_id,
        "profile": profile,
        "group_id": gid,
        "label": (label or "").strip()[:64] or None,
        "path": rel.as_posix(),
        "file_sha256": _file_sha256(dest),
        "pixel_digest": digest(image),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "enrolled_at": datetime.now(timezone.utc).isoformat(),
    }
    data["entries"].append(record)
    _save_index(data, base)
    return record


def list_entries(profile: str | None = None, *, root: Path | None = None) -> list[dict]:
    entries = _load_index(root)["entries"]
    if profile is not None:
        return [e for e in entries if e.get("profile") == profile]
    return entries


def verify_store(*, root: Path | None = None) -> dict:
    """Verify every enrolled entry exists, matches its SHA-256 digest, and decodes cleanly."""
    base = (root or store_dir()).resolve()
    entries = _load_index(base)["entries"]
    ok, issues = 0, []
    for entry in entries:
        path = (base / entry["path"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            issues.append({"id": entry["id"], "issue": "missing_file"})
            continue
        if _file_sha256(path) != entry.get("file_sha256"):
            issues.append({"id": entry["id"], "issue": "sha256_mismatch"})
            continue
        try:
            image, _ = decode(path.read_bytes())
        except ValueError:
            issues.append({"id": entry["id"], "issue": "decode_failed"})
            continue
        if digest(image) != entry.get("pixel_digest"):
            issues.append({"id": entry["id"], "issue": "pixel_digest_mismatch"})
            continue
        ok += 1
    return {"total": len(entries), "verified": ok, "issues": issues}


def remove_entry(entry_id: str, *, root: Path | None = None) -> bool:
    base = (root or store_dir()).resolve()
    data = _load_index(base)
    kept, removed = [], []
    for entry in data["entries"]:
        if entry.get("id") == entry_id:
            removed.append(entry)
        else:
            kept.append(entry)
    if not removed:
        return False
    for entry in removed:
        path = (base / entry["path"]).resolve()
        if path.is_relative_to(base) and path.is_file():
            path.unlink()
    data["entries"] = kept
    _save_index(data, base)
    return True


def load_enrolled_images(profile: str, *, root: Path | None = None) -> list[tuple[np.ndarray, str, str]]:
    """Return (bgr_image, group_id, pixel_digest) for verified entries of a profile."""
    if profile not in PROFILES:
        return []
    base = (root or store_dir()).resolve()
    if not _index_path(base).is_file():
        return []
    results = []
    for entry in list_entries(profile, root=base):
        path = (base / entry["path"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            continue
        raw = path.read_bytes()
        if _file_sha256(path) != entry.get("file_sha256"):
            continue
        image, _ = decode(raw)
        px = digest(image)
        if px != entry.get("pixel_digest"):
            continue
        results.append((image, str(entry["group_id"]), px))
    return results
