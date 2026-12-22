"""Normalize mismatched PNG/JPEG extensions in ssim_dataset without altering pixels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "ssim_dataset"
EXT_BY_FORMAT = {"PNG": ".png", "JPEG": ".jpg"}
ALLOWED_BY_FORMAT = {"PNG": {".png"}, "JPEG": {".jpg", ".jpeg"}}


def find_mismatches(root: Path) -> list[tuple[Path, Path, str]]:
    fixes: list[tuple[Path, Path, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        with Image.open(path) as im:
            fmt = im.format
        if fmt not in EXT_BY_FORMAT:
            continue
        if path.suffix.lower() not in ALLOWED_BY_FORMAT[fmt]:
            target = path.with_suffix(EXT_BY_FORMAT[fmt])
            fixes.append((path, target, fmt))
    return fixes


def apply_fixes(root: Path, fixes: list[tuple[Path, Path, str]]) -> dict[str, str]:
    rename_map: dict[str, str] = {}
    for src, dst, _fmt in fixes:
        if dst.exists():
            raise FileExistsError(f"Target already exists: {dst}")
        rename_map[src.relative_to(root).as_posix()] = dst.relative_to(root).as_posix()
    for src, dst, _fmt in fixes:
        src.rename(dst)
    manifest = root / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    updated = 0
    for row in rows:
        for col in ("image_path", "reference_path"):
            old = row.get(col, "")
            if old in rename_map:
                row[col] = rename_map[old]
                updated += 1
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Renamed {len(fixes)} files and updated {updated} manifest path entries.")
    return rename_map


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--apply", action="store_true", help="Rename files and update manifest.csv")
    args = parser.parse_args()
    fixes = find_mismatches(args.root)
    if not fixes:
        print("No extension mismatches found.")
        return 0
    for src, dst, fmt in fixes:
        print(f"  {src.relative_to(args.root)} -> {dst.relative_to(args.root)} (actual format: {fmt})")
    if not args.apply:
        print(f"Dry run: {len(fixes)} files would be renamed. Re-run with --apply.")
        return 0
    apply_fixes(args.root, fixes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
