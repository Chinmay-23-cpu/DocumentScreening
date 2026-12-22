"""CLI to enroll, list, verify, and remove local original reference images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from screening.reference_enrollment import (
    PROFILES,
    enroll_image,
    list_entries,
    remove_entry,
    store_dir,
    verify_store,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=None, help="Override reference store path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    add_p = sub.add_parser("add", help="Enroll a PAN card or Aadhaar front/back pair")
    add_p.add_argument("--profile", choices=PROFILES, help="Single image profile")
    add_p.add_argument("--image", type=Path, help="Single image path")
    add_p.add_argument("--front", type=Path, help="Aadhaar front image path")
    add_p.add_argument("--back", type=Path, help="Aadhaar back image path")
    add_p.add_argument("--group", type=str, default=None, help="Optional shared group ID")
    add_p.add_argument("--label", type=str, default=None, help="Optional non-PII note/label")

    list_p = sub.add_parser("list", help="List enrolled references")
    list_p.add_argument("--profile", choices=PROFILES, default=None)

    sub.add_parser("verify", help="Verify integrity of all enrolled references")

    rm_p = sub.add_parser("remove", help="Remove an enrolled reference by ID")
    rm_p.add_argument("id", help="Reference ID (e.g. REF-XXXXXXXXXX)")

    args = parser.parse_args(argv)
    root = args.store.resolve() if args.store else store_dir()

    if args.cmd == "add":
        gid = args.group or ("GRP-" + uuid4().hex[:8].upper())
        added = []
        if args.front or args.back:
            if not (args.front and args.back):
                parser.error("Provide both --front and --back for an Aadhaar pair.")
            added.append(
                enroll_image("aadhaar_front", args.front.read_bytes(), group_id=gid, label=args.label, root=root)
            )
            added.append(
                enroll_image("aadhaar_back", args.back.read_bytes(), group_id=gid, label=args.label, root=root)
            )
        elif args.profile and args.image:
            added.append(
                enroll_image(args.profile, args.image.read_bytes(), group_id=gid, label=args.label, root=root)
            )
        else:
            parser.error("Specify either (--profile and --image) or (--front and --back).")
        print(json.dumps({"store": str(root), "added": added}, indent=2))
        return 0

    if args.cmd == "list":
        print(json.dumps({"store": str(root), "entries": list_entries(args.profile, root=root)}, indent=2))
        return 0

    if args.cmd == "verify":
        res = verify_store(root=root)
        print(json.dumps({"store": str(root), **res}, indent=2))
        return 0 if not res["issues"] else 1

    if args.cmd == "remove":
        ok = remove_entry(args.id, root=root)
        print(json.dumps({"removed": ok, "id": args.id}))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
