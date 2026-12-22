"""Only this allowlist may cross the process boundary."""

import re
from pathlib import Path


def stage(number):
    import os

    if os.environ.get("FORGECATCH_PIPE") == "1":
        (Path(os.environ["TMPDIR"]) / "stage").write_text(str(number))


AADHAAR_FIELDS = ("name", "dob", "gender", "last4")


def comparison_values(result):
    """Short-lived workstation preview only. Never include address, UID, VID or payload."""

    def clean(key, value):
        if not value:
            return None
        value = " ".join(str(value).split())
        if key == "pincode":
            return value if re.fullmatch(r"[1-9][0-9]{5}", value) else None
        if key == "last4":
            return "•••• " + value if re.fullmatch(r"[0-9]{4}", value) else None
        if key == "name":
            return (
                value
                if len(value) <= 128 and not any(c.isdigit() for c in value)
                else None
            )
        if key == "dob":
            return (
                value
                if re.fullmatch(
                    r"(?:[0-9]{4}|[0-9]{2}[-./][0-9]{2}[-./][0-9]{4}|[0-9]{4}[-./][0-9]{2}[-./][0-9]{2})",
                    value,
                )
                else None
            )
        return value if value in {"MALE", "FEMALE", "TRANSGENDER"} else None

    if result.get("doc_type") == "PAN":
        rows = {}
        qr = (result.get("qr") or {}).get("fields") or {}
        for key, field in (
            ("pan", "pan_number"),
            ("name", "name"),
            ("parent_name", "parent_name"),
            ("dob_or_doi", "dob"),
        ):

            def display(v):
                if key == "pan":
                    return (
                        "•••• " + v[-4:]
                        if isinstance(v, str)
                        and re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", v)
                        else None
                    )
                return clean("dob" if field == "dob" else "name", v)

            rows[key] = {
                "ocr": display(
                    (result.get("fields", {}).get(field) or {}).get("value")
                ),
                "qr": display(qr.get(key)),
            }
        return rows

    printed = result.get("ocr") or {}
    decoded = result.get("qr") or {}
    values = {
        key: dict(ocr=clean(key, printed.get(key)), qr=clean(key, decoded.get(key)))
        for key in AADHAAR_FIELDS
    }
    pin = (result.get("match") or {}).get("fields", {}).get("pincode")
    if pin:
        values["pincode"] = {k: clean("pincode", pin[k]) for k in ("ocr", "qr")}
    for key, item in result.get("additional", {}).items():
        values[key + "_other"] = dict(
            ocr=clean(key, item["ocr"]), qr=clean(key, item["qr"])
        )
    return values


def comparison_metadata(result):
    """Allowlisted measurements only. Safe for a saved review."""
    fields = (result.get("match") or {}).get("fields", {})
    source = result.get("qr") or {}
    rows = {}
    for key in (*AADHAAR_FIELDS, "pincode"):
        if key == "pincode" and key not in fields:
            continue
        item = fields.get(key, {})
        rows[key] = dict(
            qr_present=bool(item.get("qr") or source.get(key)),
            full_uid_compared=item.get("full_uid_compared", False),
            score=item.get("score"),
            year_only=key == "dob"
            and any(len(str(v)) == 4 for v in (item.get("ocr"), source.get(key)) if v),
        )
        other = result.get("additional", {}).get(key)
        if other:
            rows[key + "_other"] = dict(
                qr_present=bool(other["qr"]),
                full_uid_compared=other.get("full_uid_compared", False),
                score=other["score"],
                year_only=key == "dob"
                and any(len(str(v)) == 4 for v in (other["ocr"], other["qr"]) if v),
                side=other["side"],
                region=other["region"],
                confidence=other["confidence"],
            )
    return rows


def minimize(result):
    doc = result.get("doc_type", "AADHAAR")
    pan = doc == "PAN"
    val = result.get("validation", {})
    raw = result.get("fields") or {}
    compact = result.get("ocr") or {}
    qr = (
        result.get("qr") if pan else result.get("match") or result.get("qr_match")
    ) or {}
    photo = result.get("photo") or {}
    face = (photo.get("face_match") if pan else result.get("photo_match")) or {}
    fields = {}
    for key in (
        "name",
        "gender",
        "dob",
        "year_of_birth",
        "pan_number",
        "parent_name",
        "aadhaar_number",
        "address",
        "last4",
    ):
        f = raw.get(key, {})
        if f.get("value") or (key not in raw and compact.get(key)):
            dest = {"year_of_birth": "dob", "aadhaar_number": "last4"}.get(key, key)
            if dest in fields:
                continue
            fields[dest] = {
                "confidence": f.get("conf"),
                "region": f.get("bbox"),
                "side": result.get("sources", {}).get(key, "front") or "front",
            }
    number = str(
        (raw.get("pan_number" if pan else "aadhaar_number") or {}).get("value")
        or compact.get("last4")
        or ""
    )
    suffix = re.sub(r"[^0-9A-Z]", "", number)[-4:]
    comparisons = qr.get("field_comparison" if pan else "fields") or {}
    comparisons = dict(comparisons)
    if not pan:
        comparisons.update(
            {k + "_other": v for k, v in result.get("additional", {}).items()}
        )
    mismatches = qr.get("mismatched_fields") or []
    first = mismatches[0] if mismatches else {}
    from .face_compare import load_face_config

    face_cfg = load_face_config()
    cal_cfg = face_cfg.get("calibration") or {}
    thr_by_model = face_cfg.get("thresholds_by_model")
    model_key = face.get("model_key")
    if not model_key:
        active_models = []
        if face.get("score_adaface") is not None:
            active_models.append("adaface")
        if face.get("score_arcface") is not None:
            active_models.append("arcface")
        model_key = "+".join(sorted(active_models)) if active_models else None
    calibrated = cal_cfg.get("calibrated") is True and (
        not isinstance(thr_by_model, dict)
        or not thr_by_model
        or (
            bool(model_key)
            and isinstance(thr_by_model.get(model_key), dict)
            and thr_by_model[model_key].get("calibrated", True) is True
        )
    )

    def _minimize_pair(pair):
        if not isinstance(pair, dict) or not pair:
            return None
        return {
            k: pair.get(k)
            for k in (
                "combined",
                "score_arcface",
                "score_adaface",
                "status",
                "exact",
                "abstention_reason",
                "quality_flags",
                "thresholds_used",
                "aligned_size",
            )
            if k in pair
        }

    face_dict = dict(
        calibrated=calibrated,
        model_key=model_key,
        **{
            k: face.get(k)
            for k in (
                "combined",
                "score_arcface",
                "score_adaface",
                "status",
                "abstention_reason",
                "thresholds_used",
                "quality",
                "quality_flags",
                "variant_used",
                "qr_size",
                "scale",
                "aligned_size",
                "card_bbox",
            )
        },
    )
    if not face_dict.get("abstention_reason") and photo.get("face_match_reason"):
        face_dict["abstention_reason"] = photo.get("face_match_reason")
    orig_pair = _minimize_pair(face.get("original_face_match") or result.get("original_face_match"))
    if orig_pair is not None:
        face_dict["original_face_match"] = orig_pair
    qr_orig_pair = _minimize_pair(face.get("qr_original_face_match") or result.get("qr_original_face_match"))
    if qr_orig_pair is not None:
        face_dict["qr_original_face_match"] = qr_orig_pair

    return dict(
        doc_type=doc,
        fields=fields,
        masked=("•••• " + suffix if len(suffix) == 4 else None),
        precision="year"
        if raw.get("year_of_birth", {}).get("value")
        and not raw.get("dob", {}).get("value")
        else "day"
        if "dob" in fields
        else None,
        sides=result.get("sides", {"front": doc}),
        consistency=result.get("consistency", "UNAVAILABLE"),
        validation={
            k: v
            for k, v in val.items()
            if isinstance(v, bool) or k == "entity_type" or v is None
        },
        qr=dict(
            decoded=qr.get("status") in ("OK", "PARTIAL_FIELDS")
            if pan
            else bool(qr.get("qr_decoded")),
            verified=qr.get("signature_verified") if pan else None,
            side=qr.get("qr_source"),
            region=qr.get("region"),
            format=qr.get("version" if pan else "qr_format"),
            result="MISMATCH"
            if not pan and any(v["status"] == "MISMATCH" for v in comparisons.values())
            else qr.get("status" if pan else "overall"),
            metadata=comparison_metadata(result)
            if doc == "AADHAAR"
            else {
                k: dict(qr_present=bool(v.get("qr")), score=v.get("score"))
                for k, v in comparisons.items()
            },
            comparisons={k: v["status"] for k, v in comparisons.items()},
        ),
        face=face_dict,
        portrait_region=photo.get("card_photo_bbox")
        or face.get("card_bbox")
        or (raw.get("photo_region") or {}).get("bbox"),
        portrait_side="front",
        mismatch_side=first.get("source"),
        mismatch_region=first.get("bbox") or first.get("ocr_bbox"),
        signature_region=result.get("signature_bbox")
        or (raw.get("signature_region") or {}).get("bbox"),
    )
