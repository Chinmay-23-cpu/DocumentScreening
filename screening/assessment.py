"""Policy for external screenings. The only input to the policy is minimized evidence."""

from typing import Literal
from pydantic import BaseModel

from .discard_reasons import DiscardReason, build_discard_reasons

Status = Literal["PASS", "FAIL", "UNCERTAIN", "UNAVAILABLE", "NOT_APPLICABLE"]
Verdict = Literal[
    "TAMPERED",
    "REFERENCE_MATCH",
    "CHECKS_PASSED",
    "MANUAL_REVIEW",
    "DISCREPANCY_DETECTED",
    "REUPLOAD_REQUIRED",
    "VERIFICATION_UNAVAILABLE",
    "PROCESSING_FAILED",
]

STAGES = [
    "File Validation",
    "Image Quality Assessment",
    "Document Alignment",
    "Image Preprocessing",
    "Document Classification",
    "OCR Extraction",
    "Document Standards Validation",
    "QR Detection and Decoding",
    "QR Signature Verification",
    "Printed and QR Data Comparison",
    "Face Comparison",
    "SSIM Structural Analysis",
    "Final Assessment",
]


class Check(BaseModel):
    id: str
    stage: int
    status: Status
    required: bool
    source: str
    measurement: dict
    expected: str | float | None = None
    confidence: float | None = None
    explanation: str
    region: list[int] | None = None
    side: str = "front"
    action: str


class Stage(BaseModel):
    stage: int
    title: str
    status: Status


AADHAAR_LABELS = {
    "name": "Name",
    "dob": "Date of birth",
    "gender": "Gender",
    "last4": "Aadhaar ending",
    "pincode": "Postal PIN",
}


class Comparison(BaseModel):
    key: str
    label: str
    outcome: Literal["MATCH", "MISMATCH", "MISSING", "INVALID", "FUZZY_MATCH"]
    printed: bool
    decoded: bool
    basis: str
    side: str | None = None
    region: list[int] | None = None
    confidence: float | None = None
    similarity: float | None = None
    reference: str | None = None
    note: str | None = None


def comparison_rows(evidence):
    qr = evidence.get("qr", {})
    meta = qr.get("metadata", {})
    rows = []
    for name, label in AADHAAR_LABELS.items():
        for key in (name, name + "_other"):
            info = meta.get(key, {})
            if (key != name or name == "pincode") and not info:
                continue
            f = (
                evidence.get("fields", {}).get("address" if name == "pincode" else name)
                if key == name
                else info
            )
            status = qr.get("comparisons", {}).get(key, "MISSING")
            if not qr.get("decoded") or not status:
                status = "MISSING"
            year = info.get("year_only") or (
                key == "dob" and evidence.get("precision") == "year"
            )
            basis = {
                "name": "Normalized spelling",
                "dob": "Year only" if year else "Full date",
                "gender": "Normalized gender",
                "last4": "All 12 digits, masked"
                if info.get("full_uid_compared")
                else "Last four digits",
                "pincode": "Address PIN",
            }[name]
            rows.append(
                Comparison(
                    key=key,
                    label="Aadhaar number" if info.get("full_uid_compared") else label,
                    outcome=status,
                    printed=f is not None,
                    decoded=bool(
                        qr.get("decoded")
                        and info.get("qr_present", status != "MISSING")
                    ),
                    basis=basis,
                    side=(f or {}).get("side", "front") if f is not None else None,
                    confidence=(f or {}).get("confidence"),
                    region=(f or {}).get("region"),
                    similarity=info.get("score") if name == "name" else None,
                )
            )
    return rows


def pan_rows(evidence):
    fields = evidence.get("fields", {})
    qr = evidence.get("qr", {})
    rows = []
    for key, field, label, basis in (
        ("pan", "pan_number", "PAN number", "Full number, masked"),
        ("name", "name", "Name", "Normalized spelling"),
        ("parent_name", "parent_name", "Parent name", "Normalized spelling"),
        ("dob_or_doi", "dob", "Birth / incorporation date", "Full date"),
    ):
        f = fields.get(field, {})
        status = (
            qr.get("comparisons", {}).get(key, "MISSING")
            if qr.get("decoded")
            else "MISSING"
        )
        meta = qr.get("metadata", {}).get(key, {})
        rows.append(
            Comparison(
                key=key,
                label=label,
                basis=basis,
                outcome=status,
                printed=field in fields,
                decoded=bool(
                    qr.get("decoded") and meta.get("qr_present", status != "MISSING")
                ),
                region=f.get("region"),
                confidence=f.get("confidence"),
                side="front",
                similarity=meta.get("score") if "name" in key else None,
            )
        )
    return rows


AutoDecision = Literal["VALID", "TAMPERED", "REUPLOAD", "INCONCLUSIVE"]


class Assessment(BaseModel):
    duration_ms: int | None = None
    local_reference: bool = False
    rejected: bool = False
    evidence_strength: str | None = None
    altered_count: int = 0
    comparison: list[Comparison] = []
    discard_reasons: list[DiscardReason] = []
    auto_decision: AutoDecision = "INCONCLUSIVE"
    auto_decision_reason: str | None = None
    verdict: Verdict
    explanation: str
    checks: list[Check]
    stages: list[Stage]
    coverage: str
    masked_reference: str | None = None


def _compute_auto_decision(
    checks: list[Check],
    verdict: Verdict,
    rejected: bool,
    *,
    paired: bool | None = None,
) -> tuple[AutoDecision, str]:
    """Compute a decisive automated outcome strictly from verified check evidence."""
    by_id = {c.id: c for c in checks}
    sig = by_id.get("signature")
    printed = by_id.get("printed")
    standards = by_id.get("standards")
    face = by_id.get("face")
    face_status = (face.measurement or {}).get("status") if face else None

    if (
        verdict in {"TAMPERED", "DISCREPANCY_DETECTED"}
        or rejected
        or paired is False
        or (sig and sig.status == "FAIL")
        or (printed and printed.status == "FAIL")
        or face_status == "DIFFERENT_PERSON_LIKELY"
    ):
        if verdict == "TAMPERED":
            return "TAMPERED", "Localized pixel tampering detected against the enrolled original."
        if paired is False:
            return "TAMPERED", "Front and back images belong to different enrolled documents."
        if sig and sig.status == "FAIL":
            return "TAMPERED", "QR cryptographic signature verification failed."
        if printed and printed.status == "FAIL":
            return "TAMPERED", "Printed text disagrees with decoded QR data."
        if face_status == "DIFFERENT_PERSON_LIKELY":
            return "TAMPERED", "Card photograph does not match the embedded QR portrait."
        return "TAMPERED", "Tampering or critical discrepancy detected."

    if verdict == "REFERENCE_MATCH":
        return "VALID", "Exact match against the enrolled original document."
    if verdict == "CHECKS_PASSED":
        return "VALID", "All required verification checks passed."

    # External cryptographically signed card (e.g., PAN v2) with matching OCR/QR and portrait.
    qual_ok = any(c.stage == 2 for c in checks) and all(
        c.status == "PASS" for c in checks if c.stage == 2
    )
    cls_ok = any(c.stage == 5 for c in checks) and all(
        c.status == "PASS" for c in checks if c.stage == 5
    )
    face_ok = face is not None and (
        face.status == "NOT_APPLICABLE"
        or face_status == "SAME_PERSON_LIKELY"
    )
    if (
        sig is not None
        and sig.status == "PASS"
        and printed is not None
        and printed.status == "PASS"
        and standards is not None
        and standards.status == "PASS"
        and qual_ok
        and cls_ok
        and face_ok
    ):
        return (
            "VALID",
            "Issuer QR signature verified, printed fields match QR data, and portrait check passed.",
        )

    if verdict == "REUPLOAD_REQUIRED" or any(
        c.status == "FAIL" and c.stage in (2, 5) for c in checks
    ):
        return "REUPLOAD", "Image is blurry or shows the wrong document/side. Reupload a clear capture."

    if verdict == "PROCESSING_FAILED":
        return "INCONCLUSIVE", "Processing stopped before verification could finish."
    if sig is None or sig.status == "UNAVAILABLE":
        return "INCONCLUSIVE", "No verifiable issuer signature or enrolled original was available to prove authenticity."
    if printed is None or printed.status != "PASS":
        return "INCONCLUSIVE", "Printed text and QR fields could not be fully compared."
    if not face_ok:
        return "INCONCLUSIVE", "Portrait comparison was inconclusive or unavailable."
    return "INCONCLUSIVE", "Insufficient conclusive evidence to declare valid or tampered."


def decide(checks: list[Check], masked=None, failed=False):
    by_id = {c.id: c.status for c in checks}
    mandatory = {
        "file",
        "quality",
        "classification",
        "ocr",
        "standards",
        "qr",
        "signature",
        "printed",
        "issuer",
        "alignment",
        "structure",
        "preprocessing",
        "face",
    }
    missing = mandatory - set(by_id)
    required = [c for c in checks if c.required]
    measured = sum(c.status in ("PASS", "FAIL") for c in required)
    coverage = (
        f"{measured} of {len(required) + len(missing)} required checks conclusive"
    )
    issues = [
        f"{c.id.replace('_', ' ')} ({c.status.lower()})"
        for c in required
        if c.status != "PASS"
    ]
    issues.extend(sorted(missing))
    rejected = by_id.get("printed") == "FAIL"
    if rejected:
        verdict = "DISCREPANCY_DETECTED"
        reason = next(c.explanation for c in checks if c.id == "printed")
    elif failed:
        verdict, reason = (
            "PROCESSING_FAILED",
            "Processing stopped before it could collect the required evidence.",
        )
    elif by_id.get("signature") == "FAIL":
        verdict, reason = (
            "DISCREPANCY_DETECTED",
            "The supported QR signature check failed. Confirm with the issuer.",
        )
    elif any(c.status == "FAIL" and c.stage in (2, 5) for c in checks):
        verdict, reason = (
            "REUPLOAD_REQUIRED",
            "Supply a clear capture of the correct document and sides.",
        )
    elif by_id.get("ocr") == "UNAVAILABLE" and by_id.get("qr") != "PASS":
        verdict, reason = (
            "VERIFICATION_UNAVAILABLE",
            "Neither readable printed evidence nor a decoded QR was available.",
        )
    elif issues or any(c.status in ("FAIL", "UNCERTAIN") for c in checks):
        verdict, reason = (
            "MANUAL_REVIEW",
            "Review incomplete or conflicting evidence against the document.",
        )
    else:
        verdict, reason = "CHECKS_PASSED", "All required checks passed."
    if issues and not failed and not rejected:
        reason += " Outstanding checks include " + ", ".join(issues) + "."
    stages = []
    for i, title in enumerate(STAGES, 1):
        relevant = [c for c in checks if c.stage == i]
        status = next(
            (
                status
                for status in ("FAIL", "UNCERTAIN", "UNAVAILABLE", "PASS")
                if any(
                    c.status == status and (c.required or status == "PASS")
                    for c in relevant
                )
            ),
            "NOT_APPLICABLE" if relevant else "UNAVAILABLE",
        )
        if i == 13:
            status = {
                "CHECKS_PASSED": "PASS",
                "DISCREPANCY_DETECTED": "FAIL",
                "VERIFICATION_UNAVAILABLE": "UNAVAILABLE",
                "PROCESSING_FAILED": "FAIL",
            }.get(verdict, "UNCERTAIN")
        stages.append(dict(stage=i, title=title, status=status))
    auto_decision, auto_reason = _compute_auto_decision(checks, verdict, rejected)
    return Assessment(
        stages=stages,
        verdict=verdict,
        rejected=rejected,
        auto_decision=auto_decision,
        auto_decision_reason=auto_reason,
        explanation=reason + " Screening alone cannot prove identity or forgery.",
        coverage=coverage,
        checks=checks,
        discard_reasons=build_discard_reasons(checks, [], verdict),
        masked_reference=masked,
    )


def collect(kind, quality, evidence, layouts):
    checks = []

    def add(
        key,
        stage,
        status,
        source,
        message,
        data=None,
        action="Inspect the original and confirm manually.",
        **kw,
    ):
        checks.append(
            Check(
                id=key,
                stage=stage,
                status=status,
                required=kw.pop("required", True),
                source=source,
                measurement=data or {},
                explanation=message,
                action=action,
                **kw,
            )
        )

    pan = kind == "pan"
    n = 1 if pan else 2
    add(
        "file",
        1,
        "PASS",
        "Image decoder",
        "Format, dimensions and image count accepted.",
        {"images": n},
    )
    for i, q in enumerate(quality):
        side = q["label"]
        add(
            "quality" if not i else "quality_back",
            2,
            "FAIL" if q["is_blurry"] else "PASS",
            "Laplacian variance",
            q["message"],
            {"sharpness": q["laplacian_var"], "resolution": q["resolution"]},
            "Retake blurred sides in even light.",
            expected=q["threshold"],
            side=side,
        )
    for i, layout in enumerate(layouts):
        side = "back" if i else "front"
        suffix = "_back" if i else ""
        aligned = layout.get("alignment_confidence")
        add(
            "alignment" + suffix,
            3,
            "PASS" if aligned else "UNAVAILABLE",
            "Feature registration",
            "Matched reference landmarks."
            if aligned
            else "No reliable registration to a reference.",
            data=layout.get("quality") or {},
            confidence=aligned,
            side=side,
        )
        add(
            "structure" + suffix,
            12,
            layout["status"],
            "Enrolled original · full image"
            if layout.get("mode") == "local_original"
            else "Masked layout SSIM",
            layout["explanation"],
            layout,
            "Review marked layout differences independently of face evidence.",
            expected=layout.get("threshold"),
            side=side,
            region=next(iter(layout.get("regions", [])), None),
        )
    add(
        "preprocessing",
        4,
        "PASS",
        "OpenCV",
        "Generated grayscale, denoised and edge views.",
    )
    fields = evidence.get("fields", {})
    validation = evidence.get("validation", {})
    sides = evidence.get("sides", {})
    individual = validation.get("entity_type") == "P"
    for i, side in enumerate(["front", "back"][:n]):
        label = sides.get(side, "UNKNOWN")
        correct = "PAN" if pan else side.upper()
        status = (
            "PASS"
            if label == correct
            else "UNCERTAIN"
            if label == "UNKNOWN" or (not pan and label == "AADHAAR")
            else "FAIL"
        )
        add(
            "classification" if not i else "classification_back",
            5,
            status,
            "OCR layout cues",
            f"{side.title()} classified as {label.lower()}.",
            expected=correct,
            side=side,
        )
    if not pan:
        add(
            "side_consistency",
            7,
            evidence.get("consistency", "UNAVAILABLE"),
            "Printed identifiers",
            "Compared shared identifier digits across sides where readable.",
        )
    needed = (
        ["name", "pan_number", "dob"] if pan else ["name", "dob", "gender", "last4"]
    )
    missing = [k for k in needed if k not in fields]
    add(
        "ocr",
        6,
        "PASS" if not missing else "UNCERTAIN" if fields else "UNAVAILABLE",
        "Local OCR",
        "Required printed fields extracted."
        if not missing
        else "Unreadable or absent fields include " + ", ".join(missing) + ".",
        {"extracted": list(fields), "date_precision": evidence.get("precision")},
    )
    for k, f in fields.items():
        add(
            "field_" + k,
            6,
            "PASS",
            "Local OCR",
            k.replace("_", " ").capitalize() + " located.",
            confidence=f.get("confidence"),
            region=f.get("region"),
            side=f.get("side", "front"),
            required=False,
        )
    keys = (
        ["pan_format_ok", "entity_type_valid", "dob_valid", "name_format_ok"]
        if pan
        else [
            "last4_ok" if validation.get("masked") else "uid_format_ok",
            "gender_valid",
            "dob_valid",
        ]
    )
    if pan and individual:
        keys.append("pan_char5_matches_name")
        if "parent_name" in fields:
            keys.append("parent_name_format_ok")
    if not pan and not validation.get("masked"):
        keys.extend(["uid_verhoeff_ok", "uid_first_digit_ok"])
    standard = (
        "PASS"
        if not missing and all(validation.get(k) is True for k in keys)
        else "UNCERTAIN"
        if fields
        else "UNAVAILABLE"
    )
    add(
        "standards",
        7,
        standard,
        "Printed field rules",
        "Format checks cannot establish issuer authenticity."
        + (
            " Masked number excludes checksum validation."
            if validation.get("masked")
            else ""
        ),
        validation,
    )
    if pan:
        region = evidence.get("signature_region")
        add(
            "handwriting",
            7,
            "PASS" if region else "UNAVAILABLE",
            "Ink region detector",
            "Signature region located only. Handwriting was not authenticated."
            if region
            else "No signature region located.",
            required=False,
            region=region,
        )
    qr = evidence.get("qr", {})
    decoded = qr.get("decoded") is True
    fmt = qr.get("format")
    qr_result = qr.get("result")
    if decoded:
        qr_msg = (
            "Unsigned legacy XML QR decoded."
            if fmt == "XML_QR"
            else "Aadhaar Secure QR decoded."
            if fmt == "SECURE_QR"
            else "PAN v2 enhanced QR decoded."
            if fmt == "v2"
            else "QR decoded."
        )
    elif qr_result == "QR_NOT_PRESENT":
        qr_msg = "No QR code detected on this document (legacy layout)."
    elif qr_result == "QR_FORMAT_UNSUPPORTED" or (
        isinstance(qr_result, str) and qr_result.startswith("QR_PARSE_ERROR")
    ):
        qr_msg = "QR code found, but its format is invalid or unsupported."
    elif qr_result == "QR_DECODE_FAILED":
        qr_msg = "QR region located, but decoding failed at current image resolution or clarity."
    else:
        qr_msg = "No readable QR code was recovered."
    add(
        "qr",
        8,
        "PASS" if decoded else "UNAVAILABLE",
        "QR decoder",
        qr_msg,
        {"format": fmt, "result": qr_result},
        side=qr.get("side") or "front",
        region=qr.get("region"),
    )
    sig = (
        qr.get("verified")
        if pan and fmt == "v2" and (decoded or qr.get("verified") is False)
        else None
    )
    sig_status = "PASS" if sig is True else "FAIL" if sig is False else "UNAVAILABLE"
    add(
        "signature",
        9,
        sig_status,
        "OPANqr v2" if pan else "Aadhaar QR",
        "Signature verified with the configured key."
        if sig is True
        else "Signature verification failed."
        if sig is False
        else "Signature, supported format or trusted key unavailable.",
        side=qr.get("side") or "front",
        region=qr.get("region"),
    )
    comparisons = qr.get("comparisons", {})
    required = (
        ["pan", "name", "dob_or_doi"] if pan else ["name", "dob", "gender", "last4"]
    )
    full = (
        decoded and not missing and all(comparisons.get(k) == "MATCH" for k in required)
    )
    conflict = "MISMATCH" in comparisons.values()
    rows = comparison_rows(evidence) if not pan else pan_rows(evidence)
    mismatches = [r for r in rows if r.outcome == "MISMATCH"]
    if mismatches:
        status = "FAIL"
        names = list(
            dict.fromkeys(
                r.label.lower()
                if r.label in ("Name", "Date of birth", "Gender")
                else r.label
                for r in mismatches
            )
        )
        labels = (
            " and ".join([", ".join(names[:-1]), names[-1]])
            if len(names) > 1
            else names[0]
        )
        explanation = f"The printed {labels} and the decoded QR data disagree. Check the highlighted fields and rescan both sides if OCR misread the document."
    elif not decoded or not comparisons:
        status = "UNAVAILABLE"
        explanation = "A readable QR and printed fields are needed for comparison."
    elif (
        conflict
        or not full
        or any(
            r.outcome != "MATCH"
            for r in rows
            if not (pan and r.key == "parent_name" and r.outcome == "MISSING")
        )
    ):
        status = "UNCERTAIN"
        explanation = (
            "Review incomplete or conflicting fields and the available date precision."
        )
    else:
        status = "PASS"
        explanation = "All required printed fields agree at the available precision."
    add(
        "printed",
        10,
        status,
        "Printed and QR fields",
        explanation,
        {r.key: r.outcome for r in rows} if rows else comparisons,
        "Do not clear this submission. Verify the printed details before retrying."
        if mismatches
        else "Inspect the original and confirm manually.",
        region=mismatches[0].region if mismatches else evidence.get("mismatch_region"),
        side=(mismatches[0].side if mismatches else evidence.get("mismatch_side"))
        or "front",
    )
    face = evidence.get("face", {})
    applicable = not pan or individual or not validation.get("entity_type_valid")
    status = (
        "NOT_APPLICABLE"
        if not applicable
        else "UNAVAILABLE"
        if face.get("combined") is None
        else ("PASS" if face.get("status") == "SAME_PERSON_LIKELY" else "UNCERTAIN")
    )
    if status == "PASS" and not face.get("calibrated"):
        status = "UNCERTAIN"
    add(
        "face",
        11,
        status,
        "Card and QR portraits",
        (
            "Both portraits aligned. Similarity is supporting evidence only."
            if face.get("combined") is not None
            else "No comparable QR portrait or printed face was recovered."
        )
        if applicable
        else "Non-individual holder.",
        face,
        required=applicable,
        region=evidence.get("portrait_region"),
        side=evidence.get("portrait_side", "front"),
    )
    add(
        "issuer",
        13,
        sig_status,
        "QR signature",
        "Issuer evidence is limited to the signature check. No registry was queried.",
        required=False,
    )
    return sorted(checks, key=lambda c: c.stage)


def assess(kind, quality, evidence, layouts, failed=False, *, paired=None):
    n = 1 if kind == "pan" else 2
    assessment = decide(
        collect(kind, quality, evidence, layouts),
        evidence.get("masked"),
        failed or len(quality) != n or len(layouts) != n,
    )

    assessment.comparison = (
        comparison_rows(evidence) if kind == "aadhaar" else pan_rows(evidence)
    )
    local = [layout for layout in layouts if layout.get("mode") == "local_original"]
    if not local:
        assessment.discard_reasons = build_discard_reasons(
            assessment.checks, assessment.comparison, assessment.verdict, paired=paired
        )
        return assessment
    assessment.local_reference = True
    # Mark Printed-vs-Original as pixel-identical when the front canvas matches exactly.
    front_layout = layouts[0] if layouts else {}
    if front_layout.get("mode") == "local_original" and front_layout.get("exact"):
        face_check = next((c for c in assessment.checks if c.id == "face"), None)
        if face_check and face_check.status != "NOT_APPLICABLE":
            face_check.measurement.setdefault(
                "original_face_match",
                {
                    "status": "EXACT_PIXEL_MATCH",
                    "combined": None,
                    "exact": True,
                    "abstention_reason": None,
                    "note": "Front photograph is pixel-identical to the enrolled original.",
                },
            )
    changes = [c for layout in local for c in layout["changes"]]
    for row in assessment.comparison:
        key = {"dob_or_doi": "dob", "pincode": "address"}.get(
            row.key, row.key.removesuffix("_other")
        )
        side = row.side or ("back" if key == "address" else "front")
        layout = layouts[1 if side == "back" else 0]
        if layout.get("mode") != "local_original":
            continue
        relevant = [
            c
            for c in layout["changes"]
            if c["key"] == key
            or (c["key"] == "details" and key in {"dob", "gender", "name"})
        ]
        row.reference = (
            "Changed"
            if relevant
            else "Identical"
            if layout["exact"]
            else "No edit located"
        )
        qr_layout = layouts[1 if kind == "aadhaar" and len(layouts) > 1 else 0]
        qr_changed = qr_layout.get("mode") == "local_original" and any(
            c["key"] == "qr" for c in qr_layout.get("changes", [])
        )
        if row.outcome == "MATCH" and layout["exact"] and not qr_changed:
            row.note = "Field verified"
        elif relevant and row.outcome == "MISMATCH":
            row.note = "Printed field altered"
        elif relevant:
            row.note = "Altered vs original"
        elif row.outcome == "MISMATCH":
            row.note = "QR mismatch"
        elif row.decoded and qr_changed:
            row.note = (
                "QR region altered (value agrees)"
                if row.outcome == "MATCH"
                else "QR region altered"
            )
        elif layout["exact"] and not row.decoded:
            row.note = "Reference match · QR unavailable"
        elif layout["exact"]:
            row.note = "Matches local original"
        if relevant and not row.region:
            row.region = relevant[0]["box"]
            row.side = side
    if paired is not None:
        assessment.checks.append(
            Check(
                id="reference_pair",
                stage=3,
                required=True,
                status="PASS" if paired else "FAIL",
                source="Enrolled originals",
                measurement={},
                explanation="Both sides belong to the same enrollment."
                if paired
                else "Sides belong to different enrollments.",
                action="Upload the matching pair.",
            )
        )
        if not paired:
            assessment.stages[2].status = "FAIL"
    blur_failed = any(c.stage == 2 and c.status == "FAIL" for c in assessment.checks)
    if changes:
        assessment.verdict = "TAMPERED"
        assessment.rejected = True
        labels = ", ".join(dict.fromkeys(c["label"] for c in changes))
        assessment.explanation = f"Changes relative to the local original affect {labels}."
        if paired is False:
            assessment.explanation += (
                " The two sides also belong to different enrollments."
            )
    elif paired is False:
        assessment.verdict = "DISCREPANCY_DETECTED"
        assessment.rejected = True
        assessment.explanation = "Front and back match different enrolled documents."
    elif blur_failed and assessment.verdict != "DISCREPANCY_DETECTED":
        blur_msg = next(
            c.explanation for c in assessment.checks if c.stage == 2 and c.status == "FAIL"
        )
        assessment.verdict = "REUPLOAD_REQUIRED"
        assessment.explanation = blur_msg
    elif (
        len(local) == n
        and all(s["exact"] for s in local)
        and (kind == "pan" or paired is True)
        and assessment.verdict != "DISCREPANCY_DETECTED"
    ):
        assessment.verdict = "REFERENCE_MATCH"
        assessment.explanation = "All submitted pixels match the enrolled local original. This verifies the file against the demo library only. Issuer and portrait checks are reported separately."
    elif (
        len(local) == n
        and not changes
        and all(s["exact"] or s.get("recompressed_or_shifted") for s in local)
        and (kind == "pan" or paired is True)
        and assessment.verdict != "DISCREPANCY_DETECTED"
    ):
        note = next(
            s["explanation"] for s in local if s.get("recompressed_or_shifted")
        )
        assessment.verdict = "MANUAL_REVIEW"
        assessment.explanation = note
    elif assessment.verdict == "CHECKS_PASSED":
        assessment.verdict = "VERIFICATION_UNAVAILABLE"
        assessment.explanation = (
            "A complete local reference match could not be established."
        )
    assessment.altered_count = len(changes)
    qr_ok = any(c.id == "qr" and c.status == "PASS" for c in assessment.checks)
    face_ok = any(
        c.id == "face" and c.measurement.get("combined") is not None
        for c in assessment.checks
    )
    if changes and (qr_ok or face_ok or len(changes) >= 2 or paired is False):
        assessment.evidence_strength = "Strong"
    elif assessment.verdict == "REFERENCE_MATCH" and qr_ok:
        assessment.evidence_strength = "Strong"
    elif assessment.verdict in {"REFERENCE_MATCH", "TAMPERED", "DISCREPANCY_DETECTED"}:
        assessment.evidence_strength = "Moderate"
    else:
        assessment.evidence_strength = "Limited"
    assessment.coverage = f"{len(local)} of {n} sides matched to local originals · {len(changes)} changed regions"
    assessment.auto_decision, assessment.auto_decision_reason = _compute_auto_decision(
        assessment.checks, assessment.verdict, assessment.rejected, paired=paired
    )
    assessment.discard_reasons = build_discard_reasons(
        assessment.checks, assessment.comparison, assessment.verdict, paired=paired
    )
    assessment.stages[-1].status = (
        "FAIL"
        if assessment.rejected
        else "PASS"
        if assessment.verdict == "REFERENCE_MATCH"
        else assessment.stages[-1].status
    )
    if assessment.verdict in {"REFERENCE_MATCH", "TAMPERED"}:
        for check in assessment.checks:
            check.required = check.id in {"file", "reference_pair"} or check.stage in (
                3,
                12,
            )
            if (
                not check.required
                and check.action == "Inspect the original and confirm manually."
            ):
                check.action = "Supplementary check for this local comparison."
    return assessment


def clearance_blocked(readings):
    """Only an explicit, complete matching rescan may resolve an earlier rejection."""
    blocked = {}
    roots = {}
    local_blocks = {}
    for entry in readings:
        root = roots[entry["id"]] = roots.get(entry.get("retry"), entry["id"])
        a = entry["assessment"]
        if a.get("local_reference") and a.get("rejected"):
            keys=entry.get("_originals", [])
            if any(c["id"]=="reference_pair" and c["status"]=="FAIL" for c in a["checks"]):
                # Correcting a mixed pair must retain the originally submitted front.
                keys=keys[:1]+[None] if keys else []
            local_blocks.setdefault(root, keys)
            continue
        if a["verdict"] == "REFERENCE_MATCH" and root in local_blocks:
            expected = local_blocks[root]
            actual = entry.get("_originals", [])
            if (
                expected
                and len(expected) == len(actual)
                and all(x == y for x, y in zip(expected, actual) if x)
            ):
                del local_blocks[root]
        if entry["kind"] != "aadhaar":
            continue
        printed = next((c for c in a["checks"] if c["id"] == "printed"), {})
        if a.get("rejected") or "MISMATCH" in printed.get("measurement", {}).values():
            required = blocked.setdefault(root, set())
            required.update(
                key.removesuffix("_other")
                for key, value in printed.get("measurement", {}).items()
                if value == "MISMATCH"
            )
            for row in a.get("comparison", []):
                if row["outcome"] == "MISMATCH" and row["basis"] in (
                    "All 12 digits, masked",
                    "Full date",
                ):
                    required.add(row["basis"])
        elif printed.get("status") == "PASS" and a["verdict"] in {
            "MANUAL_REVIEW",
            "REFERENCE_MATCH",
            "CHECKS_PASSED",
        }:
            matched = {
                r["key"].removesuffix("_other")
                for r in a.get("comparison", [])
                if r["outcome"] == "MATCH"
            }
            matched.update(
                r["basis"] for r in a.get("comparison", []) if r["outcome"] == "MATCH"
            )
            if root in blocked and blocked[root] <= matched:
                del blocked[root]
    return bool(blocked or local_blocks)
