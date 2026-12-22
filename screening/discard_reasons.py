"""Structured, redacted discard/rejection reasons shared across API, reports, and UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["high", "medium", "low"]


class DiscardReason(BaseModel):
    code: str
    category: Literal[
        "local_tampering",
        "ocr_qr_mismatch",
        "signature",
        "pairing",
        "portrait",
        "standards",
        "quality",
        "classification",
        "processing",
    ]
    severity: Severity
    side: str = "front"
    field: str | None = None
    region: list[int] | None = None
    sources: list[str] = Field(default_factory=list)
    message: str
    remediation: str


def reason_code_for_change(
    *,
    action: str,
    repeated: bool,
    qr_mismatch: bool,
    face_mismatch: bool,
    key: str,
) -> str:
    """Assign a stable machine-readable reason code for a localized edit region."""
    if key == "qr" and qr_mismatch:
        return "QR_CONTENT_MISMATCH"
    if key == "portrait" and face_mismatch:
        return "PORTRAIT_MISMATCH"
    if qr_mismatch:
        return "OCR_QR_MISMATCH"
    if action == "Moved":
        return "REGION_MOVED"
    if action == "Relocated element":
        return "REGION_RELOCATED"
    if action == "Shifted":
        return "REGION_SHIFTED"
    if action == "Removed":
        return "REGION_REMOVED"
    if repeated:
        return "COPY_MOVE_SUSPECTED"
    return "REGION_ALTERED"


_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


def build_discard_reasons(
    checks: list,
    comparison: list,
    verdict: str,
    *,
    paired: bool | None = None,
) -> list[DiscardReason]:
    """Derive deterministic, PII-free discard reasons from minimized check outcomes."""
    reasons: list[DiscardReason] = []
    seen: set[tuple[str, str, str | None]] = set()

    def push(item: DiscardReason) -> None:
        key = (item.code, item.side, item.field)
        if key in seen:
            return
        seen.add(key)
        reasons.append(item)

    if paired is False or any(
        c.id == "reference_pair" and c.status == "FAIL" for c in checks
    ):
        push(
            DiscardReason(
                code="MIXED_ENROLLMENT",
                category="pairing",
                severity="high",
                side="both",
                sources=["Enrolled originals"],
                message="Front and back images match different enrolled reference documents.",
                remediation="Upload both sides from the same original document.",
            )
        )

    for c in checks:
        if c.id == "signature" and c.status == "FAIL":
            push(
                DiscardReason(
                    code="SIGNATURE_INVALID",
                    category="signature",
                    severity="high",
                    side=c.side,
                    field="qr",
                    region=c.region,
                    sources=[c.source],
                    message="QR cryptographic signature verification failed against the configured key.",
                    remediation="Do not accept this document. Confirm authenticity directly with the issuer.",
                )
            )
        elif c.id == "standards" and c.status == "FAIL":
            message = c.explanation
            if "tampered" not in message.lower():
                message = f"Document is flagged as tampered because it did not pass the validity criteria. {message}"
            push(
                DiscardReason(
                    code="STANDARDS_INVALID",
                    category="standards",
                    severity="high",
                    side=c.side,
                    sources=[c.source],
                    message=message,
                    remediation="Do not accept this document. It failed the validity criteria and is flagged as tampered; inspect the original manually.",
                )
            )

    for row in comparison:
        if row.outcome != "MISMATCH":
            continue
        side = row.side or ("back" if row.key == "pincode" else "front")
        push(
            DiscardReason(
                code="OCR_QR_MISMATCH",
                category="ocr_qr_mismatch",
                severity="high",
                side=side,
                field=row.key,
                region=row.region,
                sources=["OCR", "QR decoder"],
                message=f"Printed {row.label.lower()} ({row.basis.lower()}) disagrees with the decoded QR value.",
                remediation="Verify the physical document and rescan both sides clearly if OCR misread a character.",
            )
        )

    portrait_covered = False
    for c in checks:
        if c.stage != 12:
            continue
        changes = (c.measurement or {}).get("changes") or []
        for change in changes:
            key = change.get("key")
            code = change.get("reason_code") or reason_code_for_change(
                action=str(change.get("action") or "Changed"),
                repeated=bool(change.get("repeated_patch")),
                qr_mismatch=bool(change.get("ocr_qr_conflict")),
                face_mismatch=bool(change.get("portrait_conflict")),
                key=str(key or ""),
            )
            if key == "portrait" or change.get("portrait_conflict"):
                portrait_covered = True
            sev = str(change.get("severity") or "medium").lower()
            if sev not in _SEVERITY_RANK:
                sev = "medium"
            remediation = (
                "Compare the highlighted region against the enrolled original before retrying."
                if code != "QR_CONTENT_MISMATCH"
                else "Inspect the QR code and verify printed fields against the original document."
            )
            push(
                DiscardReason(
                    code=code,
                    category="local_tampering",
                    severity=sev,  # type: ignore[arg-type]
                    side=c.side,
                    field=key,
                    region=change.get("box"),
                    sources=list(change.get("methods") or ["Enrolled original"]),
                    message=str(change.get("explanation") or "Localized difference detected."),
                    remediation=remediation,
                )
            )

    face_check = next((c for c in checks if c.id == "face"), None)
    if face_check and face_check.status != "NOT_APPLICABLE":
        face = face_check.measurement or {}
        score = face.get("combined")
        status = face.get("status")
        flags = face.get("quality_flags") or []
        limited = bool(
            {"ALIGNMENT_FALLBACK", "LOW_CARD_QUALITY", "LOW_QR_QUALITY"}.intersection(flags)
        )
        if not portrait_covered and not limited and status == "DIFFERENT_PERSON_LIKELY" and score is not None:
            push(
                DiscardReason(
                    code="PORTRAIT_MISMATCH",
                    category="portrait",
                    severity="high",
                    side=face_check.side,
                    field="portrait",
                    region=face_check.region,
                    sources=["Portrait comparison"],
                    message=f"Card photograph differs from the embedded QR portrait (cosine {float(score):.3f}). Document is flagged as tampered.",
                    remediation="Do not accept this submission. Compare both portraits visually against the cardholder and original document.",
                )
            )
        elif (
            not portrait_covered
            and not limited
            and status == "UNCERTAIN"
            and score is not None
            and float(score) < 0.30
        ):
            push(
                DiscardReason(
                    code="PORTRAIT_LOW_SIMILARITY",
                    category="portrait",
                    severity="medium",
                    side=face_check.side,
                    field="portrait",
                    region=face_check.region,
                    sources=["Portrait comparison"],
                    message=f"Card photograph shows low similarity to the QR portrait (cosine {float(score):.3f}; manual review required).",
                    remediation="Inspect the portrait quality and verify manually.",
                )
            )

        orig_face = face.get("original_face_match") or {}
        if orig_face.get("status") == "DIFFERENT_PERSON_LIKELY" and orig_face.get("combined") is not None:
            push(
                DiscardReason(
                    code="ORIGINAL_PORTRAIT_MISMATCH",
                    category="portrait",
                    severity="high",
                    side="front",
                    field="portrait",
                    region=face_check.region,
                    sources=["Portrait comparison", "Enrolled originals"],
                    message=f"Uploaded card photograph differs from the enrolled original photograph (cosine {float(orig_face['combined']):.3f}).",
                    remediation="Reject if the portrait was substituted; verify against the original record.",
                )
            )

        qr_orig_face = face.get("qr_original_face_match") or {}
        if qr_orig_face.get("status") == "DIFFERENT_PERSON_LIKELY" and qr_orig_face.get("combined") is not None:
            push(
                DiscardReason(
                    code="QR_ORIGINAL_PORTRAIT_MISMATCH",
                    category="portrait",
                    severity="high",
                    side="back" if any(c.id == "quality_back" for c in checks) else "front",
                    field="qr",
                    region=next((c.region for c in checks if c.id == "qr"), None),
                    sources=["Portrait comparison", "QR decoder", "Enrolled originals"],
                    message=f"Embedded QR portrait differs from the enrolled original QR portrait (cosine {float(qr_orig_face['combined']):.3f}).",
                    remediation="Inspect for a replaced or forged QR code.",
                )
            )

    if verdict == "REUPLOAD_REQUIRED" or any(
        c.status == "FAIL" and c.stage in (2, 5) for c in checks
    ):
        for c in checks:
            if c.stage == 2 and c.status == "FAIL":
                push(
                    DiscardReason(
                        code="QUALITY_BLUR",
                        category="quality",
                        severity="medium",
                        side=c.side,
                        sources=[c.source],
                        message=c.explanation,
                        remediation=c.action,
                    )
                )
            elif c.stage == 5 and c.status == "FAIL":
                push(
                    DiscardReason(
                        code="WRONG_DOCUMENT_SIDE",
                        category="classification",
                        severity="medium",
                        side=c.side,
                        sources=[c.source],
                        message=c.explanation,
                        remediation="Upload the correct document type and side in the expected slot.",
                    )
                )

    if verdict == "PROCESSING_FAILED" and not reasons:
        push(
            DiscardReason(
                code="PROCESSING_FAILED",
                category="processing",
                severity="high",
                side="front",
                sources=["Pipeline supervisor"],
                message="Processing stopped before completing all required verification checks.",
                remediation="Check worker readiness and retry the upload.",
            )
        )
    elif verdict == "VERIFICATION_UNAVAILABLE" and not reasons:
        push(
            DiscardReason(
                code="VERIFICATION_UNAVAILABLE",
                category="processing",
                severity="medium",
                side="front",
                sources=["Local verification"],
                message="Neither readable printed text, a decoded QR code, nor a complete local reference match was available.",
                remediation="Reupload a clearer image or verify manually.",
            )
        )

    reasons.sort(key=lambda r: _SEVERITY_RANK.get(r.severity, 9))
    return reasons
