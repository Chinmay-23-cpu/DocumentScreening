"""Derive queues from current readings without erasing prior attempts."""

from .assessment import clearance_blocked


def active(readings):
    roots, latest = {}, {}
    for item in readings:
        root = roots[item["id"]] = roots.get(item.get("retry"), item["id"])
        latest[root] = item
    return list(latest.values())


def status_for(case, running=False):
    readings = case.get("screenings", [])
    if clearance_blocked(readings):
        return "Rejected"
    decisions = case.get("decisions", [])
    reviewed = case["status"] == "Reviewed" and decisions
    if reviewed and decisions[-1]["disposition"] == "Escalate":
        return "Flagged"
    if reviewed and decisions[-1]["disposition"] == "Clear" and not running:
        return "Reviewed"
    current = active(readings)
    verdicts = {r["assessment"]["verdict"] for r in current}
    auto_decisions = {r["assessment"].get("auto_decision") for r in current}
    if verdicts & {"DISCREPANCY_DETECTED", "TAMPERED"} or "TAMPERED" in auto_decisions:
        return "Flagged"
    if running:
        return "Processing"
    if reviewed:
        return "Pending"
    if not readings:
        return case["status"]
    if (
        verdicts <= {"REFERENCE_MATCH", "CHECKS_PASSED"}
        or (current and auto_decisions <= {"VALID"})
    ) and not case.get("documents"):
        return "Completed"
    return "Pending"


def _findings_count(assessment):
    changes = sum(
        len(c["measurement"].get("changes", []))
        for c in assessment["checks"]
        if c["stage"] == 12
    )
    if changes:
        return changes
    return sum(
        1 for row in assessment.get("comparison", []) if row.get("outcome") == "MISMATCH"
    )


def summary(case, running=False):
    readings = case.get("screenings", [])
    row = {k: case[k] for k in ("id", "version", "created_at")}
    resolved = (
        len(readings) > 1
        and not clearance_blocked(readings)
        and any(r["assessment"].get("rejected") for r in readings)
        and all(
            r["assessment"]["verdict"] in {"REFERENCE_MATCH", "CHECKS_PASSED"}
            for r in active(readings)
        )
    )
    row.update(
        status=status_for(case, running),
        attempts=len(readings),
        rescan_resolved=resolved,
    )
    if readings:
        last = readings[-1]
        a = last["assessment"]
        reasons = a.get("discard_reasons") or []
        primary_reason = reasons[0].get("message") if reasons else None
        row.update(
            kind=last["kind"],
            verdict=a["verdict"],
            auto_decision=a.get("auto_decision"),
            checked_at=last["at"],
            masked_reference=a.get("masked_reference"),
            duration_ms=a.get("duration_ms"),
            findings_count=_findings_count(a),
            primary_discard_reason=primary_reason,
            basis="Local reference" if a.get("local_reference") else "External check",
        )
    return row
