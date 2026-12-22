"""Version-specific, printable screening report. No raw images or personal text."""

from html import escape

from .assessment import STAGES, assessment_for_review

CSS = """
*{box-sizing:border-box}
body{max-width:980px;margin:auto;padding:2.2rem;background:#fff;color:#102d3c;font:14px/1.55 system-ui,-apple-system,sans-serif}
header{border-bottom:3px solid #197665;display:flex;justify-content:space-between;align-items:center;padding-bottom:12px}
button{background:#116152;color:#fff;padding:10px 18px;border:0;border-radius:6px;font:inherit;font-weight:600;cursor:pointer}
h1,h2,h3{line-height:1.3;break-after:avoid;margin-bottom:.4em}
h2{margin-top:2em;border-bottom:1px solid #d5e2e5;padding-bottom:6px}
small{color:#3d5b6c}
strong{color:#116152}
.verdict-card{background:#edf6f5;padding:18px;border-left:4px solid #197665;border-radius:6px;margin:14px 0;break-inside:avoid}
.verdict-card.rejected{background:#fdf0f0;border-left-color:#ba2536}
.verdict-card.rejected strong{color:#ba2536}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin:14px 0}
.metric{border:1px solid #d5e2e5;border-radius:6px;padding:10px 12px;background:#fafcfd}
.metric span{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#4f6b7a}
.metric b{font-size:15px;color:#102d3c}
.map-section{background:#f8fbfc;border:1px solid #d5e2e5;padding:16px;border-radius:6px;margin:14px 0;break-inside:avoid}
.finding-card{border:1px solid #e2c7ca;background:#fff8f8;border-left:3px solid #ba2536;padding:10px 12px;border-radius:4px;margin-top:10px;break-inside:avoid}
.tag{display:inline-block;padding:2px 7px;border-radius:4px;background:#edf2f5;color:#274759;font-size:11px;margin:2px 4px 0 0}
.tag.high{background:#fde2e4;color:#9b1c2c}
.tag.medium{background:#fff0d6;color:#8a4b00}
table{table-layout:fixed;width:100%;border-collapse:collapse;margin-top:8px}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #d5e2e5;padding:8px 10px;overflow-wrap:anywhere}
th{font-size:12px;color:#3d5b6c;background:#f4f8f9}
th:first-child{width:25%}
th:nth-child(2){width:17%}
tr{break-inside:avoid}
p{overflow-wrap:anywhere}
@media print{button{display:none}body{padding:0;font-size:9.5pt}td,th{padding:6px}.verdict-card,.map-section,.finding-card{background:#fff}}
@media(max-width:560px){body{padding:12px}td,th{display:block;width:100%!important}thead{display:none}}
"""


def fmt(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, dict):
        return " · ".join(f"{fmt(k)} {fmt(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(map(fmt, value))
    return escape(str(value).replace("_", " "))


def summary_grid(item, case_status):
    a = item["assessment"]
    changes = sum(
        len(c["measurement"].get("changes", []))
        for c in a["checks"]
        if c["stage"] == 12
    )
    duration = f"{a['duration_ms'] / 1000:.2f} s" if a.get("duration_ms") is not None else "—"
    basis = "OCR and QR" if a.get("reference_review_only") else "Local reference" if a.get("local_reference") else "External check"
    strength = a.get("evidence_strength") or (
        "Not rated" if a.get("reference_review_only")
        else "Strong" if a.get("rejected") and changes else "Moderate"
    )
    cards = [
        ("Document type", item["kind"].upper()),
        ("Masked reference", a.get("masked_reference") or "Unavailable"),
        ("Judge SSIM regions" if a.get("reference_review_only") else "Altered regions", changes),
        ("Evidence strength", strength),
        ("Case status", case_status),
        ("Basis", basis),
        ("Duration", duration),
    ]
    return '<div class="metrics">' + "".join(
        f'<div class="metric"><span>{escape(k)}</span><b>{fmt(v)}</b></div>'
        for k, v in cards
    ) + "</div>"


def comparison_table(rows, kind, *, reference_review_only=False):
    if not rows:
        return ""
    title = "PAN" if kind == "pan" else "Aadhaar"
    parts = [
        f"<h3>{title} field comparison</h3><table><thead><tr>"
        "<th>Field</th><th>Printed text (OCR)</th><th>Decoded QR</th>"
        + ("" if reference_review_only else "<th>Local original</th>")
        + "<th>Result</th></tr></thead><tbody>"
    ]
    for row in rows:
        printed = fmt(row["side"]).title() if row["printed"] else "Unreadable"
        if row.get("confidence") is not None:
            printed += f" · {100 * row['confidence']:.1f}% OCR"
        qr = "Present" if row["decoded"] else "Unavailable"
        ref = fmt(row.get("reference"))
        result = fmt(row["outcome"])
        if row.get("note"):
            result += f"<br><small>{fmt(row['note'])}</small>"
        parts.append(
            f"<tr><td>{fmt(row['label'])}<br><small>{fmt(row['basis'])}</small></td>"
            f"<td>{printed}</td><td>{qr}</td>"
            + ("" if reference_review_only else f"<td>{ref}</td>")
            + f"<td>{result}</td></tr>"
        )
    parts.append("</tbody></table><p><small>Raw personal field values are withheld from saved reports.</small></p>")
    return "".join(parts)


def discard_reasons_section(reasons):
    if not reasons:
        return ""
    items = []
    for r in reasons:
        sev = str(r.get("severity") or "medium").lower()
        sources = "".join(f'<span class="tag">{fmt(s)}</span>' for s in r.get("sources") or [])
        field = f" · {fmt(r['field'])}" if r.get("field") else ""
        items.append(
            f'<div class="finding-card"><b>{fmt(r["code"])}</b> '
            f'<span class="tag {escape(sev)}">{escape(sev.title())} severity</span> '
            f'<small>{fmt(r.get("side") or "front").title()}{field}</small>'
            f'<p>{fmt(r["message"])}</p>'
            f'<small><b>Next step:</b> {fmt(r["remediation"])}</small>'
            f'<div>{sources}</div></div>'
        )
    return '<h3>Why this document was discarded / flagged</h3>' + "".join(items)


def _pair_row(label, data):
    if not data:
        return f"<tr><td>{escape(label)}</td><td>Unavailable</td></tr>"
    if data.get("exact"):
        return f"<tr><td>{escape(label)}</td><td>Pixel-identical to enrolled original</td></tr>"
    if data.get("combined") is not None:
        return f"<tr><td>{escape(label)}</td><td>{float(data['combined']):.4f} cosine · {fmt(data.get('status'))}</td></tr>"
    reason = data.get("abstention_reason") or data.get("status") or "Unavailable"
    return f"<tr><td>{escape(label)}</td><td>{fmt(reason)}</td></tr>"


def portrait_section(checks, *, reference_review_only=False):
    face_check = next((c for c in checks if c["id"] == "face"), None)
    if not face_check or face_check["status"] == "NOT_APPLICABLE":
        return ""
    face = face_check.get("measurement") or {}
    quality = face.get("quality") or {}
    card_px = (quality.get("card") or {}).get("face_px")
    qr_px = (quality.get("qr") or {}).get("face_px")
    qr_size = " × ".join(map(str, face["qr_size"])) + " px" if face.get("qr_size") else "Unavailable"
    aligned = f"{face['aligned_size']} × {face['aligned_size']} px" if face.get("aligned_size") else "Unavailable"
    flags = face.get("quality_flags") or []
    align_status = (
        "Unavailable"
        if face.get("combined") is None
        else "Centered fallback"
        if "ALIGNMENT_FALLBACK" in flags
        else "Successful"
    )
    sim = f"{face['combined']:.4f}" if face.get("combined") is not None else "Unavailable"
    rows = [
        ("Native QR resolution", qr_size),
        ("Detected face sizes (printed / QR)", f"{card_px or '—'} px / {qr_px or '—'} px"),
        ("Aligned resolution", aligned),
        ("Face alignment", align_status),
        ("ArcFace cosine similarity", sim),
        ("Portrait status", fmt(face.get("status") or face_check["status"] if not reference_review_only or face_check["status"] == "FAIL" else face_check["status"])),
    ]
    if face.get("score_arcface") is not None:
        rows.append(("ArcFace score", f"{float(face['score_arcface']):.4f}"))
    if face.get("score_adaface") is not None:
        rows.append(("AdaFace score", f"{float(face['score_adaface']):.4f}"))
    if face.get("abstention_reason"):
        rows.append(("Abstention reason", fmt(face["abstention_reason"])))
    if reference_review_only and face.get("combined") is not None:
        rows.append((
            "Threshold calibration",
            "Calibrated"
            if face.get("calibrated")
            else "Provisional · flagged for mismatch"
            if face_check["status"] == "FAIL"
            else "Provisional · threshold met (uncalibrated)"
            if face_check["status"] == "PASS"
            else "Provisional · manual comparison",
        ))
    pair_rows = "".join(
        [
            _pair_row(
                "Printed photo vs QR photo",
                {**face, "status": face_check["status"]}
                if reference_review_only and face_check["status"] != "FAIL"
                else face,
            ),
        ] + ([] if reference_review_only else [
            _pair_row("Printed photo vs Enrolled original", face.get("original_face_match")),
            _pair_row("QR photo vs Enrolled original QR", face.get("qr_original_face_match")),
        ])
    )
    return (
        "<h3>Portrait verification</h3><table><thead><tr><th>Measurement</th><th>Value</th></tr></thead><tbody>"
        + "".join(f"<tr><td>{escape(k)}</td><td>{escape(str(v))}</td></tr>" for k, v in rows)
        + pair_rows
        + "</tbody></table><p><small>Portrait images and face embeddings are never persisted in saved reports.</small></p>"
    )


def location_maps(checks, *, reference_review_only=False):
    parts = []
    number = 0
    for c in checks:
        data = c["measurement"]
        if c["stage"] != 12 or not data.get("changes"):
            continue
        w, h = int(data["width"]), int(data["height"])
        stroke_w = max(1.5, w / 235)
        dash = max(4, w / 85)
        badge_w = max(24, w * 0.055)
        badge_h = max(18, h * 0.058)
        parts.append(
            f'<div class="map-section"><h3>{"Judge SSIM differences" if reference_review_only else "Detected tampering"} · {fmt(c["side"]).title()} side</h3>'
            f'<svg width="100%" viewBox="0 0 {w} {h}" role="img" aria-label="Detected tampering map">'
            f'<rect width="100%" height="100%" fill="#f4f8fa" stroke="#a9bdc4"/>'
        )
        cards = []
        for change in data["changes"]:
            number += 1
            x, y, r, b = map(int, change["box"])
            by = max(badge_h, y)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{r - x}" height="{b - y}" stroke="#ba2536" '
                f'stroke-width="{stroke_w:.2f}" stroke-dasharray="{dash:.1f} {dash / 2:.1f}" fill="#ed4c5738"/>'
                f'<rect x="{x}" y="{by - badge_h:.1f}" width="{badge_w:.1f}" height="{badge_h:.1f}" rx="3" fill="#ad142b"/>'
                f'<text x="{x + badge_w / 2:.1f}" y="{by - badge_h * 0.28:.1f}" fill="#fff" text-anchor="middle" '
                f'font-size="{badge_h * 0.56:.1f}" font-weight="700">#{number}</text>'
            )
            sev = str(change.get("severity") or "medium").lower()
            methods = "".join(f'<span class="tag">{fmt(m)}</span>' for m in change.get("methods", []))
            before = change.get("before") or {}
            after = change.get("after") or {}
            cards.append(
                f'<div class="finding-card"><b>#{number} {fmt(change["label"])} ({fmt(change.get("action") or "Changed")})</b> '
                f'<span class="tag {escape(sev)}">{escape(sev.title())} severity</span>'
                f'<p>{fmt(change["explanation"])}</p>'
                f'<small>Mean regional SSIM {fmt(change["ssim"])}'
                + (f' · Minimum {fmt(change["ssim_min"])}' if "ssim_min" in change else "")
                + f' · Edges {fmt(before.get("edges"))} → {fmt(after.get("edges"))} '
                f'· Stroke {fmt(before.get("stroke_px"))} → {fmt(after.get("stroke_px"))} px '
                f'· Noise {fmt(before.get("noise"))} → {fmt(after.get("noise"))}</small>'
                f'<div>{methods}</div></div>'
            )
        parts.extend(["</svg>", *cards, "</div>"])
    return "".join(parts)


def report(case, events):
    from .case_status import status_for

    version = case["version"]
    case_status = status_for(case)
    attempts = len(case["screenings"])
    parts = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>ForgeCatch | Screening report</title><style>{CSS}</style><header><strong>ForgeCatch · Verification Report</strong>
    <button onclick="window.print()">Print / Save PDF</button></header>
    <h1>Screening report</h1><p>{fmt(case["id"])} · Evidence version v{version} · Status: <b>{fmt(case_status)}</b> · {attempts} attempt{'s' if attempts != 1 else ''}</p>"""
    ]
    for idx, item in enumerate(reversed(case["screenings"])):
        a = assessment_for_review(item["assessment"])
        item = {**item, "assessment": a}
        attempt_label = "Latest attempt" if idx == 0 else "Previous attempt"
        rejected_cls = " rejected" if a.get("rejected") else ""
        banner_title = {
            "REFERENCE_MATCH": "Verified against local original",
            "CHECKS_PASSED": "Checks passed",
            "TAMPERED": "Tampered document",
            "DISCREPANCY_DETECTED": "REJECTED · Discrepancy detected",
            "MANUAL_REVIEW": "Manual review",
            "REUPLOAD_REQUIRED": "Reupload required",
            "VERIFICATION_UNAVAILABLE": "Verification unavailable",
            "PROCESSING_FAILED": "Processing failed",
        }.get(a["verdict"], fmt(a["verdict"]))
        automated_note = (
            f'<p><b>Automated assessment</b> · {fmt(a["auto_decision_reason"])}</p>'
            if a["verdict"] == "MANUAL_REVIEW"
            and a.get("auto_decision") in {"VALID", "TAMPERED"}
            and a.get("auto_decision_reason")
            else ""
        )
        parts.append(
            f"""<h2>{attempt_label} · {fmt(item["kind"]).upper()} · {fmt(a["masked_reference"])} · v{item["version"]}</h2>
        <p>{fmt(item["at"])} · Reviewer {escape(item["actor"])}</p>
        <div class="verdict-card{rejected_cls}"><strong>{banner_title}</strong>
        <p>{fmt(a["explanation"])}</p>{automated_note}<small>{fmt(a["coverage"])}</small></div>
        {summary_grid(item, case_status)}
        {discard_reasons_section(a.get("discard_reasons"))}
        {comparison_table(a.get("comparison"), item["kind"], reference_review_only=a.get("reference_review_only", False))}
        {portrait_section(a["checks"], reference_review_only=a.get("reference_review_only", False))}
        <h3>Verification checks</h3>
        <table><thead><tr><th>Check</th><th>Outcome</th><th>Evidence and measurements</th></tr></thead><tbody>"""
        )
        for c in a["checks"]:
            data = {
                k: v
                for k, v in c["measurement"].items()
                if k not in {"regions", "changes", "quality", "status", "explanation"}
            }
            if c["expected"] is not None:
                data["expected"] = c["expected"]
            if c["confidence"] is not None:
                data["confidence"] = c["confidence"]
            next_step = (
                f'<br><small>Next step · {fmt(c["action"])}</small>'
                if c.get("action") and c["status"] not in {"PASS", "NOT_APPLICABLE"}
                else ""
            )
            parts.append(
                f"""<tr><td>{fmt(STAGES[c["stage"] - 1])}<br><small>{fmt(c["id"])} · {fmt(c["side"])}{ " · Judge view" if a.get("reference_review_only") and c["stage"] in (3, 12) else ""}</small></td>
            <td>{fmt(c["status"])}</td><td>{fmt(c["explanation"])}<br><small>{fmt(data)}</small>
            {next_step}</td></tr>"""
            )
        parts.append("</tbody></table>")
        maps = location_maps(a["checks"], reference_review_only=a.get("reference_review_only", False))
        if maps:
            parts.append(maps)
    parts.append("<h2>Human review</h2>")
    if not case["decisions"]:
        parts.append("<p>No reviewer decision recorded.</p>")
    for d in case["decisions"]:
        parts.append(
            f"<p>{escape(d['actor'])} · {fmt(d['at'])} · evidence v{d['version']} · {fmt(d['disposition'])}</p>"
        )
    parts.append("<h2>Audit summary</h2>")
    for event in events:
        if event["version"] <= version:
            parts.append(
                f"<p>v{event['version']} · {fmt(event['at'])} · {escape(event['actor'])} · {fmt(event['action'])}</p>"
            )
    parts.append(
        "<p><small>Raw images, face embeddings, and free-text notes are withheld. "
        "Local reference matching confirms agreement with the enrolled demonstration image only and does not establish government-issued authenticity.</small></p></html>"
    )
    return "".join(parts)
