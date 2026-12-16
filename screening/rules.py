"""Rules for the local synthetic-document workstation. All thresholds are demo policy."""
from __future__ import annotations

from datetime import date
from difflib import SequenceMatcher
from itertools import combinations
import json
import os
from pathlib import Path
import re
import unicodedata


VERSION = "1.0"
CAPS = {"document": 40, "visual": 25, "cross": 20, "records": 15}
DATA = Path(__file__).with_name("data")
MIN_CONFIDENCE = 75


def check_digit(text: str) -> str:
    """ICAO Doc 9303 part 3 §4.9. Reject OCR substitutions and non-MRZ input."""
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    weights = (7, 3, 1)
    values = [0 if ch == "<" else alphabet.index(ch) for ch in text]
    return str(sum(value * weights[i % 3] for i, value in enumerate(values)) % 10)


def parse_mrz(lines: list[str]) -> dict:
    """Parse supported standard-length numbers. Leave YYMMDD as printed."""
    if len(lines) != 2 or not all(isinstance(line, str) for line in lines):
        raise ValueError("Expected two machine-readable lines.")
    top, bottom = lines
    width = len(top)
    profile = {("P", 44): "TD3", ("V", 44): "MRV-A", ("V", 36): "MRV-B"}.get((top[:1], width))
    if not profile or width != len(bottom):
        raise ValueError("Unsupported profile or incomplete machine-readable lines.")
    if not re.fullmatch(r"[PV][A-Z<][A-Z<]{3}[A-Z<]+", top) or not re.fullmatch(r"[A-Z0-9<]+", bottom):
        raise ValueError("Unrecognized characters in the machine-readable lines.")
    if (not re.fullmatch(r"[A-Z0-9<]{9}\d[A-Z<]{3}[0-9<]{6}\d[MF<]\d{7}[A-Z0-9<]+", bottom)
            or not bottom[:9].strip("<") or not top[5:].strip("<")):
        raise ValueError("Unsupported field structure or unresolved OCR characters.")
    digits = {
        "number": (check_digit(bottom[:9]), bottom[9]),
        "dob": (check_digit(bottom[13:19]), bottom[19]),
        "expiry": (check_digit(bottom[21:27]), bottom[27]),
    }
    if profile == "TD3":
        if bottom[42] not in "0123456789<" or not bottom[43].isdigit():
            raise ValueError("Unrecognized TD3 check digit.")
        digits["optional"] = (check_digit(bottom[28:42]), bottom[42])
        digits["composite"] = (check_digit(bottom[:10] + bottom[13:20] + bottom[21:43]), bottom[43])
    checks = {key: calculated == printed for key, (calculated, printed) in digits.items()}
    if profile == "TD3" and bottom[28:43] == "<" * 15:
        checks["optional"] = True
    surname, _, given = top[5:].partition("<<")
    if not re.fullmatch(r"[A-Z<]{3}", top[2:5]) or top[2:5] == "<<<":
        raise ValueError("Issuing-state field is unreadable.")
    return {"profile": profile, "checks": checks, "digits": digits, "number": bottom[:9].rstrip("<"),
            "dob": bottom[13:19], "expiry": bottom[21:27], "sex": bottom[20],
            "nationality": bottom[10:13], "name": " ".join((given + "<" + surname).replace("<", " ").split())}


def normalize_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(c if (c.isalnum() or unicodedata.category(c).startswith("M"))
                            else " " for c in normalized).split())


def validate_verhoeff(number: str) -> bool:
    if not re.fullmatch(r"[0-9]{12}", number):
        return False
    multiplication = ("0123456789","1234067895","2340178956","3401289567","4012395678",
                      "5987604321","6598710432","7659821043","8765932104","9876543210")
    permutation = ("0123456789","1576283094","5803796142","8916043527",
                   "9453126870","4286573901","2793806415","7046913258")
    state = 0
    for index, digit in enumerate(reversed(number)):
        permuted = int(permutation[index % 8][int(digit)])
        state = int(multiplication[state][permuted])
    return state == 0


def finding(rule_id, outcome, explanation, *, field="", group="document", source="Document rules",
            points=0, region=None, required=True, correlation=None, override=None, action=None, evidence=None):
    if action is None:
        action = {"pass": "Continue review.", "not applicable": "No action for this profile."}.get(
            outcome, "Inspect the supporting evidence and record the review.")
    return dict(rule_id=rule_id, version=VERSION, outcome=outcome,
                severity="high" if override else "warning" if outcome == "fail" else "info",
                source=source, field=field, region=region, explanation=explanation,
                action=action, group=group, points=points, required=required,
                correlation=correlation or rule_id, override=override, evidence=evidence or explanation)


def _data(doc, key):
    return doc.get("fields", {}).get(key, {}) or {}


def _value(doc, key):
    item = _data(doc, key)
    return str(item.get("reviewer_value") or item.get("value") or "").strip()


def _readable(doc, key):
    item = _data(doc, key)
    return bool(_value(doc, key) and (item.get("reviewer_value") or
                (not doc.get("poor_capture") and (item.get("confidence") or 0) >= MIN_CONFIDENCE)))


def _date(value):
    try:
        return date.fromisoformat(value) if re.fullmatch(r"\d{4}-\d\d-\d\d", value) else None
    except ValueError:
        return None


def _name_result(left, right):
    a, b = normalize_name(left), normalize_name(right)
    if a and a == b:
        return "pass", "Names match after Unicode, punctuation and whitespace normalization."
    if sorted(a.split()) == sorted(b.split()):
        return "uncertain", "The name tokens have a different order."
    if SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.84:
        return "uncertain", "The names have similar spelling and need review."
    return "uncertain", "The printed names differ. Transliteration or spelling may account for the difference."


def _mrz(doc, kind):
    lines = doc.get("mrz") or []
    visual_only = (kind == "visa" and _readable(doc, "profile") and
                   _value(doc, "profile").casefold() == "visual only")
    if not lines and not doc.get("_mrz_parsed") and not doc.get("_mrz_error") and visual_only:
        return [finding("mrz.profile", "not applicable", "The printed profile identifies a visual-only visa.")]
    if isinstance(lines, str):
        lines = lines.splitlines()
    try:
        if doc.get("_mrz_error"):
            raise ValueError(doc["_mrz_error"])
        parsed = doc.get("_mrz_parsed") or parse_mrz(lines)
        if (parsed["profile"] == "TD3") != (kind == "passport"):
            raise ValueError("Machine-readable profile differs from the selected type.")
    except ValueError as exc:
        return [finding("mrz.profile", "uncertain", str(exc), field="mrz")]
    confidence = doc.get("mrz_confidence") or 0
    if confidence < MIN_CONFIDENCE or doc.get("poor_capture"):
        return [finding("mrz.readability", "uncertain", "OCR confidence is insufficient for MRZ checks.", field="mrz")]
    results = [finding("mrz.profile", "pass", f"{parsed['profile']} field layout recognized.", field="mrz")]
    for key, passed in parsed["checks"].items():
        confirmed = bool(doc.get("mrz_confirmed")) or key in doc.get("mrz_confirmed_fields", [])
        outcome = "pass" if passed else ("fail" if confirmed else "uncertain")
        explain = {"pass": "agrees with the computed digit.", "fail": "disagrees on confirmed MRZ text.",
                   "uncertain": "disagrees on an unconfirmed OCR reading."}[outcome]
        results.append(finding(f"mrz.check.{key}", outcome, f"The {key} check digit {explain}", field="mrz",
                               points=40 if outcome == "fail" else 0, correlation="mrz.check",
                               region=doc.get("mrz_region"), evidence=f"Calculated {parsed['digits'][key][0]}, printed {parsed['digits'][key][1]}.",
                               override="Confirmed invalid MRZ checksum" if outcome == "fail" else None))
    pairs = [("name", "name"), ("dob","dob"), ("sex","sex"), ("nationality","nationality")]
    pairs.extend([("number","number"),("expiry","expiry")] if kind == "passport" else [("valid_until","expiry")])
    for visible, machine in pairs:
        if not _value(doc, visible) and kind == "visa" and visible in {"sex", "nationality"}:
            continue
        value = _value(doc, visible)
        raw = parsed[machine]
        outcome, explanation = "uncertain", "A legible printed value is needed to compare the two zones."
        if _readable(doc, visible):
            if machine == "name":
                outcome, explanation = _name_result(value, raw)
            elif machine in {"dob","expiry"} and ("<" in raw or not _date(value)):
                explanation = "The date is partial or ambiguous. An unambiguous printed calendar date is required."
            else:
                comparable = _date(value).strftime("%y%m%d") if machine in {"dob","expiry"} else value.upper()
                if machine == "sex" and comparable == "X":
                    comparable = "<"
                outcome = "pass" if comparable == raw else "fail"
                explanation = ("The two zones agree." if outcome == "pass" else "The printed and machine-readable zones disagree.")
                if machine in {"dob","expiry"} and outcome == "pass":
                    explanation = "The YYMMDD agrees with the full printed date. The printed year supplies the century."
        results.append(finding(f"zone.{visible}", outcome, explanation, field=visible, region=_data(doc,visible).get("region"),
                               points=30 if outcome == "fail" else 0))
    return results


def _record_checks(doc, available):
    kind = doc.get("type", "").casefold()
    key = "number" if kind == "passport" else "linked_passport"
    number = _value(doc, key).upper() if _readable(doc, key) else ""
    name = _value(doc, "name") if _readable(doc, "name") else ""
    results = []
    for seed, label in [("watchlist","Watchlist"), ("lost_stolen","Lost/stolen register")]:
        outcome, status = "pass", "Checked / no match"
        if kind not in {"passport","visa"}:
            outcome, status = "not applicable", "Not checked for supporting evidence"
        elif not available:
            outcome, status = "unavailable", "Lookup unavailable"
        else:
            try:
                rows = json.loads((DATA / f"{seed}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rows = None
            if rows is None:
                outcome, status = "unavailable", "Lookup unavailable"
            elif any(number and r["passport_number"] == number and
                     (seed == "lost_stolen" or normalize_name(name) == normalize_name(r["name"])) for r in rows):
                outcome, status = "fail", "Confirmed demo match"
            elif seed == "watchlist" and any(
                (name and SequenceMatcher(None, normalize_name(name), normalize_name(r["name"])).ratio() >= 0.84)
                or (number and number == r["passport_number"]) for r in rows):
                outcome, status = "uncertain", "Possible match"
            elif not number or (seed == "watchlist" and not name):
                outcome, status = "uncertain", "Not checked / insufficient printed fields"
        hit = outcome == "fail"
        results.append(finding(f"records.{seed}", outcome, f"{label} · {status}.", group="records",
                               source="Simulated", field=key, points=15 if hit else 0,
                               override=f"Confirmed simulated {label.lower()} match" if hit else None))
    return results


def evaluate(doc: dict, records_available: bool = True) -> list[dict]:
    kind = doc.get("type", "unknown").casefold()
    required = {"passport": ["name","number","dob","expiry","sex","nationality"],
                "visa": ["name","number","valid_until"], "aadhaar": ["name","masked_id"]}.get(kind)
    if required is None:
        return [finding("profile.unknown", "unavailable", "Select or confirm a supported document profile.")]
    missing = [k for k in required if not _readable(doc,k)]
    if kind == "aadhaar" and not (_readable(doc,"dob") or _readable(doc,"yob")):
        missing.append("dob or yob")
    results = [finding("fields.coverage", "uncertain" if missing else "pass",
                       "Required fields need confirmation: " + ", ".join(missing) + "." if missing
                       else "Required printed fields have adequate OCR confidence or reviewer confirmation.")]
    if kind in {"passport","visa"}:
        results.extend(_mrz(doc,kind))
    if kind == "visa":
        optional = {"category":"Visa category", "valid_from":"Start of entry validity",
                    "stay_duration":"Duration of stay", "linked_passport":"Explicit passport link"}
        for key, label in optional.items():
            if not _value(doc,key):
                results.append(finding(f"visa.optional.{key}", "not applicable",
                                       f"{label} was not extracted from a visible label on this image.",
                                       field=key, required=False))
    for key in ("dob","expiry","valid_from","valid_until"):
        if not _readable(doc,key):
            continue
        dt = _date(_value(doc,key))
        if not dt:
            results.append(finding(f"date.{key}", "uncertain", "A full, valid printed calendar date is needed.",field=key))
        elif key == "dob" and dt > date.today():
            results.append(finding("date.dob", "fail", "The printed birth date is later than the review date.",
                                   field=key,points=20))
    if kind == "visa" and _readable(doc,"valid_from") and _readable(doc,"valid_until"):
        start, end = _date(_value(doc,"valid_from")), _date(_value(doc,"valid_until"))
        outcome = ("pass" if start <= end else "fail") if start and end else "uncertain"
        results.append(finding("visa.validity_order", outcome, "Review the printed entry-validity interval."
                               if outcome != "pass" else "The printed entry-validity dates are in order.",
                               field="valid_until", points=20 if outcome == "fail" else 0))
    return results + _record_checks(doc,records_available)


def _compare_pair(left, right):
    pairs = [("name","name","name"), ("dob","dob","dob")]
    kinds = {left.get("type","").lower(),right.get("type","").lower()}
    if kinds == {"passport","visa"}:
        if left["type"].lower() != "passport":
            left, right = right, left
        pairs.append(("number","linked_passport","linked_passport"))
    results = []
    for lkey,rkey,key in pairs:
        if key == "dob":
            lkey = "dob" if _value(left,"dob") else "yob"
            rkey = "dob" if _value(right,"dob") else "yob"
        if not (_readable(left,lkey) and _readable(right,rkey)):
            outcome, explanation = "uncertain","Compatible, legible values are needed for this comparison."
            if key == "linked_passport" and not _value(right,rkey):
                outcome, explanation = "not applicable","The visa has no explicit linked passport number."
        else:
            a,b = _value(left,lkey), _value(right,rkey)
            if key == "name":
                outcome, explanation = _name_result(a,b)
            elif key == "dob" and (not _date(a) or not _date(b)):
                years = [v[:4] if _date(v) or re.fullmatch(r"[0-9]{4}",v) else "" for v in (a,b)]
                outcome = "fail" if all(years) and years[0] != years[1] else "uncertain"
                explanation = ("The known birth years differ." if outcome == "fail"
                               else "Full dates cannot be compared at the available precision.")
            else:
                outcome = "pass" if a.upper() == b.upper() else "fail"
                explanation = "The printed values agree." if outcome == "pass" else "The printed values conflict."
        results.append(finding(f"cross.{key}", outcome, explanation, field=key, group="cross",
                               source="Case comparison", points=20 if outcome == "fail" else 0))
    link_agrees = any(f["rule_id"] == "cross.linked_passport" and f["outcome"] == "pass" for f in results)
    if link_agrees and os.getenv("VISA_CHRONOLOGY_CUE","0") == "1":
        if _readable(left,"expiry") and _readable(right,"valid_until"):
            expiry,validity = _date(_value(left,"expiry")), _date(_value(right,"valid_until"))
            if expiry and validity and validity > expiry:
                results.append(finding("cross.chronology", "uncertain", "Visa validity extends beyond the linked passport expiry. Review the applicable context.",
                                       group="cross", source="Case comparison",field="valid_until"))
    for result in results:
        result["document_ids"] = [left.get("id"),right.get("id")]
    return results


def compare(documents: list[dict]) -> list[dict]:
    return [f for left,right in combinations(documents,2)
            if left.get("case_id") == right.get("case_id") for f in _compare_pair(left,right)]


def _summary(groups, overrides, complete, coverage):
    baseline = sum(groups.values())
    total = max(baseline,60 if overrides else 0)
    level = "High" if total >= 60 else "Medium" if total >= 30 else "Low" if complete else "Unassessed"
    return dict(version=VERSION, total=total, baseline=baseline, level=level,
                status="Assessed" if complete else "Needs review", coverage=coverage,
                contributions=groups, overrides=sorted(set(overrides)))


def score(findings: list[dict]) -> dict:
    weighted = {g:{} for g in CAPS}
    overrides = []
    required = [f for f in findings if f.get("required",True) and f["outcome"] not in {"not applicable","not_applicable"}]
    settled = sum(f["outcome"] in {"pass","fail"} for f in required)
    for f in findings:
        group = f.get("group","document")
        if group not in CAPS or f["outcome"] != "fail":
            continue
        correlation = f.get("correlation") or f["rule_id"]
        weighted[group][correlation] = max(weighted[group].get(correlation,0), f.get("points",0))
        if f.get("override"):
            overrides.append(f["override"])
    groups = {g:min(CAPS[g],sum(weights.values())) for g,weights in weighted.items()}
    return _summary(groups, overrides, bool(required) and settled == len(required),
                    round(100 * settled / len(required)) if required else 0)


def rollup(documents: list[dict], case_findings: list[dict]) -> dict:
    if not documents:
        return score([])
    document_scores = [d.get("score") or score(d.get("findings",[])) for d in documents]
    cross = score(case_findings)
    # Apply case-level points once to each candidate baseline, then take the maximum.
    def with_cross(doc, s):
        failed_zones = {f["field"] for f in doc.get("findings",[]) if f["rule_id"].startswith("zone.") and f["outcome"]=="fail"}
        unique_cross = [f for f in case_findings if doc.get("id") not in f.get("document_ids",[]) or
                        f["field"] not in failed_zones and not (f["field"]=="linked_passport" and "number" in failed_zones)]
        groups = {**s["contributions"],"cross":score(unique_cross)["contributions"]["cross"]}
        return _summary(groups,s["overrides"],True,100)
    result = max(map(with_cross,documents,document_scores), key=lambda s:(s["total"],s["baseline"]))
    totals = [s["coverage"] for s in document_scores]
    if any(f.get("required",True) and f["outcome"] not in {"not applicable","not_applicable"} for f in case_findings):
        totals.append(cross["coverage"])
    complete = all(v == 100 for v in totals) and all(s["status"] == "Assessed" for s in document_scores)
    return _summary(result["contributions"],[reason for s in document_scores for reason in s["overrides"]],
                    complete,min(totals))
