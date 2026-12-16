"""Replay the demo catalog with real image processing and summarize review outcomes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screening.imaging import analyze
from screening.rules import compare, evaluate, rollup, score
from screening.samples import catalog, sample_bytes


def main():
    docs = {}
    print("| Sample | Score | Band | Coverage | Flags |")
    print("|---|---:|---|---:|---|")
    for sample in catalog():
        doc = analyze(sample_bytes(sample["id"]))
        doc["id"] = sample["id"]
        doc["findings"] += evaluate(doc)
        s = doc["score"] = score(doc["findings"])
        docs[doc["id"]] = doc
        flags = ", ".join(f["rule_id"] + " " + f["outcome"] for f in doc["findings"]
                          if f["outcome"] == "fail" or
                          (f["outcome"] in {"unavailable","uncertain"} and f.get("required", True)))
        print(f"| {doc['id']} | {s['total']} | {s['level']} | {s['coverage']}% | {flags or 'None'} |", flush=True)
    for visa in ["visa-clean","visa-conflict"]:
        linked = [docs["passport-clean"], docs[visa], docs["aadhaar-clean"]]
        findings = compare(linked)
        s = rollup(linked,findings)
        flags = ", ".join(f["rule_id"] for f in findings if f["outcome"] == "fail")
        print(f"| Linked case / {visa} | {s['total']} | {s['level']} | {s['coverage']}% | {flags or 'None'} |")
        if visa == "visa-clean":
            assert s["level"] == "Low" and s["coverage"] == 100
        else:
            assert "cross.linked_passport" in flags and "cross.dob" in flags
    source_off = docs["passport-clean"].copy()
    source_off["findings"] = [f for f in source_off["findings"] if f["group"] != "records"]
    source_off["findings"] += [f for f in evaluate(source_off,False) if f["group"] == "records"]
    s = score(source_off["findings"])
    print(f"| Simulated registries offline | {s['total']} | {s['level']} | {s['coverage']}% | Both lookups unavailable |")
    assert s["status"] == "Needs review"
    for key in ["passport-hit", "passport-lost", "passport-checksum"]:
        assert docs[key]["score"]["level"] == "High", key
    for family in ["portrait","text","stamp"]:
        assert any(f["rule_id"] == "visual."+family and f["outcome"] == "fail"
                   for f in docs["passport-"+family]["findings"]), family
    for key in ["passport-unreadable","passport-crop","passport-glare","passport-blur","aadhaar-qr-unreadable"]:
        assert docs[key]["score"]["status"] == "Needs review", key
    for key in ["aadhaar-qr-invalid","aadhaar-qr-mismatch"]:
        assert any(f["rule_id"]=="qr.demo" and f["outcome"]=="fail" for f in docs[key]["findings"]), key


if __name__ == "__main__":
    main()
