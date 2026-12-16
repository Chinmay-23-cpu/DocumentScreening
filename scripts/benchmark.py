"""Evaluate held-out pixels and measure authenticated single-document upload latency."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter
import unicodedata

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC",value).casefold().split())


def iou(a,b):
    x=max(a[0],b[0]); y=max(a[1],b[1])
    width=max(0,min(a[0]+a[2],b[0]+b[2])-x)
    height=max(0,min(a[1]+a[3],b[1]+b[3])-y)
    intersection=width*height
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection)


def ratios(a,b):
    return round(a/b,4) if b else None


def percentiles(values):
    return {k:round(float(np.percentile(values,p)),1) for p,k in ((50,"p50_ms"),(95,"p95_ms"))} if values else {}


def hardware():
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        return next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),platform.machine())
    return platform.processor()


def evaluate():
    from screening import imaging,rules
    manifest=json.loads((ROOT/"evaluation/manifest.json").read_text())
    counts=defaultdict(Counter)
    visuals=defaultdict(Counter)
    overlaps=defaultdict(list)
    stage=defaultdict(list)
    inconclusive=[]
    failures=[]
    for row in manifest:
        doc=imaging.analyze((ROOT/"evaluation"/row["file"]).read_bytes())
        kind, variant=row["type"],row["variant"]
        stats=counts[kind]
        stats["samples"]+=1
        stats["class_correct"]+=doc["type"]==kind
        for k,v in row["expected"].items():
            stats["expected"]+=1
            got=doc["fields"].get(k)
            if got:
                stats["extracted"]+=1
                stats["adequate_confidence"]+=got["confidence"]>=75
            if got and normalized(got["value"])==normalized(v): stats["correct"]+=1
            else: failures.append(f"{row['file']} • {k}")
        allfindings=doc["findings"]+rules.evaluate(doc)
        risk=rules.score(allfindings)
        if risk["status"]=="Needs review":
            inconclusive.append(dict(image=row["file"],reasons=[f["rule_id"] for f in allfindings if f.get("required",True) and f["outcome"] in {"uncertain","unavailable"}]))
        for f in doc["findings"]:
            if not f["rule_id"].startswith("visual."): continue
            fam=f["rule_id"].split(".")[1]
            real=row["regions"].get(fam)
            flagged=f["outcome"]=="fail"
            c=visuals[fam]
            if real:
                c["positive"]+=1
                c["tp" if flagged else "fn"]+=1
                if flagged: overlaps[fam].append(iou(real,f["region"]))
            else:
                c["fp"]+=flagged
                if variant in {"clean","blur","glare","crop","jpeg","pattern"}:
                    c["control"]+=1
                    c["control_fp"]+=flagged
                    if f["outcome"]=="unavailable": c["abstained"]+=1
                    else: c["assessed_control"]+=1
        for k,v in doc["timings"].items(): stage[k].append(v)
    return dict(fields={k:dict(v,accuracy=ratios(v["correct"],v["expected"]),coverage=ratios(v["extracted"],v["expected"]),
                                adequate_coverage=ratios(v["adequate_confidence"],v["expected"])) for k,v in counts.items()},
                visual={k:dict(v,precision=ratios(v["tp"],v["tp"]+v["fp"]),recall=ratios(v["tp"],v["positive"]),
                               control_fpr=ratios(v["control_fp"],v["assessed_control"]),mean_box_iou=ratios(sum(overlaps[k]),len(overlaps[k]))) for k,v in visuals.items()},
                inconclusive=inconclusive,field_errors=failures,stages={k:percentiles(v) for k,v in stage.items()})


def api_latency():
    with tempfile.TemporaryDirectory(prefix="folio-bench-") as temp:
        os.environ["SCREENING_DATA"]=temp
        start=perf_counter()
        from fastapi.testclient import TestClient
        from screening import api,samples,storage
        with TestClient(api.app) as client:
            client.post("/api/login",json={"username":"reviewer","password":storage.password("reviewer")}).raise_for_status()
            first=client.get("/ready")
            first.raise_for_status()
            cold=round((perf_counter()-start)*1000,1)
            elapsed=[]
            for sid in ["passport-clean","passport-text","visa-mrv-b","aadhaar-clean","passport-blur"]*3:
                c=client.post("/api/cases").json()
                data=samples.sample_bytes(sid)
                start=perf_counter()
                resp=client.post(f"/api/cases/{c['id']}/upload",data={"version":c["version"]},files={"file":("sample.png",data,"image/png")})
                ms=(perf_counter()-start)*1000
                resp.raise_for_status()
                doc=resp.json()["documents"][0]
                if doc["attempts"][-1]["state"]=="Failed": raise RuntimeError("Processing failed during benchmark.")
                elapsed.append(round(ms,1))
        storage.engine.dispose()
        return dict(cold_import_migration_login_ready_ms=cold,warm_upload=percentiles(elapsed),observations_ms=elapsed,
                    meets_warm_p95_target=percentiles(elapsed)["p95_ms"]<5000)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=ROOT/"evaluation"/"results.json",type=Path)
    args=parser.parse_args()
    result=dict(cpu=hardware(),platform=platform.platform(),python=platform.python_version(),
                split="Harbor demo library; Estuary held-out template variant and distinct NORI FERN identity. Derivatives grouped by identity/template.",
                method="In-process multipart FastAPI TestClient with actual decoder, local OCR, rules, encrypted SQLite commit and JSON response. No network or browser transit. Cold startup includes Python app import, empty DB migration, login and first real OCR probe.",
                image_sizes=["1200x820","1200x615 cropped"],api=api_latency(),evaluation=evaluate())
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(args.output)


if __name__=="__main__":
    main()

