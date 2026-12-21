import base64
import hashlib
import hmac
import html
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from cryptography.fernet import InvalidToken
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import imaging, layers, pipeline_bridge, rules, samples, storage
from .contracts import Actor, Case, Correction, Decision, Login, Revision, Sample, SelectSample, Summary

# Stay below the multipart parser's 1 MiB in-memory spool threshold.
LIMIT = 900 * 1024
workers = BoundedSemaphore(2)
EDITABLE = {"category", "visa_type", "stay_duration", "duration", "stay_days", "valid_from", "valid_until", "expiry", "nationality"}


@asynccontextmanager
async def lifespan(_app):
    storage.migrate()
    storage.expire()
    yield


app = FastAPI(title="ForgeCatch • synthetic screening", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def guard(request, call_next):
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail":"Local origin required."}, 403)
    if request.url.path.endswith("/upload"):
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or int(size) > LIMIT + 16384:
            return JSONResponse({"detail":"Upload exceeds the size limit or has no declared length."}, 413)
    result = await call_next(request)
    result.headers.update({"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff",
                           "Referrer-Policy":"no-referrer", "X-Frame-Options":"DENY"})
    return result


@app.exception_handler(RequestValidationError)
async def invalid_input(_request, _exc):
    return JSONResponse({"detail":"Invalid request fields."}, 422)


@app.exception_handler(storage.VerificationCancelled)
async def cancelled(_request, _exc):
    return JSONResponse({"detail":"Verification cancelled."}, 410)


@app.exception_handler(storage.Stale)
async def stale(_request, _exc):
    return JSONResponse({"detail":"Evidence has changed. Reload this case before saving."}, 409)


def actor(request: Request):
    try:
        user = storage.cipher.decrypt(request.cookies.get("folio_session","").encode(), ttl=8*3600).decode()
        if user in {"admin","reviewer"}:
            return user
    except (InvalidToken, ValueError):
        pass
    raise HTTPException(401, "Sign in to the local workstation.")


@app.post("/api/login", response_model=Actor)
def login(body: Login, response: Response):
    if body.username not in {"reviewer","admin"} or not hmac.compare_digest(body.password.encode(), storage.password(body.username).encode()):
        raise HTTPException(401, "Invalid local credentials.")
    response.set_cookie("folio_session", storage.cipher.encrypt(body.username.encode()).decode(),
                        httponly=True, samesite="strict", max_age=8*3600)
    return dict(username=body.username, role=body.username)


@app.get("/api/me", response_model=Actor)
def me(user=Depends(actor)):
    return dict(username=user,role=user)


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("folio_session")
    return {"signed_out":True}


@app.get("/health")
def health():
    return {"status":"ok"}


@app.get("/api/ready")
@app.get("/ready")
def ready(response: Response):
    try:
        with storage.engine.connect() as db:
            db.exec_driver_sql("SELECT version FROM cases LIMIT 1")
        database = True
    except Exception:
        database = False
    ocr = imaging.readiness()
    if not (database and ocr):
        response.status_code = 503
    return {"database":database, "english_ocr":ocr}


@app.get("/api/samples", response_model=list[Sample])
def catalog(_user=Depends(actor)):
    return samples.catalog()


def load(cid):
    try:
        return storage.read(cid)
    except KeyError:
        raise HTTPException(404,"Unknown case.") from None


def evidence(case):
    return dict(case, events=storage.events(case["id"]), documents=[
        {k:v for k,v in doc.items() if not k.startswith("_") and k not in {"mrz","mrz_lines","mrz_confidence"}}
        for doc in case["documents"]])


def revision(cid, version):
    case = load(cid)
    if case["version"] != version:
        raise storage.Stale()
    return case


def document(case, did):
    for doc in case["documents"]:
        if doc["id"] == did:
            return doc
    raise HTTPException(404,"Unknown document.")


@app.get("/api/cases", response_model=list[Summary])
def queue(view: Literal["history", "flagged", "pending"] = "history", _user=Depends(actor)):
    return storage.cases(view)


@app.post("/api/cases", response_model=Case)
def create(user=Depends(actor)):
    return evidence(load(storage.create(user, rules.rollup([], []))))


@app.get("/api/cases/{cid}", response_model=Case)
def detail(cid: str, _user=Depends(actor)):
    return evidence(load(cid))


def refresh(case):
    for doc in case["documents"]:
        doc["findings"] = doc["_observations"] + rules.evaluate(doc, records_available=os.getenv("SCREENING_RECORDS","on") != "off")
        if doc["attempts"][-1]["state"] == "Failed":
            doc["findings"].append(imaging.finding("processing.failed","unavailable",
                "The latest attempt failed. Retry before relying on the available evidence.",source="Processing attempt"))
        doc["score"] = rules.score(doc["findings"])
    case["findings"] = rules.compare(case["documents"])
    case["score"] = rules.rollup(case["documents"],case["findings"])
    case["status"] = "Open"


def process(case, data, sample_id, user, action, token, old=None, override=None, verification_id=None):
    expected = case["version"]
    if not workers.acquire(blocking=False):
        raise HTTPException(429,"OCR is busy. Retry shortly.")
    try:
        if verification_id:
            def checkpoint():
                storage.check_verification(case["id"], user, verification_id)
            analysis = imaging.analyze(data, override, checkpoint=checkpoint)
            checkpoint()
        else:
            analysis = imaging.analyze(data, override)
        preview = analysis.pop("preview",None)
        lines = analysis.pop("mrz", [])
        analysis.pop("mrz_lines", None)
        if lines:
            try:
                analysis["_mrz_parsed"] = rules.parse_mrz(lines)
            except ValueError as error:
                analysis["_mrz_error"] = str(error)
        if analysis["type"] == "Aadhaar" or any(f.get("field") == "masked_id" for f in analysis.get("findings", [])):
            preview = None
        doc = dict(analysis, id=old["id"] if old else "D-"+uuid4().hex[:8].upper(),
                   version=(old["version"] if old else 0)+1, has_preview=bool(preview),
                   _preview=base64.b64encode(preview).decode() if preview else None,
                   _sample=sample_id, _override=override, _observations=analysis["findings"])
        attempts = list(old["attempts"]) if old else []
        attempts.append(dict(at=storage.now(),state="Completed",detail="Local image analysis completed."))
        doc["attempts"] = attempts
        if old:
            for key, field in doc["fields"].items():
                previous = old["fields"].get(key,{})
                if previous.get("reviewer_value") and old["type"] == doc["type"]:
                    field.update(reviewer_value=previous["reviewer_value"],review_state="reviewed")
            case["documents"][case["documents"].index(old)] = doc
        else:
            case["documents"].append(doc)
        refresh(case)
        # Validate the public contract before committing a complete snapshot.
        Case.model_validate(evidence(case))
        storage.save(case,expected,user,[action,"Analysis completed"],token,verification_id)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        if isinstance(exc, ValueError) and type(exc).__module__.startswith("pydantic"):
            raise
        # Preserve the last completed analysis and a visible, retryable failure.
        case = revision(case["id"],expected)
        if old:
            doc = document(case,old["id"])
        else:
            doc = dict(id="D-"+uuid4().hex[:8].upper(),type="Unknown",fields={},width=0,height=0,
                       version=1,has_preview=False,attempts=[],_sample=sample_id,_override=override,_observations=[])
            case["documents"].append(doc)
        doc["attempts"].append(dict(at=storage.now(),state="Failed",detail="Image processing failed. Check OCR readiness and retry."))
        refresh(case)
        storage.save(case,expected,user,[action,"Processing attempt failed"],token,verification_id)
    finally:
        workers.release()
    return evidence(case)


def replay(cid, version, operation, verification_id=None):
    if verification_id:
        operation = f"{operation}|{verification_id}"
    token = hashlib.sha256(f"{version}|{operation}".encode()).hexdigest()
    return token, evidence(load(cid)) if storage.committed(cid,token) else None


@app.post("/api/cases/{cid}/samples",response_model=Case)
def add_sample(cid: str, body: SelectSample, verification_id: UUID | None = None, user=Depends(actor)):
    token, previous = replay(cid,body.version,"sample/"+body.sample_id,verification_id)
    if previous:
        return previous
    case = revision(cid,body.version)
    if body.sample_id not in {s["id"] for s in samples.catalog()}:
        raise HTTPException(404,"Unknown sample.")
    return process(case,samples.sample_bytes(body.sample_id),body.sample_id,user,"Synthetic sample loaded",token,verification_id=verification_id)


@app.post("/api/cases/{cid}/upload",response_model=Case)
def upload(cid: str, verification_id: UUID | None = None, version: int=Form(...), file: UploadFile=File(...), user=Depends(actor)):
    data = file.file.read(LIMIT+1)
    if len(data)>LIMIT:
        raise HTTPException(413,"Maximum image size is 900 KiB.")
    sample_id = samples.identify(data)
    if not sample_id:
        raise HTTPException(422,"Choose a registered synthetic PNG or JPEG from the supplied sample pack.")
    token, previous = replay(cid,version,"upload/"+hashlib.sha256(data).hexdigest(),verification_id)
    return previous or process(revision(cid,version),data,sample_id,user,"Synthetic upload accepted",token,verification_id=verification_id)


@app.post("/api/screen")
def screen_ocr_then_ssim(
    front: UploadFile = File(...),
    back: UploadFile | None = File(None),
    doc_type: str | None = Form(None),
    _user=Depends(actor),
):
    """Run Stage 1 (ocr_module: OCR + QR + face compare) followed by Stage 2 (SSIM)."""
    front_bytes = front.file.read(pipeline_bridge.MAX_UPLOAD_BYTES + 1)
    if len(front_bytes) > pipeline_bridge.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Maximum image size is 10 MiB.")
    back_bytes = None
    back_name = None
    if back is not None:
        raw_back = back.file.read(pipeline_bridge.MAX_UPLOAD_BYTES + 1)
        if len(raw_back) > pipeline_bridge.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Maximum image size is 10 MiB.")
        if raw_back or (back.filename or "").strip():
            back_bytes = raw_back
            back_name = back.filename or "back.png"
    try:
        return pipeline_bridge.run_ocr_then_ssim(
            front_bytes,
            front.filename or "front.png",
            back_bytes,
            back_name,
            doc_type=doc_type,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/cases/{cid}/verifications/{verification_id}/cancel")
def cancel_verification(cid: str, verification_id: UUID, user=Depends(actor)):
    load(cid)
    return {"state":storage.cancel_verification(cid, user, verification_id)}


@app.post("/api/cases/{cid}/documents/{did}/retry",response_model=Case)
def retry(cid: str,did: str,body: Revision,user=Depends(actor)):
    token, previous = replay(cid,body.version,"retry/"+did)
    if previous:
        return previous
    case = revision(cid,body.version)
    doc = document(case,did)
    return process(case,samples.sample_bytes(doc["_sample"]),doc["_sample"],user,"Analysis retried",token,doc,doc["_override"])


def safe_text(value):
    if not value or not value.strip() or re.search(r"(?:\d[\W_]*){12}|DEMO1\.",value,re.I) or any(ord(c)<32 for c in value):
        raise HTTPException(422,"Use a short synthetic review note without identifiers.")
    return value.strip()


@app.patch("/api/cases/{cid}/documents/{did}",response_model=Case)
def correct(cid: str,did: str,body: Correction,user=Depends(actor)):
    case = revision(cid,body.version)
    doc = document(case,did)
    if body.type and body.field is None:
        token,_ = replay(cid,body.version,"type/"+did+"/"+body.type)
        return process(case,samples.sample_bytes(doc["_sample"]),doc["_sample"],user,"Document type overridden",token,doc,body.type)
    if body.type or body.field not in EDITABLE or body.field not in doc["fields"]:
        raise HTTPException(422,"Select an editable printed field.")
    doc["fields"][body.field].update(reviewer_value=safe_text(body.value),review_state="reviewed")
    doc["version"] += 1
    refresh(case)
    storage.save(case,body.version,user,["Corrected printed field "+body.field])
    return evidence(case)


@app.get("/api/cases/{cid}/documents/{did}/original")
def original(cid: str, did: str, _user=Depends(actor)):
    doc = document(load(cid), did)
    if not doc["has_preview"]:
        raise HTTPException(404, "Preview suppressed.")
    # Upload admission matches decoded pixels to this bundled synthetic source.
    data = samples.sample_bytes(doc["_sample"])
    return Response(data, media_type="image/jpeg" if data.startswith(bytes.fromhex("ffd8")) else "image/png")


@app.get("/api/cases/{cid}/documents/{did}/preview")
def preview(cid: str,did: str,_user=Depends(actor)):
    doc = document(load(cid),did)
    if not doc["has_preview"]:
        raise HTTPException(404,"Preview suppressed.")
    return Response(base64.b64decode(doc["_preview"]),media_type="image/png")


@app.get("/api/cases/{cid}/documents/{did}/layers/{layer}")
def detection_layer(cid: str, did: str, layer: layers.Layer, _user=Depends(actor)):
    doc = document(load(cid), did)
    if not doc["has_preview"]:
        raise HTTPException(404, "Preview suppressed.")
    try:
        data = layers.render(doc["_sample"], layer)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(data, media_type="image/png")


@app.post("/api/cases/{cid}/decisions",response_model=Case)
def decide(cid: str,body: Decision,user=Depends(actor)):
    case = revision(cid,body.version)
    if not case["documents"]:
        raise HTTPException(422,"Add evidence before recording a decision.")
    case["decisions"].append(dict(version=body.version,at=storage.now(),actor=user,
                                  disposition=body.disposition,reason=safe_text(body.reason)))
    case["status"] = "Reviewed"
    storage.save(case,body.version,user,["Review decision recorded"])
    return evidence(case)


@app.get("/api/cases/{cid}/report",response_class=HTMLResponse)
def report(cid: str,user=Depends(actor)):
    case = load(cid)
    esc = lambda v: html.escape(str(v))
    parts = ["<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>ForgeCatch | Redacted case report</title><style>html{background:#031427;color:#d3e4fe}body{font:14px/1.55 Inter,system-ui,sans-serif;font-variant-numeric:tabular-nums lining-nums;max-width:840px;margin:2rem auto;padding:0 1rem;overflow-wrap:anywhere}h1{font-size:2rem;letter-spacing:-.02em}h1,h2{font-weight:600}h2{border-bottom:1px solid #334155;padding-bottom:.5rem;margin-top:2rem}ul{background:#102034;border:1px solid #334155;border-radius:8px;padding:1rem 2rem}li{margin:.5rem 0}button{background:#059669;color:#001c10;border:0;border-radius:4px;padding:.5rem 1rem;cursor:pointer;font:inherit;font-weight:600}button:focus-visible{outline:2px solid #68dba9;outline-offset:3px}@media print{html,ul{background:white;color:black}body{margin:0}button{display:none}h2{break-after:avoid}}</style>",
             "<button onclick='window.print()'>Print report</button><p>Synthetic demo </p>",
             f"<h1>Screening report · {esc(cid)}</h1><p>Evidence version {case['version']} · {esc(case['status'])}</p>",
             "<p>For human review of synthetic evidence. This screening cannot establish authenticity, identity or legal status.</p>",
             f"<h2>Case assessment</h2><p>{esc(case['score']['level'])} · {esc(case['score']['total'])}/100 · {esc(case['score']['status'])}</p>"]
    summary = case["score"]
    parts.append(f"<p>Baseline {summary['baseline']} · Evidence coverage {summary['coverage']}% · Policy {esc(summary['version'])}</p>")
    parts.append("<ul>" + "".join(f"<li>{esc(group)} · {points} points</li>" for group,points in summary["contributions"].items()) + "</ul>")
    for reason in summary["overrides"]:
        parts.append(f"<p>Priority override · {esc(reason)}</p>")
    for doc in case["documents"]:
        parts.append(f"<h2>{esc(doc['type'])} · {esc(doc['id'])}</h2><p>Analysis v{doc['version']} · {esc(doc['score']['level'])} · {doc['score']['total']}/100</p><ul>")
        for f in doc["findings"]:
            parts.append(f"<li>{esc(f['rule_id'])} · {esc(f['source'])} · {esc(f['outcome'])} — {esc(f['explanation'])}</li>")
        parts.append("</ul>")
    parts.append("<h2>Case comparisons</h2>")
    for f in case["findings"]:
        ids = ", ".join(f.get("document_ids",[]))
        parts.append(f"<p>{esc(ids)} · {esc(f['outcome'])} · {esc(f['explanation'])}</p>")
    parts.append("<h2>Human review</h2>")
    for d in case["decisions"]:
        parts.append(f"<p>{esc(d['actor'])} · {esc(d['at'])} · v{d['version']} · {esc(d['disposition'])}<br>{esc(d['reason'])}</p>")
    with storage.engine.begin() as db:
        storage.audit(db,cid,case["version"],user,"Redacted report exported")
    return HTMLResponse("".join(parts))


@app.post("/api/admin/expire")
def expire(user=Depends(actor)):
    if user != "admin":
        raise HTTPException(403,"Administrator permission required.")
    return {"expired":storage.expire()}


dist = Path(__file__).resolve().parent.parent/"dist"
if dist.exists():
    app.mount("/",StaticFiles(directory=dist,html=True),name="workstation")
