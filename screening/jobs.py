"""Single-workstation jobs. SQLite is authoritative. Images live only in bounded RAM."""

import asyncio
import time
from collections import OrderedDict
from threading import Lock, Thread
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from . import pipeline_bridge as pipeline, storage
from .assessment import STAGES, Check, decide
from .case_status import status_for
from .contracts import Screening, VerificationJob
from .transport import MAX

live = {}
cache = OrderedDict()
mutex = Lock()


def purge():
    with mutex:
        while cache and (
            len(cache) > 4 or next(iter(cache.values()))[0] < time.monotonic()
        ):
            cache.popitem(last=False)


def job_row(cid, jid):
    for row in storage.jobs(cid):
        if row["id"] == str(jid):
            if row["state"] == "running":
                with mutex:
                    row.update(live.get(str(jid), {}))
            return row
    raise HTTPException(404, "Unknown verification.")


async def inputs(request):
    async with request.form(max_files=3, max_fields=5) as form:
        if set(form) - {"front", "back", "doc_type", "version", "retry"} or len(
            form
        ) != len(form.multi_items()):
            raise HTTPException(400, "Unexpected or duplicate fields.")
        kind = form.get("doc_type")
        front, back = form.get("front"), form.get("back") or None
        if kind not in ("aadhaar", "pan") or not hasattr(front, "file"):
            raise HTTPException(400, "Choose Aadhaar or PAN and attach an image.")
        if kind == "aadhaar" and not hasattr(back, "file"):
            raise HTTPException(400, "Aadhaar requires two images.")
        if kind == "pan" and back:
            raise HTTPException(400, "PAN accepts only one image.")
        args = []
        for upload in (front, back):
            if not upload:
                args.extend([None, None])
                continue
            raw = await upload.read(MAX + 1)
            if len(raw) > MAX:
                raise HTTPException(413, "Maximum image size is 10 MiB.")
            args.extend([raw, upload.filename])
        return (*args, kind), form.get("version"), form.get("retry")


def _sanitize_portraits(values):
    raw = values.get("portrait") if isinstance(values, dict) else None
    if not isinstance(raw, dict):
        return None
    cleaned = {}
    for key in ("ocr", "qr", "reference_qr"):
        val = raw.get(key)
        if (
            isinstance(val, str)
            and val.startswith(("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"))
            and len(val) <= 250_000
        ):
            cleaned[key] = val
    if not cleaned:
        return None
    source = raw.get("ocr_source")
    if isinstance(source, str) and len(source) <= 100:
        cleaned["ocr_source"] = source
    return cleaned


def execute(case, job, user, inputs, retry, slots, validated_images=None):
    cid = case["id"]
    last_stage = 1

    def checkpoint():
        if job_row(cid, job)["state"] != "running":
            raise storage.VerificationCancelled()

    def progress(stage, checks=None):
        nonlocal last_stage
        last_stage = stage
        if checks:
            outcomes = {}
            for item in checks:
                if item.required or item.status == "NOT_APPLICABLE":
                    key = str(item.stage)
                    if outcomes.get(key, "PASS") == "PASS":
                        outcomes[key] = item.status
            with mutex:
                live[job] = dict(
                    outcomes=outcomes, checks=[c.model_dump() for c in checks]
                )
        storage.advance(cid, job, stage)

    try:
        result = {}
        try:
            result = pipeline.run_ocr_then_ssim(
                *inputs,
                progress=progress,
                checkpoint=checkpoint,
                validated_images=validated_images,
            )
            assessment = result["assessment"]
            layers = result["layers"]
            values = result.get("review_values", {})
        except storage.VerificationCancelled:
            raise
        except Exception:
            explanation = f"Processing stopped during {STAGES[last_stage - 1].lower()}."
            assessment = decide(
                [Check(
                    id="processing",
                    stage=last_stage,
                    status="FAIL",
                    required=True,
                    source="Pipeline supervisor",
                    measurement={},
                    explanation=explanation,
                    action="Check worker readiness and retry the upload.",
                )],
                failed=True,
            )
            assessment.explanation = explanation
            layers = []
            values = {}
        checkpoint()
        version = case["version"]
        reading = Screening(
            id=job,
            kind=inputs[-1],
            at=storage.now(),
            actor=user,
            version=version + 1,
            retry=retry,
            assessment=assessment,
        )
        record = reading.model_dump()
        if result.get("_originals"):
            record["_originals"] = result["_originals"]
        case.setdefault("screenings", []).append(record)
        case["status"] = "Open"
        case["status"] = status_for(case)
        with mutex:
            if layers or values:
                cache[(cid, job)] = (time.monotonic() + 300, layers, values)
        storage.save(
            case,
            version,
            user,
            [
                (
                    "Rejected · " + reading.assessment.verdict
                    if reading.assessment.rejected
                    else "Verification " + reading.assessment.verdict
                )
                + " · "
                + job
            ],
            job=job,
            portraits=_sanitize_portraits(values),
        )
        purge()
    except storage.VerificationCancelled:
        with mutex:
            cache.pop((cid, job), None)
    except Exception as exc:
        with mutex:
            cache.pop((cid, job), None)
        try:
            storage.advance(
                cid, job, 13, "conflict" if isinstance(exc, storage.Stale) else "failed"
            )
        except storage.VerificationCancelled:
            pass
    finally:
        with mutex:
            live.pop(job, None)
        slots.release()


def routes(actor, revision, slots):
    router = APIRouter(prefix="/api/cases/{cid}/jobs")

    @router.post("/{jid}", status_code=202, response_model=VerificationJob)
    async def submit(cid: str, jid: UUID, request: Request, user=Depends(actor)):
        job = str(jid)
        if any(r["id"] == job for r in storage.jobs(cid)):
            return job_row(cid, job)
        args, version, retry = await inputs(request)
        if not isinstance(version, str) or not version.isdecimal() or len(version) > 9:
            raise HTTPException(400, "Supply the case version.")
        case = revision(cid, int(version))
        if retry is not None and (
            not isinstance(retry, str)
            or not any(
                r["id"] == retry and r["kind"] == args[-1]
                for r in case.get("screenings", [])
            )
        ):
            raise HTTPException(400, "Invalid retry target.")
        if not slots.acquire(False):
            raise HTTPException(429, "Processing capacity reached.")
        try:
            from starlette.concurrency import run_in_threadpool

            validated_images = await run_in_threadpool(pipeline.validate_pair, *args)
            storage.start_job(cid, job, user, int(version), args[-1], retry)
            Thread(
                target=execute,
                args=(case, job, user, args, retry, slots, validated_images),
                daemon=True,
            ).start()
        except Exception as exc:
            slots.release()
            if isinstance(exc, ValueError):
                raise HTTPException(400, str(exc)) from None
            raise
        return job_row(cid, job)

    @router.get("/{jid}", response_model=VerificationJob)
    def poll(cid: str, jid: UUID, user=Depends(actor)):
        return job_row(cid, jid)

    @router.get("/{jid}/events")
    async def events(cid: str, jid: UUID, request: Request, user=Depends(actor)):
        async def stream():
            last = None
            while storage.session(request.cookies.get("folio_session", "")) == user:
                row = job_row(cid, jid)
                if row != last:
                    yield (
                        "data: "
                        + VerificationJob.model_validate(row).model_dump_json()
                        + "\n\n"
                    )
                    last = row
                if row["state"] != "running":
                    return
                await asyncio.sleep(0.15)

        return StreamingResponse(stream(), media_type="text/event-stream")

    def read_preview(cid, jid, user):
        row = job_row(cid, jid)
        purge()
        with mutex:
            item = (
                cache.get((cid, str(jid)))
                if row["state"] in ("completed", "failed") and user == row["actor"]
                else None
            )
        return item[1:] if item else ([], {})

    @router.get("/{jid}/layers")
    def layers(cid: str, jid: UUID, user=Depends(actor)):
        return read_preview(cid, jid, user)[0]

    @router.get("/{jid}/preview")
    def preview(cid: str, jid: UUID, user=Depends(actor)):
        layers, values = read_preview(cid, jid, user)
        return {"layers": layers, "values": values}

    @router.get("/{jid}/portraits")
    def portraits(cid: str, jid: UUID, _user=Depends(actor)):
        job_row(cid, jid)
        return {"portrait": storage.read_portraits(cid, jid)}

    @router.post("/{jid}/cancel", response_model=VerificationJob)
    def cancel(cid: str, jid: UUID, user=Depends(actor)):
        row = job_row(cid, jid)
        if row["actor"] != user:
            raise HTTPException(403, "Only the operator may cancel.")
        if row["state"] == "running":
            try:
                storage.advance(cid, str(jid), row["stage"], "cancelled")
            except storage.VerificationCancelled:
                pass
        return job_row(cid, jid)

    return router
