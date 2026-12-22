"""Bound uploads before multipart parsing. Never pass a caller's filenames to a worker."""

import asyncio
from concurrent.futures import ThreadPoolExecutor, wait
import hmac
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from threading import BoundedSemaphore

from starlette.responses import JSONResponse
from starlette.formparsers import MultiPartParser

MAX = 10 * 1024**2
LIMIT = 2 * MAX + 16384
MultiPartParser.spool_max_size = LIMIT
ROOT = Path(__file__).resolve().parent.parent
PYTHON = (
    ROOT / ".venv-ocr" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def worker_key():
    key = os.environ.get("FORGECATCH_OCR_TOKEN", "").encode()
    if len(key) < 32:
        raise RuntimeError("OCR service token is not configured.")
    return key


class BodyGuard:
    def __init__(self, app, worker=False):
        self.app, self.worker = app, worker
        self.slots = BoundedSemaphore(3)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def reject(code, message):
            await JSONResponse({"detail": message}, code, headers=HEADERS)(
                scope, receive, send
            )

        headers = dict(scope["headers"])
        if self.worker and scope["path"].startswith("/api/"):
            try:
                authorized = hmac.compare_digest(
                    headers.get(b"authorization", b""), b"Bearer " + worker_key()
                )
            except RuntimeError:
                authorized = False
            if not authorized:
                return await reject(401, "Worker authentication required.")
        if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            return await self.app(scope, receive, send)
        declared = headers.get(b"content-length", b"0")
        multipart = headers.get(b"content-type", b"").lower().startswith(b"multipart/")
        limit = LIMIT if multipart else 16384
        if len(declared) > 9 or not declared.isdigit() or int(declared) > limit:
            return await reject(413, "Request size limit exceeded.")
        if multipart and not self.slots.acquire(False):
            return await reject(429, "Upload capacity reached.")
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(30):
                    while True:
                        chunk = await receive()
                        if chunk["type"] == "http.disconnect":
                            return
                        body.extend(chunk.get("body", b""))
                        if len(body) > limit:
                            return await reject(413, "Request size limit exceeded.")
                        if not chunk.get("more_body"):
                            break
            except TimeoutError:
                return await reject(408, "Upload timed out.")
            consumed = False

            async def replay():
                nonlocal consumed
                if consumed:
                    return await receive()
                consumed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, send)
        finally:
            if multipart:
                self.slots.release()


def validate(raw, name):
    from .ssim_preprocessing import ALLOWED_EXTENSIONS, FORMAT_META, decode

    if len(raw) > MAX:
        raise ValueError("Maximum image size is 10 MiB.")
    suffix = Path(name or "").suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported image format. Upload PNG, JPG, JPEG, WEBP, BMP, GIF, AVIF, JP2, PPM, QOI, TGA, or ICO."
        )
    try:
        image, fmt = decode(raw)
    except (ValueError, OverflowError):
        raise ValueError(
            "Upload a valid single-frame image (PNG, JPG, JPEG, WEBP, BMP, GIF, AVIF, JP2, PPM, QOI, TGA, or ICO) within the dimension limits."
        ) from None
    h, w = image.shape[:2]
    if min(h, w) < 40 or max(h, w) > 5 * min(h, w):
        raise ValueError("Unsupported image dimensions.")
    return image, FORMAT_META[fmt][0]


def _encode_chunks(chunks: list[bytes]) -> bytes:
    out = bytearray(len(chunks).to_bytes(4, "big"))
    for chunk in chunks:
        out.extend(len(chunk).to_bytes(4, "big"))
        out.extend(chunk)
    return bytes(out)


def run_worker(
    python,
    front,
    back,
    kind,
    checkpoint=lambda: None,
    progress=lambda stage: None,
    *,
    ref_front: bytes | None = None,
    ref_back: bytes | None = None,
    ref_flags: dict | None = None,
):
    if not python.is_file():
        raise RuntimeError("Local OCR environment unavailable.")
    with tempfile.TemporaryDirectory(prefix="forgecatch-") as folder:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("SCREENING_", "FORGECATCH_"))
        }
        env.update(
            TMPDIR=folder,
            TEMP=folder,
            TMP=folder,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            OPENCV_IO_MAX_IMAGE_PIXELS="20000000",
            OCR_ALLOW_MODEL_DOWNLOAD="0",
            LOCAL_REFERENCE_TEXT="0" if os.getenv("SCREENING_REFERENCE_MODE","on").lower()=="off" else "1",
            DISABLE_MODEL_SOURCE_CHECK="True",
            HF_HUB_OFFLINE="1",
        )
        with_refs = bool(ref_front or ref_back or ref_flags)
        cmd = [str(python), "-m", "ocr_module.bridge", "--pipe", "--doc-type", kind]
        if with_refs:
            cmd.append("--with-refs")
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )
        deadline = time.monotonic() + 120
        if with_refs:
            data = _encode_chunks(
                [
                    front,
                    back or b"",
                    ref_front or b"",
                    ref_back or b"",
                    json.dumps(ref_flags or {}).encode("utf-8"),
                ]
            )
        else:
            data = len(front).to_bytes(4, "big") + front + (back or b"")
        last = 0
        # Keep stdin and stdout under one communicate call. Python 3.12 can
        # leave a partially written stdin pipe stalled on a timed retry.
        with ThreadPoolExecutor(max_workers=1) as io:
            output = io.submit(proc.communicate, data)
            try:
                while True:
                    checkpoint()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("OCR timed out.")
                    if wait([output], timeout=min(remaining, 0.25)).done:
                        out, _ = output.result()
                        break
                    try:
                        stage = int((Path(folder) / "stage").read_text())
                        if stage != last and 3 <= stage <= 11:
                            last = stage
                            progress(stage)
                    except (OSError, ValueError):
                        pass
            finally:
                if not output.done():
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                            capture_output=True,
                        )
                    else:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
        if proc.returncode == 2:
            raise ValueError("Document type or sides could not be confirmed.")
        if proc.returncode or not out:
            raise RuntimeError("Local OCR processing failed.")
        try:
            return json.loads(out.splitlines()[-1])
        except (ValueError, IndexError):
            raise RuntimeError("Invalid worker response.") from None


def run_reference_text_worker(
    python,
    ref_front,
    ref_back,
    kind,
    checkpoint=lambda: None,
):
    """Extract allowlisted original text fields from matched reference sides."""
    if not python.is_file() or (not ref_front and not ref_back):
        return {}
    with tempfile.TemporaryDirectory(prefix="forgecatch-ref-") as folder:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("SCREENING_", "FORGECATCH_"))
        }
        env.update(
            TMPDIR=folder,
            TEMP=folder,
            TMP=folder,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            OPENCV_IO_MAX_IMAGE_PIXELS="20000000",
            OCR_ALLOW_MODEL_DOWNLOAD="0",
            DISABLE_MODEL_SOURCE_CHECK="True",
            HF_HUB_OFFLINE="1",
        )
        cmd = [
            str(python),
            "-m",
            "ocr_module.bridge",
            "--pipe",
            "--ref-text-only",
            "--doc-type",
            kind,
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )
        deadline = time.monotonic() + 60
        data = _encode_chunks([ref_front or b"", ref_back or b""])
        with ThreadPoolExecutor(max_workers=1) as io:
            output = io.submit(proc.communicate, data)
            try:
                while True:
                    checkpoint()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Reference OCR timed out.")
                    if wait([output], timeout=min(remaining, 0.25)).done:
                        out, _ = output.result()
                        break
            finally:
                if not output.done():
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                            capture_output=True,
                        )
                    else:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
        if proc.returncode or not out:
            return {}
        try:
            payload = json.loads(out.splitlines()[-1])
        except (ValueError, IndexError):
            return {}
        values = payload.get("reference_values")
        return values if isinstance(values, dict) else {}

