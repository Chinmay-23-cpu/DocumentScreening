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
import atexit
from threading import BoundedSemaphore, Lock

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


def _worker_env(folder: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SCREENING_", "FORGECATCH_"))
    }
    env.update(
        TMPDIR=folder,
        TEMP=folder,
        TMP=folder,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OPENCV_IO_MAX_IMAGE_PIXELS="20000000",
        OCR_ALLOW_MODEL_DOWNLOAD="0",
        LOCAL_REFERENCE_TEXT="0" if os.getenv("SCREENING_REFERENCE_MODE", "on").lower() == "off" else "1",
        DISABLE_MODEL_SOURCE_CHECK="True",
        HF_HUB_OFFLINE="1",
    )
    return env


def _kill_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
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
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _read_exact_pipe(stream, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            raise EOFError("Warm OCR worker closed pipe.")
        buf.extend(chunk)
    return bytes(buf)


def _exchange_framed(proc: subprocess.Popen, data: bytes) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(data)
    proc.stdin.flush()
    length_raw = _read_exact_pipe(proc.stdout, 4)
    length = int.from_bytes(length_raw, "big")
    if length <= 0 or length > 64 * 1024 * 1024:
        raise RuntimeError("Invalid worker response length.")
    body = _read_exact_pipe(proc.stdout, length)
    return json.loads(body.decode("utf-8"))


_MAX_WORKER_REQUESTS = 100
_MAX_RESPONSE_RETRIES = 1


class _WarmWorker:
    def __init__(self, python: Path) -> None:
        self.python = python
        self._lock = Lock()
        self._proc: subprocess.Popen | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._requests = 0

    def _spawn_locked(self) -> tuple[subprocess.Popen, str]:
        self._stop_locked()
        tmpdir = tempfile.TemporaryDirectory(prefix="forgecatch-warm-")
        proc = subprocess.Popen(
            [str(self.python), "-m", "ocr_module.bridge", "--server"],
            cwd=ROOT,
            env=_worker_env(tmpdir.name),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )
        self._tmpdir = tmpdir
        self._proc = proc
        self._requests = 0
        return proc, tmpdir.name

    def _stop_locked(self, *, force: bool = False) -> None:
        proc, tmpdir = self._proc, self._tmpdir
        self._proc = None
        self._tmpdir = None
        self._requests = 0
        if proc is not None:
            if proc.poll() is None:
                if force:
                    _kill_proc(proc)
                else:
                    try:
                        if proc.stdin is not None:
                            meta = json.dumps({"op": "shutdown"}).encode("utf-8")
                            proc.stdin.write(_encode_chunks([meta]))
                            proc.stdin.flush()
                            proc.stdin.close()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        _kill_proc(proc)
            else:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        if tmpdir is not None:
            tmpdir.cleanup()

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def call(
        self,
        chunks: list[bytes],
        *,
        timeout_s: float,
        checkpoint=lambda: None,
        progress=None,
    ) -> tuple[int, dict]:
        payload = _encode_chunks(chunks)
        with self._lock:
            for attempt in range(_MAX_RESPONSE_RETRIES + 1):
                if (
                    self._proc is None
                    or self._proc.poll() is not None
                    or self._tmpdir is None
                    or self._requests >= _MAX_WORKER_REQUESTS
                ):
                    proc, folder = self._spawn_locked()
                else:
                    proc, folder = self._proc, self._tmpdir.name

                stage_path = Path(folder) / "stage"
                try:
                    stage_path.unlink(missing_ok=True)
                except OSError:
                    pass

                deadline = time.monotonic() + timeout_s
                last = 0
                should_retry = False
                with ThreadPoolExecutor(max_workers=1) as io:
                    future = io.submit(_exchange_framed, proc, payload)
                    try:
                        while True:
                            checkpoint()
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise TimeoutError("OCR timed out.")
                            if wait([future], timeout=min(remaining, 0.1)).done:
                                try:
                                    response = future.result()
                                except (EOFError, BrokenPipeError, OSError):
                                    self._stop_locked(force=True)
                                    if attempt < _MAX_RESPONSE_RETRIES:
                                        should_retry = True
                                        break
                                    raise RuntimeError("Local OCR processing failed.") from None
                                self._requests += 1
                                code = int(response.get("code", 1))
                                result = response.get("payload")
                                if not isinstance(result, dict):
                                    raise RuntimeError("Invalid worker response.")
                                return code, result
                            if progress is not None:
                                try:
                                    stage = int(stage_path.read_text())
                                    if stage != last and 3 <= stage <= 11:
                                        last = stage
                                        progress(stage)
                                except (OSError, ValueError):
                                    pass
                    except BaseException:
                        if not future.done():
                            self._stop_locked(force=True)
                        raise
                if not should_retry:
                    break
        raise RuntimeError("Local OCR processing failed.")


_POOL_LOCK = Lock()
_WORKERS: dict[Path, _WarmWorker] = {}


def _get_worker(python: Path) -> _WarmWorker:
    key = python.resolve()
    with _POOL_LOCK:
        worker = _WORKERS.get(key)
        if worker is None:
            worker = _WarmWorker(python)
            _WORKERS[key] = worker
        return worker


def prewarm_worker(python: Path = PYTHON) -> bool:
    """Spawn and load models inside the persistent worker in the background."""
    if os.getenv("SCREENING_SINGLE_USE_WORKER") == "1" or not python.is_file():
        return False
    try:
        meta = json.dumps({"op": "warmup"}).encode("utf-8")
        code, _ = _get_worker(python).call([meta], timeout_s=90.0)
        return code == 0
    except Exception:
        return False


def shutdown_workers() -> None:
    with _POOL_LOCK:
        workers = list(_WORKERS.values())
        _WORKERS.clear()
    for worker in workers:
        try:
            worker.close()
        except Exception:
            pass


atexit.register(shutdown_workers)


def _run_worker_single_use(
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
    with tempfile.TemporaryDirectory(prefix="forgecatch-") as folder:
        env = _worker_env(folder)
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
                    if wait([output], timeout=min(remaining, 0.1)).done:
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
                    _kill_proc(proc)
        if proc.returncode == 2:
            raise ValueError("Document type or sides could not be confirmed.")
        if proc.returncode or not out:
            raise RuntimeError("Local OCR processing failed.")
        try:
            return json.loads(out.splitlines()[-1])
        except (ValueError, IndexError):
            raise RuntimeError("Invalid worker response.") from None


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
    if os.getenv("SCREENING_SINGLE_USE_WORKER") == "1":
        return _run_worker_single_use(
            python,
            front,
            back,
            kind,
            checkpoint=checkpoint,
            progress=progress,
            ref_front=ref_front,
            ref_back=ref_back,
            ref_flags=ref_flags,
        )
    local_ref_text = os.getenv("SCREENING_REFERENCE_MODE", "on").lower() != "off"
    meta = json.dumps(
        {
            "op": "verify",
            "doc_type": kind,
            "local_ref_text": local_ref_text,
        }
    ).encode("utf-8")
    chunks = [meta, front, back or b""]
    if ref_front or ref_back or ref_flags:
        chunks.extend(
            [
                ref_front or b"",
                ref_back or b"",
                json.dumps(ref_flags or {}).encode("utf-8"),
            ]
        )
    code, payload = _get_worker(Path(python)).call(
        chunks, timeout_s=120.0, checkpoint=checkpoint, progress=progress
    )
    if code == 2:
        raise ValueError("Document type or sides could not be confirmed.")
    if code != 0:
        raise RuntimeError("Local OCR processing failed.")
    return payload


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
    if os.getenv("SCREENING_SINGLE_USE_WORKER") == "1":
        with tempfile.TemporaryDirectory(prefix="forgecatch-ref-") as folder:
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
                env=_worker_env(folder),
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
                        if wait([output], timeout=min(remaining, 0.1)).done:
                            out, _ = output.result()
                            break
                finally:
                    if not output.done():
                        _kill_proc(proc)
            if proc.returncode or not out:
                return {}
            try:
                payload = json.loads(out.splitlines()[-1])
            except (ValueError, IndexError):
                return {}
            values = payload.get("reference_values")
            return values if isinstance(values, dict) else {}

    meta = json.dumps({"op": "ref_text", "doc_type": kind}).encode("utf-8")
    code, payload = _get_worker(Path(python)).call(
        [meta, ref_front or b"", ref_back or b""],
        timeout_s=60.0,
        checkpoint=checkpoint,
    )
    if code != 0:
        return {}
    values = payload.get("reference_values")
    return values if isinstance(values, dict) else {}

