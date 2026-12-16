"""Memory-only transport for the official Tesseract engine compiled to WASM."""
import atexit
import base64
import json
import queue
import subprocess
import threading
from pathlib import Path

import cv2

_lock = threading.Lock()
_process = None
_results = None


def _close():
    global _process
    if _process:
        _process.kill()
        _process.wait()
        _process = None


def _reader(pipe, results):
    with pipe:
        for line in pipe:
            results.put(line)
    results.put(None)


atexit.register(_close)


def read_tsv(pixels, psm, alphabet):
    global _process, _results
    ok, image = cv2.imencode(".png", pixels)
    if not ok:
        raise RuntimeError("OCR image encoding failed.")
    with _lock:
        try:
            if _process is None or _process.poll() is not None:
                script = Path(__file__).resolve().parents[1] / "scripts/tesseract-worker.cjs"
                _process = subprocess.Popen(["node", str(script)], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                _results = queue.Queue()
                threading.Thread(target=_reader, args=(_process.stdout, _results), daemon=True).start()
            request = dict(image=base64.b64encode(image).decode(), psm=psm, alphabet=alphabet)
            _process.stdin.write(json.dumps(request).encode() + b"\n")
            _process.stdin.flush()
            line = _results.get(timeout=25)
            if not line:
                raise RuntimeError("Local English OCR assets unavailable.")
            return json.loads(line)
        except (OSError, ValueError, queue.Empty) as exc:
            _close()
            raise RuntimeError("Local English OCR unavailable or timed out.") from exc
