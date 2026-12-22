# Local OCR worker

Install using the [project setup scripts](../README.md). The application launches one Python 3.12 process from `.venv-ocr` for each external screening. It supplies bytes over a private pipe. No second web UI or server is required. The application and worker must run from the repository root.

## Offline assets

Provide complete, trusted local model directories under the account that runs ForgeCatch. Runtime downloads are disabled in the managed worker.

| Component | Default location or requirement |
| --- | --- |
| PaddleOCR | `~/.paddlex/official_models/PP-OCRv3_mobile_det` and `~/.paddlex/official_models/en_PP-OCRv5_mobile_rec` with inference files and configuration |
| EasyOCR fallback | `~/.EasyOCR/model/craft_mlt_25k.pth` and `devanagari.pth` |
| PAN QR | Pinned `third_party/OPANqr` at `443820f59e1f4d6a83ed757c7059b81d767f3da5`, ZXing and OpenCV. Optional pyzbar requires native ZBar |
| SCRFD and ArcFace | `~/.insightface/models/buffalo_l/` with detector and recognition weights |
| Optional AdaFace | Disabled by default in [config.json](config.json) (`enabled: false`). Only enable after provisioning trusted licensed weights |
| Document SSIM | The main environment evaluates the [local calibration](../docs/SSIM_CALIBRATION.md) separately and passes aligned references over `--with-refs` when matched |

A missing detector, unreadable portrait, unsupported QR, unsigned XML or missing issuer key can leave a check unavailable (`abstention_reason` is reported). Face calibration is disabled. Legacy `photo_match.py`, `pan_debug.py`, and `static/index.html` were removed; OpenCV portrait detection helpers live in `portrait_detect.py`. Finding a PAN signature area identifies a region only. OPANqr v1 and some non-individual PAN layouts have incomplete support.

## Optional authenticated HTTP transport

Keep `OCR_MODULE_URL` empty for the default pipe. For a separate worker set `FORGECATCH_OCR_TOKEN` to the same private high-entropy random value of at least 32 ASCII characters in both process environments. Set `OCR_MODULE_URL=http://127.0.0.1:8001` on the main process. Never put credentials in URLs or command arguments.

```sh
.venv-ocr/bin/python -m uvicorn ocr_module.api:app --host 127.0.0.1 --port 8001 --no-access-log
```

The main application verifies the worker's challenge response before posting a document. It disables proxies and redirects. The worker requires bearer authentication. Only the PAN `file` part at `/api/extract` or Aadhaar `front` and `back` parts at `/api/aadhaar/verify` are accepted. Debug switches are rejected. Default responses contain minimized evidence. For the live Aadhaar preview, the managed worker sends an allowlisted set of OCR and QR field pairs through the private pipe or authenticated review response. Only the last four Aadhaar digits can leave the worker. The main process separates these values from case snapshots, progress events, logs and reports. Do not expose this service on a public interface.

The pipe supports process cancellation and additional progress updates. HTTP cancellation discards the result, but the worker may finish the outstanding request before its timeout. Run `.venv-ocr/bin/python -m pytest -q -rs ocr_module/tests` to exercise the synthetic suite. The optional real PAN signature test requires private fixtures. Never add those fixtures to source control.
