# OCR Extraction Module (Step 1)

Local-only OCR extraction, standards validation, and Aadhaar QR cross-field matching for Aadhaar and PAN cards. No tamper detection, SSIM, model training, or online API calls.

## Setup

Use Python 3.10–3.13 (note: `paddlepaddle` prebuilt wheels are not yet published for Python 3.14):

```bash
python3.12 -m venv .venv-ocr
source .venv-ocr/bin/activate
pip install -r ocr_module/requirements.txt
```

`pyzbar` is optional (requires native `libzbar`). When unavailable, `qr_aadhaar.py` uses OpenCV's `QRCodeDetector` automatically.

All processing runs locally with no network calls. Model auto-download for EasyOCR is disabled by default (`OCR_ALLOW_MODEL_DOWNLOAD=0`). Pre-cache PaddleOCR / EasyOCR `['en', 'hi']` models once in your environment before offline runs.

## Usage

```bash
python -m ocr_module.pipeline path/to/card.png
```

Or from Python:

```python
from ocr_module import extract

result = extract("path/to/card.png")
```

To enable testing-only QR debug printing (raw text fields and match table only; never photo or signature bytes):

```bash
DEBUG_QR=1 python -m ocr_module.pipeline path/to/aadhaar.png
```

## Web UI & API Server

Run locally (Web UI at `http://127.0.0.1:8000/`, Swagger UI at `http://127.0.0.1:8000/docs`):

```bash
.venv-ocr/bin/uvicorn ocr_module.api:app --host 127.0.0.1 --port 8000
```

Upload Aadhaar front and back (QR on back) to inspect OCR text, decoded QR text, and card-vs-QR embedded portrait photo match:

```bash
curl -X POST http://127.0.0.1:8000/api/aadhaar/verify \
  -F "front=@path/to/aadhaar_front.png" \
  -F "back=@path/to/aadhaar_back.png"
```

Endpoints:
- `GET /` — simple local upload UI (text comparison table + side-by-side photo match)
- `GET /health` — reports active OCR/QR backends
- `POST /api/aadhaar/verify` — accepts `front` (required) and `back` (optional); decodes QR from `back` first (falling back to `front`), merges front/back OCR fields, extracts embedded Secure QR portrait (JPEG2000) to compare against the card photo, and returns `{ocr, qr, validation, match, photo_match, warnings}`
- `POST /api/extract` — single Aadhaar or PAN upload (`file`)

## Face Comparison & Calibration

[face_compare.py](face_compare.py) compares the card face against the Secure QR embedded JPEG2000 portrait using InsightFace SCRFD 5-landmark alignment (`112x112` `norm_crop`), domain-matched degradation, flip-augmented L2-normalized cosine similarity, and configurable thresholds in [config.json](config.json). It outputs a similarity signal (`SAME_PERSON_LIKELY`, `DIFFERENT_PERSON_LIKELY`, `UNCERTAIN`, or `PHOTO_NOT_FOUND`), never a standalone forgery verdict.

### Model Sources (Offline at Inference Time)
- **Model B (ArcFace + SCRFD detector)**: InsightFace `buffalo_l` cached under `~/.insightface/models/buffalo_l/`. Note: official `buffalo_l` bundles `det_10g.onnx` (SCRFD-10G) and **`w600k_r50.onnx`** (ArcFace R50). If you place `glintr100.onnx` (ArcFace R100 from `antelopev2`) in that directory, `face_compare.py` automatically prefers it.
- **Model A (AdaFace IR-101)**: Download pretrained weights from [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) (`adaface_ir101_webface12m.ckpt` + official `net.py`) or HuggingFace `minchul/cvlface_adaface_ir101_webface12m`, or export to ONNX at `ocr_module/models/adaface_ir101.onnx`. When absent, `face_compare.py` sets `score_adaface: null`, adds `ADAFACE_UNAVAILABLE`, and scores with ArcFace alone.

### Calibration
Run against a folder of consented or dummy cards (subfolders with `front.*` / `back.*`, or single card images containing a Secure QR):

```bash
.venv-ocr/bin/python -m ocr_module.calibrate_faces --cards-dir path/to/sample_cards
```

Outputs `calibration_out/histograms.png`, `calibration_out/roc_curve.png`, EER, and updates `T_low`/`T_high` in [config.json](config.json) (prints a warning if fewer than 20 genuine pairs are available).

### Optional Face Restoration (OFF by default)
`restoration.enabled` in [config.json](config.json) supports local GFPGAN weights (`models/GFPGANv1.4.pth`). **Warning**: generative face restoration can hallucinate features and bias similarity scores toward matching impostors; always evaluate both with and without restoration on impostor pairs before enabling.

### Known Limits
- Default `T_low` / `T_high` in `config.json` are uncalibrated starting values until `calibrate_faces.py` is run on at least 20 genuine cards.
- Tiny/heavily compressed QR portraits may trigger `ALIGNMENT_FALLBACK` and `LOW_QR_QUALITY`, which widens the `UNCERTAIN` band.
- `DEBUG_QR=1` saves `aligned_card.png`, `degraded_card.png`, `aligned_qr.png`, and `side_by_side.png` to `./debug_out/`; off by default.

## PAN Verification (Enhanced v2 QR + OCR + Face Compare)

The PAN pipeline is isolated in dedicated `pan_*` modules (zero imports from Aadhaar modules):

- `pan_qr_decode.py` — tries plain `zxing-cpp` on the original image first, then detects QR presence in the right third (v2) / left third (v1) via `cv2.QRCodeDetector` and `WeChatQRCode`. Missing QR returns `QR_NOT_PRESENT` (legacy no-QR layout). On failure with a QR present, runs an 8s ladder across `zxing-cpp` → `pyzbar` → `WeChat` over upscale/unsharp/CLAHE/Otsu/adaptive/rotate/border variants. Never logs the raw QR payload (length only).
- `pan_qr_adapter.py` — the **only** module that invokes the pinned git submodule `third_party/OPANqr` (commit `443820f`, MIT, offline) via subprocess in a fresh temp directory with `--verify`. Maps `FName` → `parent_name`, converts `image.webp` → PNG preserving size/aspect ratio, reruns without `--verify` on `BadSignatureError`, and maps all exceptions to structured statuses. Unsigned v1 QRs currently return `QR_FORMAT_UNSUPPORTED` with warning `QR_V1_UNSIGNED` until a real v1 sample confirms key names.
- `pan_extractor.py` — OCR field extraction (`pan_number`, `name`, `parent_name`/`father_name`, `dob`/DOI), positional OCR fixes, entity-type validation, and soft 5th-character surname check (including single-letter surnames).
- `pan_qr_match.py` — exact PAN match, normalized/fuzzy (`rapidfuzz >= 90`) name & parent match, parsed-date equality, mismatch bboxes, and strict wording (`"QR authenticated"` only when `signature_verified is True`).
- `pan_photo.py` — top-left portrait crop (shared Haar detector, ignoring holograms/ghosts), ink-density signature crop (no OCR), and unchanged `face_compare.compare_faces(card_crop, qr_crop)` with `qr_photo_size` reported.
- `pan_debug.py` — removable `DEBUG_QR=1` helper (off by default; never prints raw QR strings or image bytes; artifacts under `./debug_out/` only).

```bash
# Submodule setup (pinned to 443820f)
git submodule update --init --recursive

# Run PAN tests
.venv-ocr/bin/pytest ocr_module/tests/pan -v

# Optional debug output (off by default)
DEBUG_QR=1 .venv-ocr/bin/python -m ocr_module.pipeline path/to/pan.png
```

Real-card fixtures (never committed) belong in `ocr_module/tests/pan/fixtures/private/` (`sample_v2.txt` and `expected.json`), which is gitignored.

## Run Tests

Generate synthetic dummy card images (fabricated data only) and run `pytest`:

```bash
python -m ocr_module.tests.generate_samples
pytest ocr_module/tests -v
```

## Example Output JSON (Aadhaar)

```json
{
  "doc_type": "AADHAAR",
  "fields": {
    "aadhaar_number": {
      "value": "2345 6789 0124",
      "conf": 0.97,
      "bbox": [230, 427, 476, 451],
      "reason_code": null,
      "masked": false
    },
    "name": {
      "value": "AARAV MEHTA",
      "conf": 0.97,
      "bbox": [230, 189, 405, 207],
      "reason_code": null
    },
    "dob": {
      "value": "14/05/1992",
      "conf": 0.97,
      "bbox": [230, 239, 419, 257],
      "reason_code": null
    },
    "year_of_birth": {
      "value": null,
      "conf": null,
      "bbox": null,
      "reason_code": "NOT_FOUND"
    },
    "gender": {
      "value": "MALE",
      "conf": 0.97,
      "bbox": [230, 289, 298, 307],
      "reason_code": null
    },
    "vid": {
      "value": "9123 4567 8901 2345",
      "conf": 0.97,
      "bbox": [230, 476, 453, 490],
      "reason_code": null
    },
    "address": {
      "value": null,
      "conf": null,
      "bbox": null,
      "reason_code": "NOT_FOUND"
    }
  },
  "validation": {
    "uid_format_ok": true,
    "uid_first_digit_ok": true,
    "uid_verhoeff_ok": true,
    "dob_valid": true,
    "gender_valid": true,
    "masked": false,
    "last4_ok": true
  },
  "warnings": [],
  "qr_match": {
    "qr_decoded": true,
    "qr_format": "SECURE_QR",
    "signature_verified": null,
    "reason": null,
    "fields": {
      "name": { "ocr": "AARAV MEHTA", "qr": "AARAV MEHTA", "status": "MATCH", "score": 100.0 },
      "dob": { "ocr": "14/05/1992", "qr": "14-05-1992", "status": "MATCH", "score": 100.0 },
      "gender": { "ocr": "MALE", "qr": "MALE", "status": "MATCH", "score": 100.0 },
      "last4": { "ocr": "0124", "qr": "0124", "status": "MATCH", "score": 100.0 }
    },
    "overall": "ALL_MATCH",
    "mismatched_fields": []
  }
}
```
