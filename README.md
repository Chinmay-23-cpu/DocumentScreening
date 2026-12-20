# ForgeCatch — local synthetic document screening

ForgeCatch is a BIET CSE academic prototype for ML-assisted OCR and explainable screening. A reviewer opens a case, loads fictional documents, inspects printed fields and supporting evidence, and records a disposition. The app operates on a single local origin. The triage score cannot establish authenticity, identity, citizenship, domicile or admissibility.

## Setup and start locally

Prerequisites: 64-bit **Python 3.14** and **Node.js 22.12+**.

### Quick start

Run the launcher script from the project folder. On the first run, it provisions `.venv`, installs locked Python (`requirements.lock`) and npm (`package-lock.json`) dependencies, downloads and verifies `.local/tessdata/eng.traineddata`, and builds the UI (`dist/`). On every run, it loads `.env` if present, runs database migrations, checks the bundled samples, prints local credentials, and starts the server (`--build` forces a UI rebuild; `HOST` and `PORT` override `127.0.0.1:8000`).

Linux / macOS:

```bash
./start.sh
```

On Linux desktops, double-clicking `start.sh` (choose **Execute** if prompted; in KDE Dolphin, configure executable scripts under **Settings -> Configure Dolphin -> Confirmations / General** if it opens in a text editor instead) opens a terminal window with credentials and launches `http://127.0.0.1:8000` in your browser.

Windows (Command Prompt / PowerShell):

```bat
start.bat
```

### Provision only or run manually

To provision the environment without starting the server, run `./scripts/setup.sh` (Linux / macOS) or `.\scripts\setup.ps1` (Windows PowerShell). To start the server manually once provisioned:

Linux / macOS:

```bash
.venv/bin/python -m screening.manage credentials
.venv/bin/python -m uvicorn screening.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m screening.manage credentials
.\.venv\Scripts\python.exe -m uvicorn screening.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [the local workstation](http://127.0.0.1:8000) and sign in as **reviewer** for case work or **admin** for retention administration. The first setup needs internet access for dependencies and English OCR assets; after provisioning, the workstation runs locally offline on loopback (`127.0.0.1:8000`).

The OCR layer uses native `tesseract` on `PATH` or `TESSERACT_CMD` when installed, and falls back to the local Tesseract WebAssembly worker (`scripts/tesseract-worker.cjs`) using `.local/tessdata/eng.traineddata`. Set `TESSDATA_PREFIX` to a local language directory if using a custom installation.

Open [readiness](http://127.0.0.1:8000/ready) to check both SQLite and a live English OCR reading. [Health](http://127.0.0.1:8000/health) checks the service. [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) describes the API. To develop the UI, run the API and `npm run dev` (`npm.cmd run dev` on Windows) in separate terminals. Rebuild with `npm run build` (`npm.cmd run build` on Windows) and restart the API to serve the packaged UI.

## Reviewer walkthrough

1. From **Upload**, browse for or drop `samples/passport-clean.png`. Screening starts on the same page and creates a case. **Cancel Verification** returns to the upload card. The result screen maps the redacted preview onto a rotatable document sheet. Drag to rotate, scroll or pinch to zoom, and use Reset view to restore its initial position. Use **Add document to case** and **load a sample** to add **Visa · Clean** and **Aadhaar · Clean**, then select the case in **History**. Its evidence opens in a new tab. Select **Comparison** there. The three documents share compatible printed evidence. Aadhaar is optional supporting evidence.
2. In a new case, load **Passport · Portrait**. Expand the failed visual finding, select **Highlight region**, then **Heatmap**. The outline locates the observation and the cells show local edge density. The text and stamp samples use local background difference and matched stamp ink respectively. Zoom and scroll to inspect the image.
3. Load **Passport · Blur**. Check the capture explanation, coverage and **Needs review** status. **Change type** and **Retry analysis** create new evidence revisions. Under **Extracted fields**, correct a supported field to see the OCR value and reviewed value together.
4. Load **Passport · Hit**. Read the **Simulated** watchlist finding and its explicit High override. Use **Record review** to select a disposition and enter a reason. Reopen the case in **History** and select **Report** to print or save a redacted report.

The [captured walkthrough](docs/walkthrough/01-linked-case.png) continues through [visual evidence](docs/walkthrough/02-visual-evidence.png), [low-confidence capture](docs/walkthrough/03-inconclusive.png) and [saved human review](docs/walkthrough/04-recorded-disposition.png). The [sample outcome table](docs/DEMO_OUTCOMES.md) lists the complete catalogue, both linked cases and the unavailable-records scenario.

## Data and controls

- Uploads accept single JPEG/PNG images up to 900 KiB, four million decoded pixels and 3,200 pixels on the longest side. A decoded pixel fingerprint must match the shipped synthetic library. Renaming an image or changing lossless metadata preserves eligibility. New graphics and recompressed images need registration as synthetic samples. The analysis uses the pixels. File names, catalogue labels and evaluation labels never enter detector decisions.
- The supported layouts have English/Latin printed labels and fictional alignment marks. The processing path aligns and deskews the image, estimates blur, glare, resolution and crop, reads fields using Tesseract and checks supported MRZ layouts. The original pixel frame anchors overlays. Preview masking covers travel-document identifiers and the MRZ. Aadhaar and ambiguously aligned images have suppressed previews.
- SQLite stores Fernet-authenticated encrypted analysis snapshots and redacted previews. The case index and minimized audit metadata are readable on disk. Review notes should describe synthetic evidence only. Full Aadhaar numbers are transient, raw QR strings stay in the decoder, and original uploads are discarded. The shipped QR signer is intentionally public test material. UIDAI Secure QR verification is unavailable. Both record sources are local and **Simulated**.
- Each mutation checks the expected case version. Uploads, retries, corrections, human decisions and reports leave audit entries. Evidence revisions commit transactionally. The audit is append-only through the application. An operator with filesystem access can alter the database, replace the keys or recover encrypted records. This is a single-workstation prototype with a shared queue and an eight-hour local browser session.
- `.env.example` lists the optional environment variables (`SCREENING_REVIEWER_PASSWORD`, `SCREENING_ADMIN_PASSWORD`, `SCREENING_RETENTION_DAYS`, `SCREENING_RECORDS`, `VISA_CHRONOLOGY_CUE`). `start.sh` and `start.bat` automatically load `.env` if present; when starting `uvicorn` manually, set them in your shell before launching (for example `set -a; source .env; set +a` in bash/zsh, or `$env:VAR = "value"` in PowerShell). Set `SCREENING_RECORDS=off` to exercise unavailable lookups. `VISA_CHRONOLOGY_CUE=1` enables the optional chronology cue. `SCREENING_DATA` changes the local storage directory, which defaults to `.local`. Keep keys, passwords and the database under the workstation user's filesystem permissions.
- The default retention period is 30 days from case creation. Expiration runs on startup and via `.venv/bin/python -m screening.manage expire` (`.\.venv\Scripts\python.exe -m screening.manage expire` on Windows) or the admin-only API. There is no telemetry or external verification service. Disconnect the network after provisioning to run the demo offline. A real-data workflow would require separate authority and privacy, safety and operational assessment.

## Reproduce and verify

Linux / macOS:

```bash
.venv/bin/python -m screening.manage migrate
.venv/bin/python -m screening.manage seed
npm run build
.venv/bin/python -m pytest -q
npm run test:e2e
.venv/bin/python scripts/check_demo_outcomes.py
.venv/bin/python scripts/benchmark.py
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m screening.manage migrate
.\.venv\Scripts\python.exe -m screening.manage seed
npm.cmd run build
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd run test:e2e
.\.venv\Scripts\python.exe scripts/check_demo_outcomes.py
.\.venv\Scripts\python.exe scripts/benchmark.py
```

Playwright starts an isolated local service on port 8031. It uses installed Chrome on Windows or a provisioned Playwright Chromium. Set `PLAYWRIGHT_EXECUTABLE` for another local Chrome path, or run `npx playwright install chromium` during provisioning. Browser tests drive the real OCR pipeline and capture screenshots. The Python suite uses a test-only empty reader for one abstention check.

The sample PNG/JPEG pack is already built. To regenerate the pack and evaluation masks on a development machine, run `.venv/bin/python scripts/generate_samples.py` (`.\.venv\Scripts\python.exe scripts/generate_samples.py` on Windows). Output is deterministic with the same font files and package versions. Keep the supplied images for reproduction of the recorded run. The `evaluation/` directory, `scripts/generate_samples.py`, and test signer are development-only and not used by the runtime server.

See the [rules and scoring policy](docs/RULE_POLICY.md), [benchmark](docs/BENCHMARK.md), [raw measurements](evaluation/results.json) and [build status](BUILD_STATUS.md).

## Shutdown and cleanup

Press Ctrl+C in the server terminal to stop the workstation. To reset local cases and credentials, stop the server and remove `cases.sqlite`, `storage.key`, `reviewer.password`, and `admin.password` under `.local` (or your `SCREENING_DATA` directory), while preserving `.local/tessdata` for offline OCR. Removing the storage key permanently loses access to its encrypted cases. Build products, test databases and credentials are excluded from version control.
