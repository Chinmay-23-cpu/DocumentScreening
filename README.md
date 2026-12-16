# ForgeCatch — local synthetic document screening

ForgeCatch is a BIET CSE academic prototype for ML-assisted OCR and explainable screening. A reviewer opens a case, loads fictional documents, inspects printed fields and supporting evidence, and records a disposition. The app operates on a single local origin. The triage score cannot establish authenticity, identity, citizenship, domicile or admissibility.

## Start with Docker

With Docker Engine and Compose v2 running, open a terminal in the project folder and run:

```powershell
docker compose up --build -d
```

Open [the local workstation](http://127.0.0.1:8000). To display the generated local login credentials, run:

```powershell
docker compose exec workstation python -m screening.manage credentials
```

Sign in as **reviewer** for case work or **admin** for retention administration. The first build needs internet access for dependencies. The image serves the built UI, includes native Tesseract and English language data, and uses a named volume for cases and keys. After provisioning, `docker compose up --no-build -d` works with the cached image. The port mapping binds to loopback.

## Start on this Windows workstation

The existing checkout has a provisioned Python environment, English OCR data and a built UI. Run these commands from the project folder:

```powershell
.\.venv\Scripts\python.exe -m screening.manage credentials
.\.venv\Scripts\python.exe -m uvicorn screening.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

On a **fresh** Windows checkout, install 64-bit Python 3.14 and Node.js 22.12+ first, then run `.\scripts\setup.ps1`. Setup installs the locked Python and npm dependencies, verifies the English data checksum, builds the UI, initializes SQLite and checks the bundled samples. The native path uses Tesseract on PATH or `TESSERACT_CMD`, with a local Tesseract WebAssembly worker as the fallback. The verified Windows run used the WASM engine. Set `TESSDATA_PREFIX` to a local language directory if using a custom installation.

Open [readiness](http://127.0.0.1:8000/ready) to check both SQLite and a live English OCR reading. [Health](http://127.0.0.1:8000/health) checks the service. [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) describes the API. To develop the UI, run the API and `npm.cmd run dev` in separate terminals. Rebuild with `npm.cmd run build` and restart the API to serve the packaged UI.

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
- A copied `.env.example` can configure Compose. For native startup set the corresponding PowerShell environment variables before launching. Set `SCREENING_RECORDS=off` to exercise unavailable lookups. `VISA_CHRONOLOGY_CUE=1` enables the optional chronology cue. `SCREENING_DATA` changes the native storage directory, which defaults to `.local`. Keep keys, passwords and the database under the workstation user's filesystem permissions.
- The default retention period is 30 days from case creation. Expiration runs on startup and via `python -m screening.manage expire` or the admin-only API. There is no telemetry or external verification service. Disconnect the network after provisioning to run the demo offline. A real-data workflow would require separate authority and privacy, safety and operational assessment.

## Reproduce and verify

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

The sample PNG/JPEG pack is already built. To regenerate the pack and evaluation masks on a development machine, run `.\.venv\Scripts\python.exe scripts/generate_samples.py`. Output is deterministic with the same font files and package versions. Keep the supplied images for reproduction of the recorded run. Runtime packaging excludes the evaluation directory, generator and test signer.

See the [rules and scoring policy](docs/RULE_POLICY.md), [benchmark](docs/BENCHMARK.md), [raw measurements](evaluation/results.json) and [build status](BUILD_STATUS.md).

## Shutdown and cleanup

Press Ctrl+C in the native server terminal. For Compose, `docker compose down` stops the service and preserves cases. To intentionally erase the Compose case store and its keys, run `docker compose down -v`. For native reset, stop the server and use File Explorer to remove the intended case database and credentials under `.local`. Preserve `.local/tessdata` for offline OCR. Removing the storage key permanently loses access to its encrypted cases. Build products, test databases and credentials are excluded from version control.
