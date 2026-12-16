# Local build status • 3 December 2026

The native Windows workstation passed the reviewer workflow from uploaded pixels through OCR, encrypted evidence, saved disposition and printable report. The UI and API share a loopback origin. The original build prompt is preserved.

| Milestone | Delivered and checked |
|---|---|
| Passport workflow | Real English OCR, bounded synthetic uploads, capture assessment, geometry mapping, TD3 checks, printed-zone comparisons, uncertainty and stored reviews. |
| Other profiles and comparisons | MRV-A/B, visual-only visa, optional Aadhaar supporting evidence, demo QR, simulated lookups, linked discrepancies and coverage. |
| Visual signals | Aligned portrait edge measurement, text-row appearance and position, and duplicate stamp matching. Pixel-derived overlays and heatmaps. |
| Reviewer workstation | Case queue and history, zoom, field corrections, reviewer and admin roles, failed attempts and retries, revision checks, encrypted snapshots, audit events, retention and export. |
| Evaluation and handoff | 26 registered samples, 22 held-out images, labelled localization regions, measured CPU benchmark and four walkthrough screenshots. |

## Final verification commands

Run from the project root in PowerShell. Browser and API integration tests require local loopback access.

| Command | Observed result |
|---|---|
| `.\.venv\Scripts\python.exe -m screening.manage migrate` | Current SQLite schema initialized. |
| `.\.venv\Scripts\python.exe -m screening.manage seed` | All 26 registered samples passed the pixel-integrity check. |
| `npm.cmd run build` | TypeScript and Vite production build passed. |
| `.\.venv\Scripts\python.exe -m pytest -q` | 25 passed. Starlette emitted one test-client deprecation warning for the pinned httpx integration. |
| `npm.cmd run test:e2e` | 2 passed in installed Chrome. The tests exercised real multipart upload, OCR, matching documents, pixel-positioned overlay, heatmap, correction, report, saved review and reload. |
| `.\.venv\Scripts\python.exe scripts/check_demo_outcomes.py` | Catalogue, clean and contradictory linked cases, overrides and unavailable sources checked. |
| `.\.venv\Scripts\python.exe scripts/benchmark.py` | Completed held-out evaluation and 15 authenticated upload timings. Warm p95 586.3 ms. |
| `.\.venv\Scripts\python.exe -m uvicorn screening.api:app --host 127.0.0.1 --port 8000 --no-access-log` | Started the local workstation. |
| `Invoke-RestMethod http://127.0.0.1:8000/ready` | SQLite and live English OCR both returned true. The UI returned HTTP 200 and the OpenAPI schema loaded. |

## Decisions and remaining verification limits

- Windows Application Control blocked native Rollup and the tesserocr wheel. The production build uses official WASM Rollup; the tested Windows OCR runtime uses Tesseract WASM and the pinned English asset. Cryptography 46.0.5 provided working local encryption and signature verification. Test-fixture OCR is isolated to a single Python test.
- Only pixel-registered project-owned images enter the workstation. This enforces synthetic-only upload admission even when file names and metadata change. The evaluation directory and labels are excluded from the Docker build context.
- Docker Engine, Compose and WSL were unavailable on this host. The multi-stage Dockerfile, local port mapping, native OCR package and offline startup instructions are supplied. A container startup and comparison of native Linux Tesseract outputs remain unverified.
- Optional learned tamper models were deferred because the evaluation has only one labelled edit per signal family. The recorded metrics cover a narrow fictional layout family. The screening score and human dispositions are for the synthetic demo only.

See the [startup and cleanup instructions](README.md), [measured benchmark](docs/BENCHMARK.md), [policy](docs/RULE_POLICY.md) and [captured walkthrough](docs/walkthrough/02-visual-evidence.png).
