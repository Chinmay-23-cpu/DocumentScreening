# ForgeCatch workstation implementation and validation

The findings below cover the supplied implementation brief, the prior [PAN inspection](../INSPECTION.md) and dependency scans in this checkout. Verification used isolated databases and synthetic UI fixtures on Linux. Private images were read locally for aggregate SSIM evaluation only. The installed profiles and source dataset were preserved.

## Findings and fixes

| Finding | Change and verification | Status |
| --- | --- | --- |
| Client calculated the verdict | Python `assessment.py` returns a typed assessment with six verdicts, five check outcomes, 13 stages, coverage, evidence and next steps. The UI renders the response. | Implemented |
| Missing evidence and single-field agreement could imply success | Required gates, complete printed comparisons, explicit missing QR, signature, issuer, OCR, portrait and structure outcomes. Tests remove each required check from an otherwise conclusive result. | Verified |
| Format, similarity or related findings could imply authenticity | No external probability or additive risk points. Issuer evidence identifies its signature source without another coverage vote. Blur and wrong sides request reupload. Aadhaar OCR and QR mismatches reject the submission. Provisional findings require review. A failed supported signature indicates a discrepancy. | Verified with synthetic evidence |
| Raw extraction and diagnostic data exposed | Worker allowlist keeps presence, confidence, boxes, flags, masked suffix and comparison status. Debug UI and sensitive output removed. Errors and worker stderr suppressed. Reports omit images and free text. | Implemented and regression tested |
| Unauthenticated OCR service and uncontrolled destinations | Private pipe by default. Optional literal IPv4 loopback URL, challenge proof, bearer authentication, no redirects or proxies. Separate service returned 401 without credentials and extracted a synthetic PAN with credentials. | Verified locally |
| File count, content and duplicate handling | Both applications bound bodies before parsing and check decoded PNG or JPEG, extension when supplied, shape and EXIF orientation. One PAN or two distinct Aadhaar sides. 10 MiB per image, 20 MP, 40 to 8192 pixels per edge, ratio up to 5 to 1. | Verified |
| Large or slow jobs, temporary files, cancellation | Three concurrent multipart admissions, two application processing slots, one HTTP OCR slot, 30-second body deadline and 120-second OCR child deadline. Private temp directory, pipe input, process group cleanup and transactional cancellation. Linux also bounds CPU and address space. | Partial. HTTP workers can finish after cancellation. Windows resource behavior untested. Abrupt machine failure can leave temporary files. |
| Browser and session security | Local host and origin checks, no-store, MIME, framing, referrer and device permissions headers. Eight failed attempts per minute per client. Random tokens, stored hashes, eight-hour expiry, logout revocation, HttpOnly and strict SameSite. Secure flag on HTTPS or by configuration. | Implemented and tested locally |
| Shared identity and case access | Named reviewers own cases through the opening audit entry. Admin access spans owners. Cross-account reads and submissions denied. Only the submitting account retrieves layers or cancels. | Verified |
| Sensitive data persistence | Encrypted snapshots, minimal plaintext indexes, private POSIX permissions and automatic retention. Browser object URLs revoked on changes. One-time derived layers in a four-job cache, expiring after five minutes. No originals restored from other sources. | Verified on Linux. Filesystem access remains privileged. Free text requires reviewer care. |
| Workspace regressions | Login and guest components, animations, specimens and preference mechanisms retained. New upload controls, local previews, drop, replace and remove. Separate synthetic entry point and restored linked cases, findings and corrections. | Chrome desktop and mobile viewports verified. Dynamic evidence text and parts of review remain English. |
| No actual uploaded card viewer | Three.js textures from the uploaded sides, neutral PAN back, thin rounded geometry, lighting, drag, keyboard, touch, zoom, pause, reset, flip, fullscreen, reduced motion, resource disposal and static preview. | WebGL and static fallback tested in Chrome. Physical touch devices and fullscreen across platforms unverified. |
| Processing invisible or simulated | Authenticated event stream, polling fallback and reload recovery. Stages reflect backend work and measured outcomes. Fast steps may finish between events. The order of execution follows dependencies such as OCR before text-based classification. | Chrome exercised active processing, cancellation, forced polling and reload |
| Evidence disconnected from image | Select an applicable stage or check to show its layer or region. Original, aligned, grayscale, denoised, edges, masked reference, SSIM map, heatmap, binary, contours, boxes and comparison appear as available. Original-space differences use the inverse geometric transform. | Synthetic map and layer tests passed. Some captures have no usable registration. |
| Aadhaar sides and field reliability | Independent side OCR, classification, sharpness and alignment. Shared fields and back QR evidence checked for consistency. Mask-aware checksum, DOB precision, gender and field evidence retained. A generated two-sided sample passed both classifications, standards and printed comparison with real OCR. | Verified on synthetic samples. Side identification remains heuristic. |
| Aadhaar mismatches previously led only to review | The live comparison shows printed and decoded values, source side, OCR confidence, date precision and field outcomes. Any comparable mismatch rejects the submission, flags the case and blocks administrator clearance. A linked matching rescan can resolve the block. Personal values stay out of history, progress events and reports. | Tested with synthetic data |
| Aadhaar issuer verification | Secure QR decoding and unsigned XML are distinguished. No trusted UIDAI signature implementation or live lookup is configured. Matching content alone cannot clear the document. | Signature verification unavailable |
| PAN OCR, holder rules and media | PAN structure, entity, name and date rules, optional parent, QR comparison, photo and ink location feed evidence. A signature region has no handwriting-authentication claim. | Synthetic PAN exercised locally. Real-world accuracy and some business layouts remain unverified. |
| PAN QR verification and legacy layouts | Pinned OPANqr kept at 443820f59e1f4d6a83ed757c7059b81d767f3da5. Synthetic v2 signed, modified and invalid inputs tested. Unsupported v1, missing codes, partial results and library failures stay explicit. | Partial. Private v2 smoke fixtures absent. No PAN check-letter or live tax registry verification. |
| Portrait comparison confused with layout or identity | Local portrait measurement is separate from structural SSIM. Missing models and portraits abstain. Uncalibrated face comparisons require manual review. | SCRFD and ArcFace available. AdaFace weights absent. No validated operational face thresholds. |
| Hardcoded SSIM or portrait fallback | Reused profile index, algorithm versions, digest verification, masks, alignment, regional measures and median. No arbitrary threshold or face substitution. | Runtime parity verified below. Automatic decisions disabled. |
| External result lost on reload or failed retry | Versioned encrypted evidence, job history, previous attempts retained, operator-attributed events and retry links. Reupload required after originals are gone. Service restart marks interrupted jobs failed. | Verified by backend and browser tests |
| Lost updates and duplicate processing | UUID replay protection, single running job per case and conditional transactional revisions. Stale changes return conflict. | Verified |
| Review queue and authority gaps | Search, pagination, history, pending and flagged cases. Notes and decisions recorded by version. Failed-only clearance blocked. Admin overrides require reasons. | Verified with isolated accounts |
| Schema compatibility | Additive v3 session and job migration. A test upgraded a v2 fixture twice and checked the original owner, revision and decrypted snapshot. | Verified on a fixture. The operational database was not used for tests. |
| No version-specific external report | Print layout includes masked reference, actor, date, evidence, measurements, verdict, decisions and audit. Browser print offers PDF. Tested redaction, historical revisions and A4 PDF generation. | Verified |
| Stale builds, credentials on startup and inconsistent environments | Linux and Windows scripts use separate application and OCR environments, detect source changes and list readiness. Credentials are available only through an explicit management command. | Linux launcher verified. Windows launch and clean installation untested. |
| Sensitive fixtures and artifacts in project | Private datasets, calibration outputs, local state, credentials, model files, browser outputs and private QR fixtures excluded from Git. Vite denies private paths. | Ignore and tracked file checks passed |
| Stale synthetic browser selectors | Tests now enter the separate demo, follow the case link and intercept paginated requests. Existing behavioral assertions retained. | Chrome regression suite passed |

## Calibration results

Recomputed into separate ignored directories with `.venv/bin/python -m scripts.calibrate_ssim --output .local/check-ssim --reports .local/check-ssim-reports`. The runtime parity check read the installed `.local/ssim` index and compared each genuine capture's median with its offline score. No thresholds were activated.

| Generic profile | Eligible genuine / altered images | AUC | Largest absolute runtime difference |
| --- | ---: | ---: | ---: |
| PAN bilingual QR | 5 / 10 | 0.5800 | 1.55 × 10⁻¹⁵ |
| Aadhaar Kannada and English front | 4 / 60 | 0.6771 | 1.12 × 10⁻¹⁴ |
| Aadhaar Kannada and English back | 4 / 38 | 0.6908 | 1.61 × 10⁻¹⁴ |

All 13 genuine runtime comparisons were experimental and uncertain. The inventory found 13 decoded duplicates and quarantined 16 identity conflicts. The three paired profiles had zero eligible genuine comparisons, so paired AUC is unavailable. All six configurations have disabled, null decision thresholds. Only common printed headers are compared in generic mode. The raw diagnostic includes a neutral canvas. The decision statistic is the median masked SSIM. The displayed profile is nearest that median. Otsu segmentation localizes differences only. Additional layouts and independent genuine recaptures need separate validation.

## Verification record

| Check | Observed result |
| --- | --- |
| Application Python 3.14 suite | 78 passed, including SSIM |
| SSIM tests alone | 14 passed |
| OCR Python 3.12 suite | 93 passed, one skipped for absent private PAN v2 fixtures |
| TypeScript and production bundle | Passed. Vite reported a main chunk over 500 kB |
| Complete Playwright suite | 16 passed in installed Google Chrome with isolated test data |
| Demo outcome script | Completed including linked cases and simulated offline records |
| Linux launcher | Isolated data directory, health and readiness passed, mode 0600 database and key, no password output |
| Dependency resolution | uv checked 56 main and 122 OCR packages with no conflicts |

Python reported non-failing dependency deprecation warnings. The results do not measure accuracy on a representative field population.

## Dependency findings

`npm audit` returned zero vulnerabilities. The final `pip-audit` run reported one Pillow advisory in the main environment. The OCR run listed the same Pillow advisory and one ecdsa advisory twice. The PyPI scanner skipped the separate CPU builds of torch 2.16.0+cpu and torchvision 0.29.2+cpu. They remain outside the audit result.

| Finding | Action | Remaining exposure |
| --- | --- | --- |
| Vite critical advisory group | Updated lock and manifest to 7.3.8, constrained dev server access | No npm findings |
| Main cryptography and pip | Updated to 51.0.1 and 26.3.1 | No corresponding findings |
| Pillow | Both environments use 13.0.0. No newer release resolved from the configured index. | [CVE-2026-137940](https://osv.dev/vulnerability/DEBIAN-CVE-2026-137940) remains. External admission excludes TIFF. Application code does not use ImageMath division or modulo. |
| python-multipart | 0.0.34 with bounded pre-parser admission | No corresponding findings |
| ONNX | Updated OCR to 1.24.0, retained compatible ONNX Runtime | No corresponding findings |
| ecdsa | Kept 0.19.2 for OPANqr public signature verification only | [PYSEC-2026-1325](https://osv.dev/vulnerability/PYSEC-2026-1325) has no listed fixed release. The advisory excludes verification. |
| pytest | Updated OCR to 9.2.0 | No corresponding findings |
| OCR web stack and transitive packages | FastAPI 0.165.0, Starlette 1.10.0, certifi 2026.11.20, httpcore2 and httpx2 2.18.1, idna 3.22, requests 2.34.2, setuptools 84.2.1 and urllib3 2.8.1 | No corresponding findings |
| OCR dependency conflicts | Removed unused pyaadhaar from the working OCR environment. Kept PaddleOCR and PaddlePaddle 3.2.0, EasyOCR 1.7.2, NumPy 1.26.4 and OpenCV 4.10.0.84. | Recheck on each new platform |

## Working tree inventory

Paths are relative to the repository. This list includes the preceding calibration work present in the shared checkout, including the SSIM modules, tests, CLI, calibration guide, dependencies and layer changes. The workstation reuses those sources and extends preprocessing with coordinate transforms. Generated private assets are excluded.

### New files

- `browser-tests/external.spec.ts`
- `docs/SSIM_CALIBRATION.md`
- `docs/WORKSTATION_AUDIT.md`
- `ocr_module/evidence.py`
- `requirements-ssim.txt`
- `screening/assessment.py`
- `screening/jobs.py`
- `screening/layout_views.py`
- `screening/readiness.py`
- `screening/report.py`
- `screening/ssim_analysis.py`
- `screening/ssim_calibration.py`
- `screening/ssim_preprocessing.py`
- `screening/ssim_reports.py`
- `screening/ssim_statistics.py`
- `screening/transport.py`
- `scripts/calibrate_ssim.py`
- `tests/test_external.py`
- `tests/test_ssim.py`
- `ui/AadhaarComparison.tsx`
- `ui/CardViewer.tsx`
- `ui/Demo.tsx`
- `ui/inspection.css`

### Modified files

- `.env.example`
- `.gitignore`
- `README.md`
- `browser-tests/preferences.spec.ts`
- `browser-tests/reviewer.spec.ts`
- `ocr_module/README.md`
- `ocr_module/api.py`
- `ocr_module/bridge.py`
- `ocr_module/face_compare.py`
- `ocr_module/ocr_engine.py`
- `ocr_module/pan_debug.py`
- `ocr_module/pan_qr_adapter.py`
- `ocr_module/pipeline.py`
- `ocr_module/qr_aadhaar.py`
- `ocr_module/requirements.txt`
- `ocr_module/schemas.py`
- `ocr_module/tests/pan/test_pan_pipeline.py`
- `ocr_module/tests/test_api.py`
- `ocr_module/tests/test_face_compare.py`
- `ocr_module/tests/test_qr_aadhaar.py`
- `package-lock.json`
- `package.json`
- `playwright.config.mjs`
- `requirements.lock`
- `screening/api.py`
- `screening/contracts.py`
- `screening/layers.py`
- `screening/manage.py`
- `screening/pipeline_bridge.py`
- `screening/storage.py`
- `scripts/setup.ps1`
- `scripts/setup.sh`
- `start.bat`
- `start.sh`
- `tests/test_pipeline_bridge.py`
- `ui/Intake.tsx`
- `ui/PipelineView.tsx`
- `ui/api.ts`
- `ui/main.tsx`
- `ui/messages.json`
- `vite.config.js`
