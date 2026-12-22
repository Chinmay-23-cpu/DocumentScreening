# ForgeCatch

ForgeCatch is a single-workstation application for local document screening and human review. The authenticated workspace accepts Aadhaar and PAN images. A separate synthetic demo uses the bundled passport, visa and Aadhaar examples. A screening result cannot establish identity, issuer approval or forgery.

## Start an existing installation

From the project directory, run `./start.sh` on Linux or `.\start.bat` on Windows. Open [ForgeCatch](http://127.0.0.1:8000). Stop with Ctrl+C. The launchers use loopback, check the English OCR asset, migrate the case database, verify the sample catalogue, print a component inventory and rebuild stale UI assets. Use `--build` to force a rebuild. Set `PORT` to change the port. Run only one application process per data directory.

To display the default local account credentials **privately**, run the following command in a trusted terminal. The launchers never print passwords.

```sh
.venv/bin/python -m screening.manage credentials
```

On Windows use `.\.venv\Scripts\python.exe -m screening.manage credentials`. The command generates missing random credentials and displays all configured accounts. If a password is supplied by environment variable, use that password. Only the launchers load a trusted project `.env` automatically. Export the same variables, including any custom data directory, before running management commands.

**Before upgrading an existing workstation**, stop the server and back up the private database and its matching storage key together to protected storage. Check retention before starting. Expiration runs at startup and every 30 seconds. The default is 30 days from case creation including older cases. Set `SCREENING_RETENTION_DAYS` to the intended positive number of days. Deleting the key loses access to encrypted cases.

## Provision or update dependencies

Use 64-bit Python 3.14 for the application, Python 3.12 for OCR, Node.js 22.12+ with npm and Git. Provisioning requires network access or pre-staged packages, the pinned submodule and the checked English Tesseract data. Some platforms also need a native compiler for InsightFace and shared libraries for OpenCV. No document is required during setup. Use a trusted source for model weights.

Linux

```sh
git submodule update --init third_party/OPANqr
PYTHON_BIN=python3.14 OCR_PYTHON=python3.12 ./scripts/setup.sh
./start.sh
```

Windows PowerShell with Python 3.14 as `python` and Python 3.12 available through `py -3.12`

```powershell
git submodule update --init third_party/OPANqr
.\scripts\setup.ps1
.\start.bat
```

Alternatively set `OCR_PYTHON` to the Python 3.12 executable. The setup scripts install the application, calibration tools, frontend and, when Python 3.12 is available, the separate OCR dependencies. The launchers alone can bootstrap the main application. Run setup when lock files change. The setup scripts do not install private SSIM profiles or OCR and biometric weights. See [worker provisioning](ocr_module/README.md) and [calibration](docs/SSIM_CALIBRATION.md).

[Health](http://127.0.0.1:8000/health) checks the service. [Readiness](http://127.0.0.1:8000/ready) checks SQLite and English OCR and lists locally detected components. An inventory entry indicates packages and assets were detected. Run a synthetic screening to exercise inference. Missing components can leave individual checks unavailable even when the web app is ready.

## Screen and review

1. Sign in as a reviewer. Select **Aadhaar Card** for two different images in front and back order, or **PAN Card** for one image. Select or drop PNG, JPG, JPEG, WEBP, BMP, GIF, AVIF, JP2, PPM, QOI, TGA, or ICO files. Each must be at most 10 MiB, 20 million pixels, 8,192 pixels per edge, at least 40 pixels per edge and at most 5 to 1 in aspect ratio.
2. The upload appears on the 3D card as soon as you choose a file. Select **Start Verification**. The result opens with two portrait panels and a side-by-side **Printed text (OCR) / Decoded QR** field table. A printed crop or a QR portrait can still be shown when there is no usable face score. Legacy XML QR contains text only. Click an OCR or QR value to locate it on the card. **Judge SSIM** opens a separate visual comparison against the dataset.
3. **Cancel Verification** stops the job from committing a reading. A refresh reconnects to an active job or loads the saved result. The submitting account can reopen the transient preview after refresh while it remains in the five-minute cache. **Retry with reupload** links another reading to the previous attempt. **Add document to case** appends another document.
4. Open **Review case** to inspect versions, add a note or **Record review**. Keep personal information out of all free text. **Needs review** stays in Review pending. **Escalate** places the case in Flagged. An administrator must supply a reason to clear eligible external evidence with outstanding findings. An unresolved Aadhaar OCR and QR mismatch blocks clearance for every role. Cases containing only failed or unavailable results cannot be cleared.
5. Use **History** to search by case ID or status. The case link opens the evidence view. **Report** opens the current revision. Each external reading also links to its saved version. Choose **Print / Save PDF** and select the browser's PDF destination. External reports omit images, OCR values, QR contents and free-text notes or reasons. Protect exported copies separately.

### Local reference enrollment

To enroll original PAN or Aadhaar reference images into `.local/references/` (decoupled from `ssim_dataset/manifest.csv`, which remains a compatibility fallback):

```sh
.venv/bin/python -m scripts.enroll_reference add --profile pan --image path/to/pan_original.png
.venv/bin/python -m scripts.enroll_reference add --front path/to/front.jpg --back path/to/back.jpg
.venv/bin/python -m scripts.enroll_reference verify
.venv/bin/python -m scripts.enroll_reference list
```

### Aadhaar comparison and rejection

The live result shows printed OCR and decoded QR values side by side, including the OCR side and confidence, date precision, name similarity and QR format. Select a value with an eye icon to locate its source on the document. Actual values are available only with the live preview. Saved results and printable reports retain the outcomes, structured discard reasons and measurements with personal values withheld.

| Field | Comparison |
| --- | --- |
| Name | Ignore case, punctuation and repeated whitespace. A remaining spelling difference rejects the submission, even with high name similarity. |
| Birth date | Compare complete calendar dates when available. If one side provides only a year, compare only the year. |
| Gender | Compare normalized labels. |
| Aadhaar number | Compare the final four digits for Secure QR and masked numbers. Compare all 12 digits when both OCR and legacy XML contain them. Display only the ending. |
| Postal PIN | Compare the postal code when the address contains one unambiguous six-digit code and the QR provides a valid PIN. |

A single mismatch marks stages 10 and 13 failed. The assessment carries `DISCREPANCY_DETECTED` and `rejected=true`. The document is **Rejected** and the case appears in Flagged. Missing, invalid or unreadable data cannot establish agreement or a mismatch. A rejection can result from OCR error and does not establish fraud. Matching fields do not verify the issuer signature.

Use **Retry with reupload** on the affected version to rescan both sides. An unrelated upload cannot clear the block. The linked rescan must pass the comparison including the previously mismatched fields at the necessary precision. The earlier rejection remains in history. Normal review requirements still apply.

### Demonstrate SSIM with the local dataset

Keep the tab open after screening. Expand **SSIM Structural Analysis** in the right-hand workflow and select the reference, aligned upload, similarity map, mask, or final regions to replay that view on the card. Review the mean SSIM for each side and click a marked region for its mean and minimum SSIM and the upload/reference close-up. The Otsu mask illustrates automatic thresholding. The accepted mask shows pixels retained by the local change detector.

Upload both sides of an enrolled original to demonstrate a pixel-for-pixel local match. Use an altered dataset image with its matching opposite side to show localized differences. Use clean sides from two different enrollments to demonstrate the pairing difference in Judge SSIM. Dataset pairing and SSIM do not change the OCR and QR verdict. The saved report separates the document checks from judge evidence.

The judge view uses exact originals or dataset images with a consistent manifest reference. Unlinked or poorly aligned uploads show that the comparison is unavailable. Widespread differences are reported at the image level instead of assigning them to individual fields. Conclusive card-vs-QR portrait mismatches (without quality or alignment limitations) fail stage 11, emit `PORTRAIT_MISMATCH`, and flag the document as tampered; low-quality or alignment-limited scores remain inconclusive for manual review.

### Synthetic demo

Select **Synthetic demo** on a fresh upload page. Load **Passport · Clean**, then add **Visa · Clean** to the case and open **Comparison** in the evidence tab. Try **Passport · Portrait** to inspect a highlighted region or **Passport · Hit** to see a simulated lookup. The demo accepts registered sample pixels only, with a 900 KiB limit. Its fictional records, test signer, triage score and redacted previews are confined to demo evidence. See the [sample outcomes](docs/DEMO_OUTCOMES.md).

## Data and security

- The default worker uses a private process pipe. Document processing stays local. No live issuer or registry call is made. Do not expose this workstation to a network. Use the production build for review. For UI development only, use `npm run dev` with the app running on port 8000.
- The default data directory is `.local`. Use a dedicated private directory for `SCREENING_DATA`. Snapshot bodies use Fernet encryption. Case IDs, job state, timestamps, reviewer IDs, sessions stored as token hashes and audit metadata are indexed in SQLite. A local user who controls the directory can access both database and key. Restrict OS accounts, backups and Windows ACLs accordingly.
- Original external images are transient. Preview URLs are scoped to the current document. Preview images, comparison values, and derived layers are available to the submitting account from a bounded five-minute memory cache. OPANqr can write intermediate files in a temporary directory which the worker supervisor removes. No external documents, raw QR strings or face embeddings belong in logs or Git.
- Configure unique lowercase usernames in `SCREENING_REVIEWERS`, separated by commas. Set `SCREENING_<UPPERCASE_USERNAME>_PASSWORD` privately or generate local credentials. Keep the default `reviewer` account enabled to retain reviewer access to its legacy cases. Administrators can access all cases. Logout revokes the session. Sessions expire after eight hours. Use `SCREENING_SECURE_COOKIE=1` with HTTPS.
- See [.env.example](.env.example). Set `SCREENING_RECORDS=off` to disable simulated lookups and `VISA_CHRONOLOGY_CUE=1` for the optional demo cue. For immediate expiry of cases beyond the configured retention period, use `.venv/bin/python -m screening.manage expire`.
- SSIM uses the local reference index and version-matched calibration. Current generic header thresholds are disabled (the attached paper's `(250, 160)` resize, `"45"` / `>= 80%` cutoffs, and `requests` scraping are intentionally excluded; the optional VGG-16 advisory is deferred until a larger multi-identity dataset is available). Face comparison runs ArcFace-only cleanly (`adaface.enabled: false` until weights are installed) with provisional uncalibrated thresholds. Only supported PAN v2 signatures are checked. Aadhaar signature verification is unavailable. See the [implementation audit and validation results](docs/WORKSTATION_AUDIT.md).

## Verify changes

```sh
.venv/bin/python -m pytest -q tests
.venv/bin/python -m pytest -q tests/test_ssim.py
.venv-ocr/bin/python -m pytest -q -rs ocr_module/tests
.venv/bin/python scripts/check_demo_outcomes.py
npx tsc --noEmit
npm run build
npm run test:e2e
npm audit
uv pip check --python .venv/bin/python
uv pip check --python .venv-ocr/bin/python
uvx pip-audit --path .venv/lib/python*/site-packages --progress-spinner off
uvx pip-audit --path .venv-ocr/lib/python*/site-packages --progress-spinner off
```

Use the corresponding `Scripts\python.exe` and `Lib\site-packages` paths on Windows. The optional audit commands require uv and network access for package advisories. Playwright starts an isolated server on port 8031. It uses installed Google Chrome where detected, or Playwright Chromium. Override with `PLAYWRIGHT_EXECUTABLE`. The external OCR tests require cached local models. Test screenshots in `.local/walkthrough` use synthetic fixtures.
