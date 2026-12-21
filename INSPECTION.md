# PAN QR Inspection Report (`OPANqr`)

## Submodule Details
- **Path**: `third_party/OPANqr`
- **Repository**: `https://github.com/serv0id/OPANqr.git`
- **License**: MIT
- **Pinned Commit**: `443820f59e1f4d6a83ed757c7059b81d767f3da5` (`443820f`)
- **Working Tree Status**: Clean (no files edited in `third_party/OPANqr`).

## Environment & Dependencies Verified
Installed in `.venv-ocr` (Python 3.12.16):
- `loguru==0.7.3`
- `construct==2.10.70`
- `click==8.5.1`
- `bitstring==4.3.1`
- `ecdsa==0.19.2`
- `zxing-cpp==3.2.2`
- `pyzbar==0.1.9`
- `opencv-contrib-python==4.10.0.84` (`cv2.wechat_qrcode_WeChatQRCode` initializes offline)
- `rapidfuzz==3.10.1`
- `pillow==11.0.0`

CLI entrypoint check:
- `.venv-ocr/bin/python third_party/OPANqr/main.py --help` exited `0`.

## Smoke Test Results
Command: `.venv-ocr/bin/pytest ocr_module/tests -v`
- **Total**: `87 passed, 1 skipped` (10.74s)
- **Fabricated signed v2 QR smoke test (`test_fabricated_signed_v2_genuine_tampered_garbage`)**: **PASSED**
  - Uses a patched **copy** of `third_party/OPANqr` inside pytest `tmp_path` (replacing only `ECC_KEY_1` in the copy's `constants/values.py` with a throwaway ECDSA P-384/SHA-384 test key). `third_party/OPANqr` itself is never edited.
  - Genuine payload (part 1: 96×120 WebP image + unknown blob `0x0301`; part 2: zlib-compressed PII): `status == "OK"`, `signature_verified is True`, PNG photo re-encoded cleanly (`(96, 120)`), all 4 fields mapped (`FName` → `parent_name`).
  - Tampered signature: `status == "OK"`, `signature_verified is False`, `SIGNATURE_INVALID` warning emitted, fields and photo recovered via rerun without `--verify`.
  - Garbage input (`"9" * 600`): `status == "QR_DECODE_FAILED"`, `signature_verified is None`, no exception raised.
- **Real-card v2 smoke test (`test_real_card_v2_smoke`)**: **SKIPPED**
  - Reason: `ocr_module/tests/pan/fixtures/private/sample_v2.txt` and `expected.json` are not present in this environment. The directory is gitignored so real/consented fixtures can be dropped in locally to run the smoke test.
- **Existing Aadhaar + legacy tests**: **PASSED** (58/58 unchanged before and after implementation).

## UNKNOWN / Unverified Items
1. **Legacy v1 PAN QR key names**: No real unsigned v1 PAN QR sample is available. Per requirement, `_V1_KEY_MAP` in `ocr_module/pan_qr_adapter.py` is empty and v1 payloads return `status="QR_FORMAT_UNSUPPORTED"`, `signature_verified=None`, warning `QR_V1_UNSIGNED`.
2. **Real-card OPANqr smoke run**: Not executed here because no real-card fixture (`fixtures/private/sample_v2.txt`) is present.
3. **Business PAN PII layout**: OPANqr's positional regex (`b"\x08\x02(.)"`) is unimplemented for non-individual PANs (`pan[3] != "P"`). The adapter catches `IndexError` → `PARTIAL_FIELDS` and marks non-individual PANs with `NON_INDIVIDUAL_PAN` + `PARTIAL_FIELDS` without crashing.
4. **Live OCR accuracy on real physical PAN cards**: End-to-end pipeline tests use fabricated synthetic images with a deterministic OCR stub; real-world card skew/glare/font accuracy and real-card face similarity calibration remain unmeasured without consented samples.
5. **PAN check letter**: Not verified (per specification).
