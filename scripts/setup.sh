#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip==26.3.1
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -r requirements-ssim.txt
if [ -x .venv-ocr/bin/python ] || [ -n "${OCR_PYTHON:-}" ] || command -v python3.12 >/dev/null; then
  if [ ! -x .venv-ocr/bin/python ]; then "${OCR_PYTHON:-python3.12}" -m venv .venv-ocr; fi
  .venv-ocr/bin/python -m ensurepip
  .venv-ocr/bin/python -m pip install --upgrade pip==26.3.1
  .venv-ocr/bin/python -m pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
  .venv-ocr/bin/python -m pip install -r ocr_module/requirements.txt
  .venv-ocr/bin/python -m pip check
else
  echo "Set OCR_PYTHON to a Python 3.12 executable to install external OCR."
fi
npm ci --no-audit --no-fund

mkdir -p .local/tessdata
LANG_FILE=".local/tessdata/eng.traineddata"
EXPECTED_SHA="7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
if [ ! -f "$LANG_FILE" ]; then
  URL="https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$URL" -o "${LANG_FILE}.tmp"
  else
    .venv/bin/python -c "import urllib.request; urllib.request.urlretrieve('$URL', '${LANG_FILE}.tmp')"
  fi
  mv "${LANG_FILE}.tmp" "$LANG_FILE"
fi
.venv/bin/python -c "import hashlib, pathlib, sys; digest = hashlib.sha256(pathlib.Path('$LANG_FILE').read_bytes()).hexdigest(); sys.exit(0 if digest == '$EXPECTED_SHA' else 1)" || {
  echo "The English OCR asset does not match the verified build." >&2
  exit 1
}

npm run build
.venv/bin/python -m screening.manage migrate
.venv/bin/python -m screening.manage seed
.venv/bin/python -m screening.readiness
