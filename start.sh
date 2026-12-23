#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# When double-clicked from a desktop file manager (no TTY attached), reopen in a terminal window.
if [ ! -t 0 ] && [ ! -t 1 ] && [ ! -t 2 ] \
   && [ -z "${FORGECATCH_IN_TERMINAL:-}" ] \
   && [ -z "${FORGECATCH_NO_TERMINAL:-}" ] \
   && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export FORGECATCH_IN_TERMINAL=1
  WRAPPER='script="$1"; shift; "$script" "$@"; status=$?; echo ""; read -rp "ForgeCatch exited (code $status). Press Enter to close..." _'
  if command -v konsole >/dev/null 2>&1; then
    exec konsole --workdir "$ROOT_DIR" -e bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v gnome-terminal >/dev/null 2>&1; then
    exec gnome-terminal --working-directory="$ROOT_DIR" -- bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v ptyxis >/dev/null 2>&1; then
    exec ptyxis --working-directory="$ROOT_DIR" -- bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v kgx >/dev/null 2>&1; then
    exec kgx --working-directory="$ROOT_DIR" -e bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v xfce4-terminal >/dev/null 2>&1; then
    exec xfce4-terminal --working-directory="$ROOT_DIR" -x bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v kitty >/dev/null 2>&1; then
    exec kitty --directory "$ROOT_DIR" bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v alacritty >/dev/null 2>&1; then
    exec alacritty --working-directory "$ROOT_DIR" -e bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v x-terminal-emulator >/dev/null 2>&1; then
    exec x-terminal-emulator -e bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  elif command -v xterm >/dev/null 2>&1; then
    exec xterm -e bash -lc "$WRAPPER" _ "$ROOT_DIR/start.sh" "$@"
  fi
fi

FORCE_BUILD=0
if [ "${1:-}" = "--build" ]; then
  FORCE_BUILD=1
fi

if [ -f ".env" ]; then
  set -a
  # Strip CR in case .env was edited with Windows line endings.
  source <(tr -d '\r' < ".env")
  set +a
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "Error: Node.js 22.12+ and npm are required on PATH." >&2
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: $PYTHON_BIN is required. Install Python 3.14+ and retry." >&2
    exit 1
  fi
  "$PYTHON_BIN" -m venv .venv
  .venv/bin/python -m pip install -r requirements.lock
elif ! .venv/bin/python -c "import uvicorn, fastapi, cv2, cryptography, sqlalchemy, PIL, qrcode" >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.lock
fi

if [ ! -d "node_modules" ]; then
  npm ci --no-audit --no-fund
fi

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

if [ "$FORCE_BUILD" -eq 1 ] || .venv/bin/python -m screening.readiness --stale; then
  npm run build
fi

.venv/bin/python -m screening.manage migrate
.venv/bin/python -m screening.manage seed
.venv/bin/python -m screening.readiness

HOST=127.0.0.1
PORT="${PORT:-8000}"

if .venv/bin/python -c "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://${HOST}:${PORT}/health', timeout=1)" >/dev/null 2>&1; then
  echo "ForgeCatch is already running at http://${HOST}:${PORT}"
  if [ "${FORGECATCH_IN_TERMINAL:-0}" = "1" ] && [ -z "${FORGECATCH_NO_BROWSER:-}" ] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://${HOST}:${PORT}" >/dev/null 2>&1 || true
  fi
  exit 0
fi

if [ "${FORGECATCH_IN_TERMINAL:-0}" = "1" ] && [ -z "${FORGECATCH_NO_BROWSER:-}" ] && command -v xdg-open >/dev/null 2>&1; then
  (
    for _ in $(seq 1 60); do
      if .venv/bin/python -c "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://${HOST}:${PORT}/health', timeout=1)" >/dev/null 2>&1; then
        xdg-open "http://${HOST}:${PORT}" >/dev/null 2>&1 || true
        exit 0
      fi
      sleep 0.25
    done
  ) &
fi

export SCREENING_PREWARM_OCR="${SCREENING_PREWARM_OCR:-1}"
echo "Starting ForgeCatch at http://${HOST}:${PORT}"
exec .venv/bin/python -m uvicorn screening.api:app --host "$HOST" --port "$PORT" --no-access-log
