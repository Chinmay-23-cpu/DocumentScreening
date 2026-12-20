@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "FORCE_BUILD=0"
if /i "%~1"=="--build" set "FORCE_BUILD=1"

if exist ".env" (
  for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    if not "%%~A"=="" set "%%~A=%%~B"
  )
)

where node >nul 2>nul
if errorlevel 1 (
  echo Error: Node.js 22.12+ is required on PATH.
  exit /b 1
)
where npm.cmd >nul 2>nul
if errorlevel 1 (
  echo Error: npm is required on PATH.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Error: Python 3.14+ is required on PATH.
    exit /b 1
  )
  python -m venv .venv
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -c "import uvicorn, fastapi, cv2, cryptography, sqlalchemy, PIL, qrcode" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.lock
  if errorlevel 1 exit /b 1
)

if not exist "node_modules" (
  call npm.cmd ci --no-audit --no-fund
  if errorlevel 1 exit /b 1
)

if not exist ".local\tessdata" mkdir ".local\tessdata"
if not exist ".local\tessdata\eng.traineddata" (
  ".venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata', '.local/tessdata/eng.traineddata.tmp')"
  if errorlevel 1 exit /b 1
  move /y ".local\tessdata\eng.traineddata.tmp" ".local\tessdata\eng.traineddata" >nul
  if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -c "import hashlib, pathlib, sys; digest = hashlib.sha256(pathlib.Path('.local/tessdata/eng.traineddata').read_bytes()).hexdigest(); sys.exit(0 if digest == '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2' else 1)"
if errorlevel 1 (
  echo The English OCR asset does not match the verified build.
  exit /b 1
)

set "NEED_BUILD=0"
if "%FORCE_BUILD%"=="1" set "NEED_BUILD=1"
if not exist "dist\index.html" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="1" (
  call npm.cmd run build
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m screening.manage migrate
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m screening.manage seed
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m screening.manage credentials
if errorlevel 1 exit /b 1

if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8000"
echo Starting ForgeCatch at http://%HOST%:%PORT%
".venv\Scripts\python.exe" -m uvicorn screening.api:app --host %HOST% --port %PORT% --no-access-log
