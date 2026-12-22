$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
function Assert-Step { if ($LASTEXITCODE -ne 0) { throw "Provisioning failed with exit code $LASTEXITCODE." } }
python -m venv .venv
Assert-Step
& .\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3.1
Assert-Step
& .\.venv\Scripts\python.exe -m pip install -r requirements.lock
Assert-Step
& .\.venv\Scripts\python.exe -m pip install -r requirements-ssim.txt
Assert-Step
$hasPython312 = $false
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -c "import sys" 2>$null
    $hasPython312 = $LASTEXITCODE -eq 0
}
if ($env:OCR_PYTHON -or $hasPython312 -or (Test-Path .venv-ocr\Scripts\python.exe)) {
    if (-not (Test-Path .venv-ocr\Scripts\python.exe)) {
        if ($env:OCR_PYTHON) { & $env:OCR_PYTHON -m venv .venv-ocr }
        else { py -3.12 -m venv .venv-ocr }
        Assert-Step
    }
    & .\.venv-ocr\Scripts\python.exe -m ensurepip
    Assert-Step
    & .\.venv-ocr\Scripts\python.exe -m pip install --upgrade pip==26.3.1
    Assert-Step
    & .\.venv-ocr\Scripts\python.exe -m pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
    Assert-Step
    & .\.venv-ocr\Scripts\python.exe -m pip install -r ocr_module/requirements.txt
    Assert-Step
    & .\.venv-ocr\Scripts\python.exe -m pip check
    Assert-Step
} else { Write-Warning 'Set OCR_PYTHON to install external OCR.' }
npm.cmd ci --no-audit --no-fund
Assert-Step
$assetDirectory = New-Item -ItemType Directory -Force .local/tessdata
$languageFile = Join-Path $assetDirectory.FullName 'eng.traineddata'
if (-not (Test-Path $languageFile)) {
    Invoke-WebRequest 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata' -OutFile $languageFile
}
if ((Get-FileHash $languageFile).Hash -ne '7D4322BD2A7749724879683FC3912CB542F19906C83BCC1A52132556427170B2') {
    throw 'The English OCR asset does not match the verified build.'
}
npm.cmd run build
Assert-Step
& .\.venv\Scripts\python.exe -m screening.manage migrate
Assert-Step
& .\.venv\Scripts\python.exe -m screening.manage seed
Assert-Step
& .\.venv\Scripts\python.exe -m screening.readiness
Assert-Step
