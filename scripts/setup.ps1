$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
function Assert-Step { if ($LASTEXITCODE -ne 0) { throw "Provisioning failed with exit code $LASTEXITCODE." } }
python -m venv .venv
Assert-Step
& .\.venv\Scripts\python.exe -m pip install -r requirements.lock
Assert-Step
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
& .\.venv\Scripts\python.exe -m screening.manage credentials
Assert-Step
