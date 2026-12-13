# Start the demo: FastAPI back end + the built React front end, both on http://127.0.0.1:8000
#   .\start.ps1            (optional: -Port 8080)
param([int]$Port = 8000)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "No virtual environment found. Follow the installation steps in README.md first."
}
if (-not (Test-Path "data\scifact\index.sqlite") -and -not (Test-Path "data\nfcorpus\index.sqlite")) {
    throw "No collection found. Run:  python -m scripts.prepare_data  and  python -m scripts.build_dense"
}
if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building the front end (first run only) ..."
    Push-Location frontend
    npm install --no-fund --no-audit
    npm run build
    Pop-Location
}

Write-Host ""
Write-Host "  Interactive Hybrid Search  ->  http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "  (the models load in the background; the status pill in the page turns green when ready)"
Write-Host ""
& .\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port $Port
