# ATLAS setup for Windows (PowerShell)
# Installs Python dependencies, builds the dashboard and seeds the offline demo memory.
# Usage:  .\setup.ps1              (full setup)
#         .\setup.ps1 -SkipDemo    (skip the ~2 minute demo ingestion)

param(
    [switch]$SkipDemo
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Write-Step($message) {
    Write-Host "`n==> $message" -ForegroundColor Cyan
}

Write-Step "Checking Python"
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    Write-Host "Python was not found on PATH. Install Python 3.10+ from python.org and retry." -ForegroundColor Red
    exit 1
}
& $python --version

Write-Step "Installing Python dependencies"
& $python -m pip install --upgrade pip
& $python -m pip install -r (Join-Path $root "backend\requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Host "Dependency installation failed. Check the output above." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Step "Dashboard"
$frontend = Join-Path $root "frontend"
if (Get-Command bun -ErrorAction SilentlyContinue) {
    Push-Location $frontend
    bun install
    if ($LASTEXITCODE -eq 0) { bun run build }
    Pop-Location
} else {
    Write-Host "bun not found: skipping dashboard build. Install bun (https://bun.sh) or use npm." -ForegroundColor Yellow
}

if (-not $SkipDemo) {
    Write-Step "Seeding demo memory (real detections, ~2 minutes on CPU)"
    Push-Location (Join-Path $root "backend")
    & $python -m atlas.cli seed-demo
    Pop-Location
}

Write-Step "Done"
Write-Host "Start the system with:  .\start.ps1" -ForegroundColor Green
Write-Host "Then open:              http://127.0.0.1:8010"
Write-Host "Dashboard dev server:   cd frontend; bun run dev  (http://127.0.0.1:5175)"
