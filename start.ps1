# ATLAS launcher: serves the API and the built dashboard on http://127.0.0.1:8010
# Usage:  .\start.ps1            (default port 8000)
#         .\start.ps1 -Port 8010
param(
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    Write-Host "Python was not found on PATH. Install Python 3.10+ and retry." -ForegroundColor Red
    exit 1
}

$dist = Join-Path $root "frontend\dist\index.html"
if (-not (Test-Path $dist)) {
    Write-Host "Dashboard build not found. Run 'bun run build' in frontend/ (the API still works without it)." -ForegroundColor Yellow
}

Write-Host "ATLAS starting on http://127.0.0.1:$Port" -ForegroundColor Cyan
$args = @("backend\run.py", "--port", "$Port")
if ($Reload) { $args += "--reload" }
& $python @args
