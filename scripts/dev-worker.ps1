$ErrorActionPreference = "Stop"

# Starts the long-running vision worker (loads the YOLO model once, then polls the
# PostgreSQL job queue). Run it next to dev-backend.ps1. Set VISION_DEVICE=cpu to
# force CPU when the GPU is busy (e.g. during training).

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

Push-Location (Join-Path $RepoRoot "backend")
try {
    & $PythonExe -m app.workers.vision_worker
}
finally {
    Pop-Location
}
