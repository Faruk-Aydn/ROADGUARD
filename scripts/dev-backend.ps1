$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$UvicornExe = Join-Path $RepoRoot ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $UvicornExe)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

Push-Location (Join-Path $RepoRoot "backend")
try {
    & $UvicornExe app.main:app --reload --host 127.0.0.1 --port 8000
}
finally {
    Pop-Location
}
