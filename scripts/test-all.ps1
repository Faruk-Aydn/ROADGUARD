$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PytestExe = Join-Path $RepoRoot ".venv\Scripts\pytest.exe"
$RuffExe = Join-Path $RepoRoot ".venv\Scripts\ruff.exe"

if (-not (Test-Path $PytestExe)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

Push-Location $RepoRoot
try {
    Write-Host "=== Running Python tests (backend + vision) ==="
    & $PytestExe backend/tests vision/tests -v

    Write-Host "=== Running Python linter (ruff) ==="
    & $RuffExe check backend vision

    Write-Host "=== Running Frontend checks (test, lint, build) ==="
    Push-Location (Join-Path $RepoRoot "frontend")
    try {
        npm run test -- --run
        npm run lint
        npm run build
    }
    finally {
        Pop-Location
    }

    Write-Host "All checks passed."
}
finally {
    Pop-Location
}
