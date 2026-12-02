$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RuffExe = Join-Path $RepoRoot ".venv\Scripts\ruff.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

Push-Location $RepoRoot
try {
    Write-Host "=== Starting disposable PostgreSQL test database (db-test) ==="
    # docker writes progress to stderr; route it through cmd so PowerShell 5.1 does not flag it.
    cmd /c "docker compose --profile test up -d --wait db-test 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "db-test could not be started (is Docker Desktop running?)." }

    Write-Host "=== Running Python tests (backend + vision + training/evaluation scripts) ==="
    & $PythonExe -m pytest backend/tests vision/tests scripts -q
    if ($LASTEXITCODE -ne 0) { throw "Python tests failed." }

    Write-Host "=== Running Python linter (ruff) ==="
    & $RuffExe check backend vision scripts
    if ($LASTEXITCODE -ne 0) { throw "Ruff reported problems." }

    Write-Host "=== Running Frontend checks (test, lint, build) ==="
    Push-Location (Join-Path $RepoRoot "frontend")
    try {
        npm run test -- --run
        if ($LASTEXITCODE -ne 0) { throw "Frontend tests failed." }
        npm run lint
        if ($LASTEXITCODE -ne 0) { throw "ESLint reported problems." }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    }
    finally {
        Pop-Location
    }

    Write-Host "All checks passed."
}
finally {
    Pop-Location
}
