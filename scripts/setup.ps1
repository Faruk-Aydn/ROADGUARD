$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if (-not (Test-Path ".venv")) {
        Write-Host "Creating Python virtual environment at .venv..."
        python -m venv .venv
    }

    $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    Write-Host "Installing backend and vision packages in editable mode..."
    & $PythonExe -m pip install --upgrade pip
    & $PythonExe -m pip install -e "./backend[dev]" -e "./vision[inference,dev]"

    Write-Host "Installing frontend npm dependencies..."
    Push-Location (Join-Path $RepoRoot "frontend")
    try {
        npm install
    }
    finally {
        Pop-Location
    }

    Write-Host "Setup completed."
}
finally {
    Pop-Location
}
