param(
    # Listen on all interfaces so a phone on the same Wi-Fi/hotspot can send GPS (in-vehicle use).
    [switch]$Lan
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$UvicornExe = Join-Path $RepoRoot ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $UvicornExe)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

$BindHost = "127.0.0.1"
if ($Lan) {
    $BindHost = "0.0.0.0"
    $Ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
        Select-Object -ExpandProperty IPAddress
    Write-Host "LAN mode: phone GPS URL host = one of: $($Ips -join ', ') (port 8000)"
    Write-Host "GPSLogger URL: http://<IP>:8000/api/v1/gps/ingest?token=<GPS_INGEST_TOKEN>&lat=%LAT&lon=%LON&timestamp=%TIMESTAMP&acc=%ACC&spd=%SPD"
}

Push-Location (Join-Path $RepoRoot "backend")
try {
    & $UvicornExe app.main:app --reload --host $BindHost --port 8000
}
finally {
    Pop-Location
}
