param(
    # Serve on all interfaces (phone browser over hotspot / Tailscale).
    [switch]$Lan
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $RepoRoot "frontend")
try {
    if ($Lan) {
        # npm.cmd: the npm.ps1 shim drops "--", so Vite would never see --host.
        npm.cmd run dev -- --host 0.0.0.0
    }
    else {
        npm run dev
    }
}
finally {
    Pop-Location
}
