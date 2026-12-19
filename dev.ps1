$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$UiDir = Join-Path $RepoRoot "ui"
$TauriBin = Join-Path $UiDir "node_modules\.bin\tauri.cmd"

if (-not (Test-Path $TauriBin)) {
    Write-Host "Installing frontend dependencies in ui/..." -ForegroundColor Yellow
    npm --prefix $UiDir install
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

Push-Location $RepoRoot
try {
    & $TauriBin dev @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
