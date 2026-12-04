# Full workspace check: formatting, clippy, tests and window start-up.
# Usage:  pwsh scripts/check.ps1   (add -NoGui to skip the window test)
param([switch]$NoGui)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

function Step($name, [scriptblock]$cmd) {
    Write-Host "==> $name" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name" -ForegroundColor Red; exit 1 }
}

Step 'cargo fmt --check'  { cargo fmt --all -- --check }
Step 'cargo clippy'       { cargo clippy --workspace --all-targets -- -D warnings }
Step 'cargo test'         { cargo test --workspace }
if (-not $NoGui) {
    Step 'wgpu window (--smoke)' { cargo run -q -p app-gui -- --smoke }
}
Write-Host 'All green.' -ForegroundColor Green
