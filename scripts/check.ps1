# Comprobación completa del workspace: formato, clippy, tests y arranque de la ventana.
# Uso:  pwsh scripts/check.ps1   (añadir -NoGui para omitir la prueba de la ventana)
param([switch]$NoGui)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

function Step($name, [scriptblock]$cmd) {
    Write-Host "==> $name" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FALLO: $name" -ForegroundColor Red; exit 1 }
}

Step 'cargo fmt --check'  { cargo fmt --all -- --check }
Step 'cargo clippy'       { cargo clippy --workspace --all-targets -- -D warnings }
Step 'cargo test'         { cargo test --workspace }
if (-not $NoGui) {
    Step 'ventana wgpu (--smoke)' { cargo run -q -p app-gui -- --smoke }
}
Write-Host 'Todo en verde.' -ForegroundColor Green
