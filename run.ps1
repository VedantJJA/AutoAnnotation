$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is not installed. Run .\setup.ps1 first."
}

if (-not (Test-Path (Join-Path $PSScriptRoot ".venv"))) {
    throw "Virtual environment not found. Run .\setup.ps1 first."
}

if (-not (Test-Path (Join-Path $PSScriptRoot "models\sam2.1_hiera_base_plus.pt"))) {
    throw "SAM 2.1 model checkpoint not found. Run .\setup.ps1 first."
}

uv run --no-sync python desktop_studio.py
exit $LASTEXITCODE
