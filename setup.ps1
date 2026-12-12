$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv not found. Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv installation succeeded but uv is not on PATH. Restart your terminal and re-run setup.ps1."
    }
}

Write-Host "Syncing Python environment and dependencies with uv..."
$env:SAM2_BUILD_CUDA = "0"
uv sync
if ($LASTEXITCODE -ne 0) {
    throw "uv sync failed."
}

Write-Host "Verifying PyTorch CUDA availability..."
uv run --no-sync python -c "import torch, torchvision; print(torch.__version__, 'CUDA:', torch.version.cuda, 'Available:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA is not available'"
if ($LASTEXITCODE -ne 0) {
    throw "CUDA verification failed."
}

$modelDir = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelDir "sam2.1_hiera_base_plus.pt"
$expectedHash = "A2345AEDE8715AB1D5D31B4A509FB160C5A4AF1970F199D9054CCFB746C004C5"
$modelUrl = "https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt"

if (-not (Test-Path $modelPath) -or (Get-FileHash $modelPath -Algorithm SHA256).Hash -ne $expectedHash) {
    Write-Host "Downloading SAM 2.1 Hiera Base+ model checkpoint..."
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    $partial = "$modelPath.partial"
    curl.exe -fL --retry 3 -o $partial $modelUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Model download failed."
    }
    $actualHash = (Get-FileHash $partial -Algorithm SHA256).Hash
    if ($actualHash -ne $expectedHash) {
        Remove-Item -Force $partial -ErrorAction SilentlyContinue
        throw "Model checksum verification failed. Expected $expectedHash, got $actualHash."
    }
    Move-Item -Force -LiteralPath $partial -Destination $modelPath
} else {
    Write-Host "SAM 2.1 model checkpoint already present and verified."
}

Write-Host "Setup complete. Run .\run.ps1 to launch Annotation Studio."
