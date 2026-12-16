# Cliptioner first-run setup.
# Runs once: installs Python 3.12, all Python packages, and ffmpeg (if missing).
# Heavy downloads happen here (several GB, one time only).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($msg) { Write-Host ""; Write-Host "== $msg ==" -ForegroundColor Cyan }

$venvPython = Join-Path $root 'venv\Scripts\python.exe'
$ready = Join-Path $root 'venv\.setup-ok'
if (Test-Path $ready) {
    Write-Host 'Cliptioner is already installed.'
    exit 0
}

$uv = Join-Path $root 'installer\tools\uv.exe'
if (-not (Test-Path $uv)) {
    Write-Host 'ERROR: installer\tools\uv.exe is missing. Reinstall Cliptioner.'
    exit 1
}

Step 'Installing Python 3.12'
& $uv python install 3.12
if ($LASTEXITCODE -ne 0) { throw 'Python install failed.' }
if (-not (Test-Path $venvPython)) {
    & $uv venv venv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the environment.' }
}

Step 'Installing packages (one-time download, several GB)'
# WhisperX must come from GitHub (the PyPI release is incompatible with
# pyannote 4.x). Install the zip first so requirements.txt sees it as
# satisfied; a zip URL also avoids needing git on the user's machine.
& $uv pip install --python $venvPython "https://github.com/m-bain/whisperX/archive/refs/heads/main.zip"
if ($LASTEXITCODE -ne 0) { throw 'WhisperX install failed.' }
& $uv pip install --python $venvPython -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Package install failed.' }

# WhisperX's dependency pins pull the plain PyPI (CPU) build of torch even if
# a CUDA build was installed earlier, so on NVIDIA machines we swap in the
# cu126 build last. The pinned versions match the tested release set.
$gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
       Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1
if ($gpu) {
    Write-Host "NVIDIA GPU found: $($gpu.Name)"
    Write-Host 'Swapping in the CUDA build of PyTorch for fast transcription.'
    & $uv pip install --python $venvPython `
        "torch==2.8.0+cu126" "torchaudio==2.8.0+cu126" "torchvision==0.23.0+cu126" `
        --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch install failed.' }
} else {
    Write-Host 'No NVIDIA GPU found - keeping the CPU build of PyTorch.'
    Write-Host 'Everything still works, but transcription and rendering will be slower.'
}

Step 'Checking ffmpeg'
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host 'ffmpeg is already installed.'
} else {
    Write-Host 'Downloading ffmpeg (about 80 MB)...'
    $zip  = Join-Path $env:TEMP 'cliptioner-ffmpeg.zip'
    $dest = Join-Path $env:TEMP 'cliptioner-ffmpeg'
    Invoke-WebRequest 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile $zip
    if (Test-Path $dest) { Remove-Item $dest -Recurse -Force }
    Expand-Archive $zip -DestinationPath $dest -Force
    $inner = Get-ChildItem $dest -Directory | Select-Object -First 1
    New-Item -ItemType Directory -Force (Join-Path $root 'ffmpeg') | Out-Null
    Copy-Item (Join-Path $inner.FullName 'bin') (Join-Path $root 'ffmpeg\bin') -Recurse -Force
    Remove-Item $zip -Force
    Remove-Item $dest -Recurse -Force
    Write-Host 'ffmpeg installed inside the Cliptioner folder.'
}

Step 'Checking Ollama (optional - local AI models for clip picking)'
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host 'Ollama is already installed.'
} elseif (Get-Command winget -ErrorAction SilentlyContinue) {
    Write-Host 'Installing Ollama with winget...'
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements --disable-interactivity
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Ollama install was skipped. You can install it later from https://ollama.com'
    }
} else {
    Write-Host 'Ollama not found. Install it later from https://ollama.com (optional).'
}

New-Item -ItemType File -Force $ready | Out-Null
Write-Host ''
Write-Host 'Setup complete!' -ForegroundColor Green
