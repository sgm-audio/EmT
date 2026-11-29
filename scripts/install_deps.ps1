#!/usr/bin/env pwsh
#==============================================================================
# install_deps.ps1 — Install all dependencies for local CPU training of the
# EmT Mamba-3 plugin model on Windows (Ryzen AI 7 350 / Radeon 860M).
#
# Installs:
#   * Python venv (uv) with torch CPU, numpy, pyyaml, tqdm, kaggle, six
#   * aria2c (multi-source downloader) via chocolatey / winget
#   * tmux (terminal multiplexer for persistent training sessions)
#
# Usage:
#   pwsh -ExecutionPolicy Bypass -File scripts/install_deps.ps1
#==============================================================================
[CmdletBinding()]
param(
    [switch]$Force,
    [string]$PythonVersion = "3.12",
    [string]$VenvName = ".venv-train"
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$REPO_ROOT = Split-Path -Parent $SCRIPT_DIR

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " EmT Local CPU Training — Dependency Installer" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

#------------------------------------------------------------------------------
# 1. Detect package managers
#------------------------------------------------------------------------------
function Test-Cmd($name) {
    return (Get-Command $name -ErrorAction SilentlyContinue) -ne $null
}

$haveChoco = Test-Cmd choco
$haveWinget = Test-Cmd winget
$haveUv = Test-Cmd uv
$havePython = Test-Cmd python

Write-Host "Detected package managers:" -ForegroundColor Gray
Write-Host "  chocolatey: $haveChoco" -ForegroundColor Gray
Write-Host "  winget:     $haveWinget" -ForegroundColor Gray
Write-Host "  uv:         $haveUv" -ForegroundColor Gray
Write-Host "  python:     $havePython" -ForegroundColor Gray
Write-Host ""

if (-not $haveChoco -and -not $haveWinget) {
    Write-Error "Neither chocolatey nor winget found. Install one first to proceed."
    exit 1
}
if (-not $haveUv -and -not $havePython) {
    Write-Error "Neither uv nor python found. Install Python first."
    exit 1
}

#------------------------------------------------------------------------------
# 2. Install aria2c
#------------------------------------------------------------------------------
function Install-Aria2 {
    Write-Host "[1/4] Installing aria2c ..." -ForegroundColor Yellow
    if (Test-Cmd aria2c) {
        Write-Host "  aria2c already installed: $(Get-Command aria2c | Select-Object -ExpandProperty Source)" -ForegroundColor Green
        return
    }

    if ($haveChoco) {
        Write-Host "  Installing via chocolatey..." -ForegroundColor Gray
        choco install aria2 -y | Out-Null
    } elseif ($haveWinget) {
        Write-Host "  Installing via winget..." -ForegroundColor Gray
        winget install aria2 --accept-package-agreements --accept-source-agreements | Out-Null
    }

    if (Test-Cmd aria2c) {
        Write-Host "  aria2c installed: $(Get-Command aria2c | Select-Object -ExpandProperty Source)" -ForegroundColor Green
    } else {
        Write-Warning "aria2c installation failed — will fall back to Python/kaggle/curl for downloads."
    }
}

#------------------------------------------------------------------------------
# 3. Install tmux
#------------------------------------------------------------------------------
function Install-Tmux {
    Write-Host "[2/4] Installing tmux ..." -ForegroundColor Yellow
    if (Test-Cmd tmux) {
        Write-Host "  tmux already installed: $(Get-Command tmux | Select-Object -ExpandProperty Source)" -ForegroundColor Green
        return
    }

    if ($haveChoco) {
        Write-Host "  Installing via chocolatey..." -ForegroundColor Gray
        choco install tmux -y | Out-Null
    } elseif ($haveWinget) {
        Write-Host "  Installing via winget..." -ForegroundColor Gray
        winget install tmux --accept-package-agreements --accept-source-agreements | Out-Null
    }

    if (Test-Cmd tmux) {
        Write-Host "  tmux installed: $(Get-Command tmux | Select-Object -ExpandProperty Source)" -ForegroundColor Green
    } else {
        Write-Warning "tmux installation failed — training will run in the foreground without session persistence."
    }
}

#------------------------------------------------------------------------------
# 4. Install Python training environment
#------------------------------------------------------------------------------
function Install-PythonEnv {
    Write-Host "[3/4] Creating Python venv and installing training deps ..." -ForegroundColor Yellow
    $venvPath = Join-Path $REPO_ROOT $VenvName

    if (Test-Path $venvPath -and -not $Force) {
        Write-Host "  Venv '$VenvName' already exists. Use -Force to recreate." -ForegroundColor Green
    } else {
        if ($haveUv) {
            Write-Host "  Creating venv with uv (Python $PythonVersion)..." -ForegroundColor Gray
            & uv venv --python $PythonVersion $venvPath | Out-Null
        } else {
            Write-Host "  Creating venv with python -m venv..." -ForegroundColor Gray
            & python -m venv $venvPath | Out-Null
        }
        Write-Host "  Venv created at $venvPath" -ForegroundColor Green
    }

    $pipExe = Join-Path $venvPath "Scripts" "pip.exe"
    $pythonExe = Join-Path $venvPath "Scripts" "python.exe"

    # Install core deps via uv (preferred) or pip
    Write-Host "  Installing PyTorch CPU wheel ..." -ForegroundColor Gray
    if ($haveUv) {
        & uv pip install --python $pythonExe --index-url https://download.pytorch.org/whl/cpu torch | Out-Null
    } else {
        & $pipExe install --index-url https://download.pytorch.org/whl/cpu torch | Out-Null
    }

    Write-Host "  Installing numpy, pyyaml, tqdm, kaggle, six ..." -ForegroundColor Gray
    $pkgs = @("numpy", "pyyaml", "tqdm", "kaggle", "six")
    if ($haveUv) {
        & uv pip install --python $pythonExe $pkgs | Out-Null
    } else {
        & $pipExe install $pkgs | Out-Null
    }

    Write-Host "  Python environment ready at $venvPath" -ForegroundColor Green
    Write-Host "  Activate with: $venvPath\Scripts\Activate.ps1" -ForegroundColor Green
}

#------------------------------------------------------------------------------
# 5. Kaggle API token check
#------------------------------------------------------------------------------
function Check-KaggleToken {
    Write-Host "[4/4] Checking Kaggle API credentials ..." -ForegroundColor Yellow
    $kaggleDir = Join-Path $env:USERPROFILE ".kaggle"
    $tokenFile = Join-Path $kaggleDir "access_token"
    $envToken = $env:KAGGLE_API_TOKEN

    if ($envToken) {
        Write-Host "  KAGGLE_API_TOKEN environment variable is set." -ForegroundColor Green
    } elseif (Test-Path $tokenFile) {
        Write-Host "  Kaggle token file found at $tokenFile" -ForegroundColor Green
    } else {
        Write-Warning "No Kaggle credentials found."
        Write-Host "  To download datasets from Kaggle, set KAGGLE_API_TOKEN or run:"
        Write-Host "    kaggle auth login"
        Write-Host "  Or place your token at: $tokenFile"
    }
}

#------------------------------------------------------------------------------
# Main
#------------------------------------------------------------------------------
Install-Aria2
Install-Tmux
Install-PythonEnv
Check-KaggleToken

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Installation complete!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Gray
Write-Host "  1. Activate venv:  $VenvName\Scripts\Activate.ps1" -ForegroundColor Gray
Write-Host "  2. Download data:  pwsh scripts/download_data.ps1" -ForegroundColor Gray
Write-Host "  3. Train (tmux):   pwsh scripts/train_cpu.ps1 -UseTmux" -ForegroundColor Gray
Write-Host "  4. Train (fg):     pwsh scripts/train_cpu.ps1" -ForegroundColor Gray
Write-Host ""
