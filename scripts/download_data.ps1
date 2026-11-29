#!/usr/bin/env pwsh
#==============================================================================
# download_data.ps1 -- Download audio training data for EmT Mamba-3 model.
#
# Download strategy (tried in order):
#   1. aria2c  (multi-source, resume, segmented -- preferred)
#   2. Python requests / kaggle API
#   3. curl
#   4. wget
#
# Supports Kaggle public datasets and direct HTTP(S) URLs.
#
# Usage:
#   pwsh scripts/download_data.ps1 -Dataset sapanmankad/gujarati-spoken-digits-dataset -OutDir data/kaggle_dl
#   pwsh scripts/download_data.ps1 -Url https://example.com/audio.zip -OutDir data/direct
#==============================================================================
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$Dataset,          # Kaggle dataset ref, e.g. "user/dataset-name"

    [Parameter(Mandatory = $false)]
    [string]$Url,              # Direct HTTP(S) URL to a .zip/.tar/.wav file

    [Parameter(Mandatory = $false)]
    [string]$OutDir = "data/kaggle_dl",

    [switch]$Force,            # Re-download even if files exist
    [int]$MaxRetries = 3,
    [int]$Aria2Connections = 16
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$REPO_ROOT = Split-Path -Parent $SCRIPT_DIR

#------------------------------------------------------------------------------
# Helpers
#------------------------------------------------------------------------------
function Test-Cmd($name) {
    return $null -ne (Get-Command $name -CommandType Application -ErrorAction SilentlyContinue)
}

function Invoke-WithRetry([scriptblock]$sb, [int]$attempts) {
    $lastError = $null
    for ($i = 1; $i -le $attempts; $i++) {
        try {
            return & $sb
        } catch {
            $lastError = $_
            Write-Warning "Attempt $i/$attempts failed: $($_.Exception.Message)"
            if ($i -lt $attempts) {
                Start-Sleep -Seconds 5
            }
        }
    }
    throw $lastError
}

function Initialize-Directory([string]$path) {
    if (-not (Test-Path $path)) {
        New-Item -ItemType Directory -Path $path -Force | Out-Null
    }
}

#------------------------------------------------------------------------------
# Determine output directory
#------------------------------------------------------------------------------
if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $REPO_ROOT $OutDir
}
Initialize-Directory $OutDir

#------------------------------------------------------------------------------
# Check for aria2c
#------------------------------------------------------------------------------
$haveAria2 = Test-Cmd aria2c
$haveCurl = Test-Cmd curl
$haveWget = Test-Cmd wget
$haveKaggle = Test-Cmd kaggle

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " EmT Data Downloader" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Output dir: $OutDir" -ForegroundColor Gray
Write-Host "aria2c:     $haveAria2" -ForegroundColor Gray
Write-Host "curl:       $haveCurl" -ForegroundColor Gray
Write-Host "wget:       $haveWget" -ForegroundColor Gray
Write-Host "kaggle:     $haveKaggle" -ForegroundColor Gray
Write-Host ""

#------------------------------------------------------------------------------
# Method 1: aria2c (preferred)
#------------------------------------------------------------------------------
function Invoke-Aria2Download {
    param([string]$Source, [string]$DestDir, [string]$Label)

    if (-not $haveAria2) { return $false }

    Write-Host "[aria2c] Downloading $Label ..." -ForegroundColor Yellow
    $aria2Exe = (Get-Command aria2c -CommandType Application | Select-Object -ExpandProperty Source)

    $aria2Args = @(
        "-x", $Aria2Connections,
        "-s", $Aria2Connections,
        "-k", "1M",
        "--min-split-size", "1M",
        "--max-connection-per-server", $Aria2Connections,
        "--continue=true",
        "--dir=$DestDir",
        "--console-log-level=notice",
        "--summary-interval=10",
        $Source
    )

    try {
        & $aria2Exe @aria2Args
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[aria2c] $Label completed." -ForegroundColor Green
            return $true
        } else {
            Write-Warning "[aria2c] $Label exited with code $LASTEXITCODE"
            return $false
        }
    } catch {
        Write-Warning "[aria2c] $Label failed: $($_.Exception.Message)"
        return $false
    }
}

#------------------------------------------------------------------------------
# Method 2: Python (kaggle API or requests)
#------------------------------------------------------------------------------
function Invoke-PythonDownload {
    param([string]$Source, [string]$DestDir, [string]$Label)

    $pythonExe = Join-Path $REPO_ROOT ".venv-train\Scripts\python.exe"
    if (-not (Test-Path $pythonExe)) {
        $pythonExe = "python"
    }

    $dlScript = @"
import os, sys, zipfile, tarfile, io, time
from pathlib import Path

dest = Path(sys.argv[1])
source = sys.argv[2]
label = sys.argv[3]
dest.mkdir(parents=True, exist_ok=True)

def unzip(path):
    with zipfile.ZipFile(path) as z:
        z.extractall(dest)
    path.unlink()

def untar(path):
    with tarfile.open(path) as t:
        t.extractall(dest)
    path.unlink()

try:
    if source.startswith("kaggle:"):
        ds = source[len("kaggle:"):]
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(ds, path=str(dest), unzip=True, quiet=False)
        print(f"[python] {label}: Kaggle download complete")
    else:
        import requests
        r = requests.get(source, stream=True, timeout=60)
        r.raise_for_status()
        fname = Path(source).name or "download.bin"
        fpath = dest / fname
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(fpath, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done * 100 // total
                        print(f"[python] {label}: {pct}%", end="\r")
        print(f"\n[python] {label}: downloaded {fpath.name} ({done} bytes)")
        if fpath.suffix.lower() == ".zip":
            unzip(fpath)
        elif fpath.suffix.lower() in (".tar", ".tar.gz", ".tgz"):
            untar(fpath)
    sys.exit(0)
except Exception as e:
    print(f"[python] {label}: FAILED: {e}", file=sys.stderr)
    sys.exit(1)
"@

    $dlScriptPath = Join-Path $env:TEMP "emt_download_$([Guid]::NewGuid()).py"
    $dlScript | Out-File -FilePath $dlScriptPath -Encoding utf8

    $pyArgs = @($dlScriptPath, $DestDir, $Source, $Label)
    try {
        & $pythonExe @pyArgs
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[python] $Label completed." -ForegroundColor Green
            return $true
        } else {
            Write-Warning "[python] $Label exited with code $LASTEXITCODE"
            return $false
        }
    } catch {
        Write-Warning "[python] $Label failed: $($_.Exception.Message)"
        return $false
    } finally {
        if (Test-Path $dlScriptPath) { Remove-Item $dlScriptPath -Force }
    }
}

#------------------------------------------------------------------------------
# Method 3: curl
#------------------------------------------------------------------------------
function Invoke-CurlDownload {
    param([string]$Source, [string]$DestDir, [string]$Label)

    if (-not $haveCurl) { return $false }

    Write-Host "[curl] Downloading $Label ..." -ForegroundColor Yellow
    $curlExe = (Get-Command curl -CommandType Application | Select-Object -ExpandProperty Source)
    $fname = [System.IO.Path]::GetFileName($Source)
    if (-not $fname) { $fname = "download.bin" }
    $destFile = Join-Path $DestDir $fname

    $curlArgs = @("-L", "--continue-at", "-", "--output", $destFile, $Source)
    try {
        & $curlExe @curlArgs
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[curl] $Label completed." -ForegroundColor Green
            return $true
        } else {
            Write-Warning "[curl] $Label exited with code $LASTEXITCODE"
            return $false
        }
    } catch {
        Write-Warning "[curl] $Label failed: $($_.Exception.Message)"
        return $false
    }
}

#------------------------------------------------------------------------------
# Method 4: wget
#------------------------------------------------------------------------------
function Invoke-WgetDownload {
    param([string]$Source, [string]$DestDir, [string]$Label)

    if (-not $haveWget) { return $false }

    Write-Host "[wget] Downloading $Label ..." -ForegroundColor Yellow
    $wgetExe = (Get-Command wget -CommandType Application | Select-Object -ExpandProperty Source)
    $wgetArgs = @("-c", "-P", $DestDir, $Source)
    try {
        & $wgetExe @wgetArgs
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[wget] $Label completed." -ForegroundColor Green
            return $true
        } else {
            Write-Warning "[wget] $Label exited with code $LASTEXITCODE"
            return $false
        }
    } catch {
        Write-Warning "[wget] $Label failed: $($_.Exception.Message)"
        return $false
    }
}

#------------------------------------------------------------------------------
# Check if output already has content
#------------------------------------------------------------------------------
function Test-DirectoryContent([string]$dir) {
    if (-not (Test-Path $dir)) { return $false }
    $items = Get-ChildItem $dir -Force -ErrorAction SilentlyContinue
    return ($items | Measure-Object).Count -gt 0
}

#------------------------------------------------------------------------------
# Main download logic
#------------------------------------------------------------------------------
if ($Force -or -not (Test-DirectoryContent $OutDir)) {
    if ($Dataset) {
        $kaggleSource = "kaggle:$Dataset"
        $downloaded = $false

        # Try aria2c first (with kaggle URL), then python kaggle API
        $kaggleUrl = "https://www.kaggle.com/api/v1/datasets/download/$Dataset"
        if ($haveAria2) {
            $downloaded = Invoke-WithRetry {
                Invoke-Aria2Download -Source $kaggleUrl -DestDir $OutDir -Label "Kaggle: $Dataset"
            } -attempts $MaxRetries
        }
        if (-not $downloaded -and $haveKaggle) {
            Write-Host "[kaggle CLI] Downloading dataset $Dataset ..." -ForegroundColor Yellow
            try {
                & kaggle datasets download -d $Dataset -p $OutDir --unzip --quiet
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "[kaggle CLI] $Dataset completed." -ForegroundColor Green
                    $downloaded = $true
                }
            } catch {
                Write-Warning "[kaggle CLI] failed: $($_.Exception.Message)"
            }
        }
        if (-not $downloaded) {
            $downloaded = Invoke-WithRetry {
                Invoke-PythonDownload -Source $kaggleSource -DestDir $OutDir -Label "Kaggle: $Dataset"
            } -attempts $MaxRetries
        }
        if (-not $downloaded -and $haveCurl) {
            $downloaded = Invoke-WithRetry {
                Invoke-CurlDownload -Source $kaggleUrl -DestDir $OutDir -Label "Kaggle: $Dataset"
            } -attempts $MaxRetries
        }
        if (-not $downloaded -and $haveWget) {
            $downloaded = Invoke-WithRetry {
                Invoke-WgetDownload -Source $kaggleUrl -DestDir $OutDir -Label "Kaggle: $Dataset"
            } -attempts $MaxRetries
        }

        if (-not $downloaded) {
            Write-Error "All download methods failed for Kaggle dataset: $Dataset"
        }
    }
    elseif ($Url) {
        $downloaded = $false

        if ($haveAria2) {
            $downloaded = Invoke-WithRetry {
                Invoke-Aria2Download -Source $Url -DestDir $OutDir -Label "URL: $Url"
            } -attempts $MaxRetries
        }
        if (-not $downloaded -and $haveCurl) {
            $downloaded = Invoke-WithRetry {
                Invoke-CurlDownload -Source $Url -DestDir $OutDir -Label "URL: $Url"
            } -attempts $MaxRetries
        }
        if (-not $downloaded -and $haveWget) {
            $downloaded = Invoke-WithRetry {
                Invoke-WgetDownload -Source $Url -DestDir $OutDir -Label "URL: $Url"
            } -attempts $MaxRetries
        }
        if (-not $downloaded) {
            $downloaded = Invoke-WithRetry {
                Invoke-PythonDownload -Source $Url -DestDir $OutDir -Label "URL: $Url"
            } -attempts $MaxRetries
        }

        if (-not $downloaded) {
            Write-Error "All download methods failed for URL: $Url"
        }
    }
    else {
        Write-Error "Specify either -Dataset (Kaggle) or -Url (direct download)."
    }
} else {
    Write-Host "Output directory '$OutDir' already contains files. Use -Force to re-download." -ForegroundColor Green
}

#------------------------------------------------------------------------------
# Report what we have
#------------------------------------------------------------------------------
Write-Host ""
Write-Host "Downloaded files:" -ForegroundColor Gray
$wavs = Get-ChildItem $OutDir -Include *.wav -Recurse -ErrorAction SilentlyContinue
if ($wavs) {
    Write-Host "  WAV files: $($wavs.Count)" -ForegroundColor Gray
    $wavs | Select-Object -First 5 | ForEach-Object { Write-Host "    $($_.Name)" -ForegroundColor Gray }
    if ($wavs.Count -gt 5) { Write-Host "    ... and $($wavs.Count - 5) more" -ForegroundColor Gray }
} else {
    Write-Host "  (no .wav files found - check archive contents)" -ForegroundColor Yellow
}

$zips = Get-ChildItem $OutDir -Include *.zip -ErrorAction SilentlyContinue
if ($zips) {
    Write-Host "  ZIP archives: $($zips.Count)" -ForegroundColor Gray
}

Write-Host ""
Write-Host "Done. Use this directory with training:" -ForegroundColor Gray
Write-Host "  pwsh scripts/train_cpu.ps1 -DatasetDir '$OutDir'" -ForegroundColor Gray
