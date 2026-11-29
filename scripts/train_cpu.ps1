#!/usr/bin/env pwsh
#==============================================================================
# train_cpu.ps1 -- Train the EmT Mamba-3 plugin model on CPU with tmux support,
# checkpoint resume, and graceful fallbacks.
#
# Runs training/train.py on CPU in a tmux session (or foreground). Supports
# resuming from a checkpoint with --resume, and falls back gracefully if
# tmux or other tools are unavailable.
#
# Usage:
#   # New training run in tmux (recommended)
#   pwsh scripts/train_cpu.ps1 -UseTmux -DatasetDir data/kaggle_dl -Steps 500
#
#   # Foreground training (no tmux)
#   pwsh scripts/train_cpu.ps1 -DatasetDir data/kaggle_dl -Steps 100
#
#   # Resume from a checkpoint
#   pwsh scripts/train_cpu.ps1 -UseTmux -Resume runs/cpu_run1/checkpoint_000100.pt
#
#   # Smoke test (synthetic data, no dataset needed)
#   pwsh scripts/train_cpu.ps1 -SmokeTest -Steps 10
#==============================================================================
[CmdletBinding()]
param(
    [switch]$UseTmux,
    [string]$TmuxSession = "emt-train",
    [string]$DatasetDir,
    [string]$OutputDir = "runs/cpu_run1",
    [string]$Config = "training/configs/laptop_rtx4070.yaml",
    [int]$Steps = 100,
    [string]$Loss = "hybrid",
    [int]$BatchSize = 4,
    [int]$GradAccum = 2,
    [double]$Lr = 1.0e-3,
    [int]$SeqLen = 2048,
    [switch]$SmokeTest,
    [switch]$NoAmp,
    [string]$Resume,            # Path to checkpoint .pt to resume from
    [switch]$Validate           # Run validate_export.py after training
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$REPO_ROOT = Split-Path -Parent $SCRIPT_DIR

#------------------------------------------------------------------------------
# Resolve paths
#------------------------------------------------------------------------------
function Resolve-RepoPath([string]$p) {
    if (-not [System.IO.Path]::IsPathRooted($p)) {
        return Join-Path $REPO_ROOT $p
    }
    return $p
}

$Config = Resolve-RepoPath $Config
$OutputDir = Resolve-RepoPath $OutputDir
if ($DatasetDir) { $DatasetDir = Resolve-RepoPath $DatasetDir }
if ($Resume) { $Resume = Resolve-RepoPath $Resume }

#------------------------------------------------------------------------------
# Detect Python
#------------------------------------------------------------------------------
$venvPython = Join-Path $REPO_ROOT ".venv-train\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $venvPython = "python"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " EmT Local CPU Training" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Python:       $venvPython" -ForegroundColor Gray
Write-Host "Config:       $Config" -ForegroundColor Gray
Write-Host "Output dir:   $OutputDir" -ForegroundColor Gray
Write-Host "Steps:        $Steps" -ForegroundColor Gray
Write-Host "Loss:         $Loss" -ForegroundColor Gray
Write-Host "Batch size:   $BatchSize" -ForegroundColor Gray
Write-Host "Grad accum:   $GradAccum" -ForegroundColor Gray
Write-Host "Seq len:      $SeqLen" -ForegroundColor Gray
Write-Host "Use tmux:     $UseTmux" -ForegroundColor Gray
Write-Host "Smoke test:   $SmokeTest" -ForegroundColor Gray
Write-Host "Resume:       $Resume" -ForegroundColor Gray
Write-Host "Validate:     $Validate" -ForegroundColor Gray
Write-Host ""

#------------------------------------------------------------------------------
# tmux detection
#------------------------------------------------------------------------------
$haveTmux = (Get-Command tmux -ErrorAction SilentlyContinue) -ne $null
if ($UseTmux -and -not $haveTmux) {
    Write-Warning "tmux requested but not installed. Run scripts/install_deps.ps1 to install it."
    Write-Host "Falling back to foreground training..." -ForegroundColor Yellow
    $UseTmux = $false
}

#------------------------------------------------------------------------------
# Build training command
#------------------------------------------------------------------------------
$trainScript = Join-Path $REPO_ROOT "training\train.py"
$trainArgs = @(
    $trainScript
    "--config", $Config
    "--device", "cpu"
    "--output-dir", $OutputDir
    "--loss", $Loss
    "--batch-size", $BatchSize
    "--grad-accum", $GradAccum
    "--steps", $Steps
)

if ($DatasetDir) {
    $trainArgs += @("--dataset-dir", $DatasetDir)
}
if ($SmokeTest) {
    $trainArgs += @("--smoke-test")
}
if ($NoAmp) {
    $trainArgs += @("--no-amp")
}
if ($Resume) {
    $trainArgs += @("--resume", $Resume)
}
if ($Validate) {
    $trainArgs += @("--validate")
}

# Override seq_len and lr via config if explicitly provided
if ($PSBoundParameters.ContainsKey("Lr")) {
    $trainArgs += @("--lr", $Lr)
}
if ($PSBoundParameters.ContainsKey("SeqLen")) {
    $trainArgs += @("--seq-len", $SeqLen)
}

$quotedArgs = ($trainArgs | ForEach-Object {
    $s = [string]$_
    if ($s -match '\s') { "`"$s`"" } else { $s }
}) -join " "
$trainCmd = "& `"$venvPython`" $quotedArgs"

Write-Host "Training command:" -ForegroundColor Gray
Write-Host "  $trainCmd" -ForegroundColor Gray
Write-Host ""

#------------------------------------------------------------------------------
# Run in tmux
#------------------------------------------------------------------------------
function Run-InTmux {
    param([string]$Session, [string]$Command)

    Write-Host "Starting tmux session '$Session' ..." -ForegroundColor Yellow

    # Kill existing session if it exists
    & tmux kill-session -t $Session 2>$null | Out-Null

    # Create new detached session
    & tmux new-session -d -s $Session

    # Send the command
    & tmux send-keys -t $Session "cd '$REPO_ROOT'" Enter
    & tmux send-keys -t $Session $Command Enter

    Write-Host "tmux session '$Session' started in detached mode." -ForegroundColor Green
    Write-Host ""
    Write-Host "Attach to watch progress:" -ForegroundColor Gray
    Write-Host "  tmux attach -t $Session" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Detach (keep running):  Ctrl+B, then D" -ForegroundColor Gray
    Write-Host "Kill session:           tmux kill-session -t $Session" -ForegroundColor Gray
    Write-Host ""

    return $true
}

#------------------------------------------------------------------------------
# Run in foreground
#------------------------------------------------------------------------------
function Run-Foreground {
    param([string]$PythonExe, [string[]]$TrainArgs)

    Write-Host "Running in foreground (Ctrl+C to stop)..." -ForegroundColor Yellow
    Write-Host ""

    Push-Location $REPO_ROOT
    try {
        & $PythonExe @TrainArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Training failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

#------------------------------------------------------------------------------
# Main
#------------------------------------------------------------------------------
if ($UseTmux) {
    Run-InTmux -Session $TmuxSession -Command $trainCmd
} else {
    Run-Foreground -PythonExe $venvPython -TrainArgs $trainArgs
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Training command dispatched." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan

if ($UseTmux) {
    Write-Host ""
    Write-Host "To check progress later:" -ForegroundColor Gray
    Write-Host "  tmux attach -t $TmuxSession" -ForegroundColor Gray
    Write-Host ""
    Write-Host "To resume after interruption:" -ForegroundColor Gray
    Write-Host "  pwsh scripts/train_cpu.ps1 -UseTmux -Resume $OutputDir\checkpoint_*.pt" -ForegroundColor Gray
}
