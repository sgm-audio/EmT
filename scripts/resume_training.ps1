#!/usr/bin/env pwsh
#==============================================================================
# resume_training.ps1 — Find the latest checkpoint and resume training.
#
# Usage:
#   pwsh scripts/resume_training.ps1 -OutputDir runs/cpu_run1 -UseTmux
#   pwsh scripts/resume_training.ps1 -Checkpoint runs/cpu_run1/checkpoint_000500.pt -Steps 200
#==============================================================================
[CmdletBinding()]
param(
    [string]$OutputDir = "runs/cpu_run1",
    [string]$Checkpoint,          # Specific checkpoint path; if omitted, latest is auto-detected
    [switch]$UseTmux,
    [string]$TmuxSession = "emt-train",
    [string]$Config = "training/configs/laptop_rtx4070.yaml",
    [int]$Steps = 200,
    [string]$Loss = "hybrid",
    [int]$BatchSize = 4,
    [int]$GradAccum = 2,
    [switch]$SmokeTest,
    [switch]$NoAmp,
    [switch]$Validate
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$REPO_ROOT = Split-Path -Parent $SCRIPT_DIR

function Resolve-RepoPath([string]$p) {
    if (-not [System.IO.Path]::IsPathRooted($p)) {
        return Join-Path $REPO_ROOT $p
    }
    return $p
}

$OutputDir = Resolve-RepoPath $OutputDir
$Config = Resolve-RepoPath $Config

#------------------------------------------------------------------------------
# Auto-detect latest checkpoint
#------------------------------------------------------------------------------
if (-not $Checkpoint) {
    $ckptPattern = Join-Path $OutputDir "checkpoint_*.pt"
    $checkpoints = Get-Item -Path $ckptPattern -ErrorAction SilentlyContinue | Sort-Object Name
    if ($checkpoints) {
        $Checkpoint = $checkpoints[-1].FullName
        Write-Host "Auto-detected latest checkpoint: $Checkpoint" -ForegroundColor Green
    } else {
        Write-Error "No checkpoints found in $OutputDir. Run a fresh training instead."
    }
} else {
    $Checkpoint = Resolve-RepoPath $Checkpoint
    if (-not (Test-Path $Checkpoint)) {
        Write-Error "Checkpoint not found: $Checkpoint"
    }
}

#------------------------------------------------------------------------------
# Delegate to train_cpu.ps1
#------------------------------------------------------------------------------
$trainArgs = @(
    "-DatasetDir", $null
    "-OutputDir", $OutputDir
    "-Config", $Config
    "-Steps", $Steps
    "-Loss", $Loss
    "-BatchSize", $BatchSize
    "-GradAccum", $GradAccum
    "-Resume", $Checkpoint
    "-Validate",:$Validate
)

if ($UseTmux) { $trainArgs += "-UseTmux" }
if ($SmokeTest) { $trainArgs += "-SmokeTest" }
if ($NoAmp) { $trainArgs += "-NoAmp" }

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Resuming EmT Training" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Checkpoint:   $Checkpoint" -ForegroundColor Gray
Write-Host "Output dir:   $OutputDir" -ForegroundColor Gray
Write-Host "Additional steps: $Steps" -ForegroundColor Gray
Write-Host ""

# Build the command string for train_cpu.ps1
$cmdParts = @(
    "scripts/train_cpu.ps1"
    "-OutputDir `"$OutputDir`""
    "-Config `"$Config`""
    "-Steps $Steps"
    "-Loss `"$Loss`""
    "-BatchSize $BatchSize"
    "-GradAccum $GradAccum"
    "-Resume `"$Checkpoint`""
)

if ($Validate) { $cmdParts += "-Validate" }
if ($UseTmux) { $cmdParts += "-UseTmux" }
if ($SmokeTest) { $cmdParts += "-SmokeTest" }
if ($NoAmp) { $cmdParts += "-NoAmp" }

$cmd = $cmdParts -join " "
Write-Host "Running: $cmd" -ForegroundColor Gray
Write-Host ""

& pwsh -NoProfile -File $cmd

if ($LASTEXITCODE -ne 0) {
    Write-Error "Resume training failed with exit code $LASTEXITCODE"
}
