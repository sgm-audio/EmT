#!/usr/bin/env pwsh
#==============================================================================
# tmux_sessions.ps1 — Manage tmux sessions for EmT CPU training.
#
# Usage:
#   pwsh scripts/tmux_sessions.ps1 list
#   pwsh scripts/tmux_sessions.ps1 attach emt-train
#   pwsh scripts/tmux_sessions.ps1 kill emt-train
#   pwsh scripts/tmux_sessions.ps1 kill-all
#==============================================================================
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Action,  # list | attach | kill | kill-all

    [string]$Session = "emt-train"
)

$ErrorActionPreference = "Stop"

$haveTmux = (Get-Command tmux -ErrorAction SilentlyContinue) -ne $null
if (-not $haveTmux) {
    Write-Error "tmux not installed. Run: pwsh scripts/install_deps.ps1"
}

switch ($Action) {
    "list" {
        Write-Host "tmux sessions:" -ForegroundColor Cyan
        & tmux list-sessions 2>$null | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  (none)" -ForegroundColor Gray
        }
    }
    "attach" {
        Write-Host "Attaching to session '$Session' (Ctrl+B, D to detach)..." -ForegroundColor Green
        & tmux attach -t $Session
    }
    "kill" {
        Write-Host "Killing session '$Session' ..." -ForegroundColor Yellow
        & tmux kill-session -t $Session
        Write-Host "Killed." -ForegroundColor Green
    }
    "kill-all" {
        Write-Host "Killing all tmux sessions ..." -ForegroundColor Yellow
        & tmux kill-server
        Write-Host "All sessions killed." -ForegroundColor Green
    }
    default {
        Write-Error "Unknown action: $Action. Use: list | attach | kill | kill-all"
    }
}
