#!/usr/bin/env bash
#==============================================================================
# train_cpu.sh — Train the EmT Mamba-3 plugin model on CPU with tmux support,
# checkpoint resume, and graceful fallbacks.
#
# Bash wrapper for Git Bash / MSYS2 / WSL users. Delegates to the PowerShell
# script for the heavy lifting.
#
# Usage:
#   ./scripts/train_cpu.sh --use-tmux --dataset-dir data/kaggle_dl --steps 500
#   ./scripts/train_cpu.sh --resume runs/cpu_run1/checkpoint_000100.pt
#==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Detect pwsh
if ! command -v pwsh &>/dev/null; then
    echo "ERROR: pwsh (PowerShell) not found. Install PowerShell or use scripts/train_cpu.ps1 directly." >&2
    exit 1
fi

USE_TMUX=0
DATASET_DIR=""
OUTPUT_DIR="runs/cpu_run1"
CONFIG="training/configs/laptop_rtx4070.yaml"
STEPS=100
LOSS="hybrid"
BATCH_SIZE=4
GRAD_ACCUM=2
LR="1.0e-3"
SEQ_LEN=2048
SMOKE_TEST=0
NO_AMP=0
RESUME=""
VALIDATE=0
SAVE_EVERY=100
LOG_EVERY=10

while [[ $# -gt 0 ]]; do
    case "$1" in
        --use-tmux) USE_TMUX=1; shift ;;
        --tmux-session) TMUX_SESSION="$2"; shift 2 ;;
        --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --loss) LOSS="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --seq-len) SEQ_LEN="$2"; shift 2 ;;
        --save-every) SAVE_EVERY="$2"; shift 2 ;;
        --log-every) LOG_EVERY="$2"; shift 2 ;;
        --smoke-test) SMOKE_TEST=1; shift ;;
        --no-amp) NO_AMP=1; shift ;;
        --resume) RESUME="$2"; shift 2 ;;
        --validate) VALIDATE=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--use-tmux] [--dataset-dir DIR] [--steps N] [--resume CKPT] [--validate]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Convert relative paths to absolute (Windows-style for PowerShell)
to_win_path() {
    local p="$1"
    # If it looks like a Windows path already, return as-is
    if [[ "$p" =~ ^[a-zA-Z]:[/\\] ]]; then
        echo "$p"
        return
    fi
    # Convert /c/Users/... to C:\Users\...
    if [[ "$p" =~ ^/([a-zA-Z])/(.*) ]]; then
        local drive="${BASH_REMATCH[1]}"
        local rest="${BASH_REMATCH[2]}"
        echo "${drive^^}:\\${rest//\//\\}"
        return
    fi
    # Relative path — resolve from repo root
    local abs="$(cd "$REPO_ROOT" && readlink -f "$p" 2>/dev/null || echo "$p")"
    if [[ "$abs" =~ ^/([a-zA-Z])/(.*) ]]; then
        echo "${BASH_REMATCH[1]^^}:\\${BASH_REMATCH[2]//\//\\}"
    else
        echo "$abs"
    fi
}

ARGS=()
ARGS+=("-OutputDir" "$(to_win_path "$OUTPUT_DIR")")
ARGS+=("-Config" "$(to_win_path "$CONFIG")")
ARGS+=("-Steps" "$STEPS")
ARGS+=("-Loss" "$LOSS")
ARGS+=("-BatchSize" "$BATCH_SIZE")
ARGS+=("-GradAccum" "$GRAD_ACCUM")
ARGS+=("-SaveEvery" "$SAVE_EVERY")
ARGS+=("-LogEvery" "$LOG_EVERY")

if [[ $USE_TMUX -eq 1 ]]; then ARGS+=("-UseTmux"); fi
if [[ $SMOKE_TEST -eq 1 ]]; then ARGS+=("-SmokeTest"); fi
if [[ $NO_AMP -eq 1 ]]; then ARGS+=("-NoAmp"); fi
if [[ $VALIDATE -eq 1 ]]; then ARGS+=("-Validate"); fi
if [[ -n "$DATASET_DIR" ]]; then ARGS+=("-DatasetDir" "$(to_win_path "$DATASET_DIR")"); fi
if [[ -n "$RESUME" ]]; then ARGS+=("-Resume" "$(to_win_path "$RESUME")"); fi

echo "============================================================"
echo " EmT Local CPU Training (bash wrapper)"
echo "============================================================"
echo "Output dir:   $OUTPUT_DIR"
echo "Steps:        $STEPS"
echo "Loss:         $LOSS"
echo "Use tmux:     $USE_TMUX"
echo ""

pwsh -NoProfile -File "$REPO_ROOT/scripts/train_cpu.ps1" "${ARGS[@]}"
