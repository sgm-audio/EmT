#!/usr/bin/env python3
"""
Kaggle kernel script for training the EmT Mamba-3 plugin model on GPU.

Runs on Kaggle with T4 GPU. Clones the EmT repo, installs dependencies,
downloads a public audio dataset, trains the model, and exports
plugin_weights.bin + config.h to /kaggle/working/ for download.
"""

import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "EmT"
DATA = WORK / "data"
OUTPUT = WORK / "runs"

print("=== EmT Kaggle Training Kernel ===")
print(f"Working dir: {WORK}")

# ---------------------------------------------------------------------------
# 1. Install dependencies (PyTorch with CUDA for Kaggle T4 GPU)
# ---------------------------------------------------------------------------
print("\n[1/6] Installing dependencies...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet",
     "torch", "torchvision", "torchaudio",
     "numpy", "pyyaml", "tqdm"],
    check=True,
)

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---------------------------------------------------------------------------
# 2. Clone the EmT repo
# ---------------------------------------------------------------------------
print("\n[2/6] Cloning EmT repo...")
if REPO.exists():
    subprocess.run(["rm", "-rf", str(REPO)], check=True)
subprocess.run(
    ["git", "clone", "https://github.com/sgm-audio/EmT.git", str(REPO)],
    check=True,
)
os.chdir(str(REPO))

# ---------------------------------------------------------------------------
# 3. Download a public audio dataset from Kaggle
# ---------------------------------------------------------------------------
print("\n[3/6] Downloading audio dataset from Kaggle...")
DATA.mkdir(parents=True, exist_ok=True)
subprocess.run(
    ["kaggle", "datasets", "download",
     "-d", "sapanmankad/gujarati-spoken-digits-dataset",
     "-p", str(DATA), "--unzip", "--quiet"],
    check=True,
)
wavs = list(DATA.rglob("*.wav"))
print(f"Found {len(wavs)} WAV files")

# ---------------------------------------------------------------------------
# 4. Train the model on GPU
# ---------------------------------------------------------------------------
print("\n[4/6] Training Mamba-3 model on GPU...")
train_cmd = [
    sys.executable, "training/train.py",
    "--config", "training/configs/laptop_rtx4070.yaml",
    "--device", "cuda",
    "--dataset-dir", str(DATA),
    "--output-dir", str(OUTPUT / "kaggle_run1"),
    "--loss", "hybrid",
    "--batch-size", "4",
    "--grad-accum", "2",
]
print(f"Running: {' '.join(train_cmd)}")
subprocess.run(train_cmd, check=True)

# ---------------------------------------------------------------------------
# 5. Validate the export
# ---------------------------------------------------------------------------
print("\n[5/6] Validating exported weights...")
validate_cmd = [
    sys.executable, "scripts/validate_export.py",
    str(OUTPUT / "kaggle_run1" / "plugin_weights.bin"),
]
subprocess.run(validate_cmd, check=True)

# ---------------------------------------------------------------------------
# 6. Summarize artifacts
# ---------------------------------------------------------------------------
print("\n[6/6] Training complete. Artifacts:")
bin_path = OUTPUT / "kaggle_run1" / "plugin_weights.bin"
cfg_path = OUTPUT / "kaggle_run1" / "config.h"
ckpt_path = OUTPUT / "kaggle_run1" / "final.pt"
for p in [bin_path, cfg_path, ckpt_path]:
    if p.exists():
        print(f"  {p} ({p.stat().st_size} bytes)")
    else:
        print(f"  {p} MISSING")

print("\n=== Done. Download plugin_weights.bin and config.h from /kaggle/working/ ===")