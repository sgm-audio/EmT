# EmT — Local CPU Training Quickstart (Ryzen AI 7 350 / Radeon 860M)

Train the Mamba-3 plugin model entirely on your local CPU, with tmux session
persistence, checkpoint resume, and automatic dependency installation.

## 1. Install dependencies (one-time)

```pwsh
pwsh -ExecutionPolicy Bypass -File scripts/install_deps.ps1
```

This installs:
- Python venv (`.venv-train`) with torch CPU, numpy, pyyaml, tqdm, kaggle, six
- `aria2c` (multi-source downloader) via chocolatey/winget
- `tmux` (terminal multiplexer for persistent training sessions)

Re-open PowerShell after installing so `tmux` and `aria2c` are on PATH.

## 2. Download training data

Choose one:

### Option A — Kaggle public dataset (recommended)

```pwsh
# Requires KAGGLE_API_TOKEN or kaggle auth login first
pwsh scripts/download_data.ps1 `
  -Dataset sapanmankad/gujarati-spoken-digits-dataset `
  -OutDir data/kaggle_dl
```

### Option B — Direct URL

```pwsh
pwsh scripts/download_data.ps1 `
  -Url https://example.com/your-audio.zip `
  -OutDir data/my_audio
```

The downloader tries `aria2c` first (segmented, resume-capable), then falls
back to the kaggle CLI, Python `requests`, `curl`, and `wget` in that order.

## 3. Start training

### In tmux (recommended — session survives disconnect)

```pwsh
pwsh scripts/train_cpu.ps1 -UseTmux `
  -DatasetDir data/kaggle_dl `
  -Steps 500 `
  -OutputDir runs/cpu_run1
```

Attach to watch:
```pwsh
tmux attach -t emt-train
# Detach: Ctrl+B, then D
```

### Foreground (no tmux)

```pwsh
pwsh scripts/train_cpu.ps1 `
  -DatasetDir data/kaggle_dl `
  -Steps 100 `
  -OutputDir runs/cpu_run1
```

### Smoke test (synthetic data, no dataset needed)

```pwsh
pwsh scripts/train_cpu.ps1 -SmokeTest -Steps 10
```

## 4. Resume after interruption

If training is stopped (Ctrl+C, crash, reboot), resume from the latest
checkpoint:

```pwsh
# Auto-detect latest checkpoint
pwsh scripts/resume_training.ps1 `
  -OutputDir runs/cpu_run1 `
  -UseTmux `
  -Steps 300
```

Or specify a checkpoint:

```pwsh
pwsh scripts/resume_training.ps1 `
  -Checkpoint runs/cpu_run1/checkpoint_000250.pt `
  -Steps 200
```

## 5. Manage tmux sessions

```pwsh
pwsh scripts/tmux_sessions.ps1 list        # list active sessions
pwsh scripts/tmux_sessions.ps1 attach emt-train
pwsh scripts/tmux_sessions.ps1 kill emt-train
pwsh scripts/tmux_sessions.ps1 kill-all    # kill everything
```

## 6. After training completes

The run exports:
- `runs/cpu_run1/plugin_weights.bin` — plugin weight file
- `runs/cpu_run1/config.h` — matching C++ compile-time limits
- `runs/cpu_run1/final.pt` — full PyTorch checkpoint

Install into the plugin:

```pwsh
Copy-Item runs/cpu_run1/config.h src/config.h -Force
Copy-Item runs/cpu_run1/plugin_weights.bin models/trained_model.bin -Force
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
```

Validate the export:
```pwsh
.venv-train\Scripts\python.exe scripts/validate_export.py models/trained_model.bin
```

## 7. Bash (Git Bash / MSYS2 / WSL) alternative

```bash
chmod +x scripts/train_cpu.sh
./scripts/train_cpu.sh --use-tmux --dataset-dir data/kaggle_dl --steps 500
```

## Expected speed

On the Ryzen AI 7 350 (8C/16T), the `laptop_rtx4070` config trains at roughly
10–20 seconds per step on CPU with synthetic data, and ~20 s/step on real WAV
data. The model (2,262 params, ds16/dm1/di64/nh2, 3 layers) fits the real-time
budget at ~19% of one core at 48 kHz.

## Troubleshooting

- **`tmux` not found**: Run `scripts/install_deps.ps1`, then re-open PowerShell.
- **`aria2c` not found**: Same — install deps first. Downloads fall back to
  kaggle CLI / Python / curl / wget automatically.
- **Kaggle auth required**: Run `kaggle auth login` or set `KAGGLE_API_TOKEN`.
- **Out of memory**: Reduce `--batch-size` or `--seq-len`.
- **NaN/Inf loss**: Use `--no-amp` to disable mixed precision (CPU doesn't
  benefit from AMP anyway).
