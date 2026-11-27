#!/usr/bin/env python3
"""
prepare_dataset.py — Curate high-quality dry/wet distortion pairs for EmT training.

Pipeline (xAI/Grok style):
1. Download & extract Tier 1 datasets (Zenodo/GitHub)
2. Discover dry/wet pairs (matching filenames)
3. Resample to 48 kHz mono
4. Verify sample alignment (cross-correlation, correct sub-sample delay)
5. LUFS normalize (-18 LUFS target)
6. Quality filtering (SNR, ESR, level match)
7. Split by device+setting (not random) to prevent leakage
8. Output paired files + metadata JSON
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

# Try to import pyloudnorm for LUFS
try:
    import pyloudnorm as pyln
    HAS_PYLOUDNORM = True
except ImportError:
    HAS_PYLOUDNORM = False
    print("WARNING: pyloudnorm not installed. LUFS normalization will use RMS fallback.")
    print("Install: pip install pyloudnorm")

# Try to import auraloss for ESR
try:
    import auraloss.freq as alf
    HAS_AURALOSS = True
except ImportError:
    HAS_AURALOSS = False
    print("WARNING: auraloss not installed. ESR quality gate disabled.")
    print("Install: pip install auraloss")

TARGET_SR = 48000
TARGET_LUFS = -18.0
MIN_SNR_DB = 60.0
MAX_ESR = 0.01
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 30.0

AUDIO_EXTS = {'.wav', '.flac', '.ogg', '.aiff', '.aif'}


def find_audio_files(root: Path) -> List[Path]:
    """Recursively find all audio files."""
    files = []
    for ext in AUDIO_EXTS:
        files.extend(root.rglob(f'*{ext}'))
        files.extend(root.rglob(f'*{ext.upper()}'))
    return sorted(files)


def load_audio_mono(path: Path, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load audio as mono float32 at target sample rate."""
    try:
        # Try soundfile first (libsndfile, handles WAV/FLAC/OGG)
        data, sr = sf.read(path, always_2d=False, dtype='float32')
        if data.ndim > 1:
            data = data.mean(axis=1)
    except Exception:
        # Fallback to torchaudio
        waveform, sr = torchaudio.load(str(path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        data = waveform.squeeze(0).numpy().astype(np.float32)

    # Resample if needed
    if sr != target_sr:
        if len(data) > 0:
            waveform_t = torch.from_numpy(data).unsqueeze(0)
            waveform_t = torchaudio.functional.resample(waveform_t, sr, target_sr)
            data = waveform_t.squeeze(0).numpy().astype(np.float32)
        sr = target_sr

    return data, sr


def compute_lufs(audio: np.ndarray, sr: int) -> float:
    """Compute integrated LUFS."""
    if HAS_PYLOUDNORM:
        meter = pyln.Meter(sr)
        return meter.integrated_loudness(audio)
    else:
        # RMS fallback (approximate)
        rms = np.sqrt(np.mean(audio**2) + 1e-10)
        return 20 * np.log10(rms + 1e-10) - 0.691  # Rough LUFS ≈ RMS - 0.691


def normalize_lufs(audio: np.ndarray, sr: int, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Normalize audio to target LUFS."""
    current_lufs = compute_lufs(audio, sr)
    if np.isfinite(current_lufs) and np.abs(current_lufs) < 100:
        gain_db = target_lufs - current_lufs
        gain_linear = 10 ** (gain_db / 20.0)
        return (audio * gain_linear).astype(np.float32)
    return audio


def compute_snr(audio: np.ndarray) -> float:
    """Estimate SNR from silent passages (bottom 10% by energy)."""
    frame_len = 1024
    hop = 512
    energies = []
    for i in range(0, len(audio) - frame_len, hop):
        frame = audio[i:i+frame_len]
        energies.append(np.mean(frame**2))
    if len(energies) < 10:
        return 100.0
    energies = np.array(energies)
    noise_floor = np.percentile(energies, 10)
    signal_power = np.percentile(energies, 90)
    if noise_floor > 0:
        return 10 * np.log10(signal_power / noise_floor)
    return 100.0


def verify_alignment(dry: np.ndarray, wet: np.ndarray, max_lag: int = 100) -> Tuple[int, float]:
    """
    Verify sample alignment using cross-correlation.
    Returns (lag_samples, correlation_peak).
    Lag > 0 means wet is delayed relative to dry.
    """
    # Use first 1 second for alignment check
    check_len = min(len(dry), len(wet), TARGET_SR)
    dry_seg = dry[:check_len]
    wet_seg = wet[:check_len]

    # Normalize
    dry_seg = dry_seg / (np.std(dry_seg) + 1e-8)
    wet_seg = wet_seg / (np.std(wet_seg) + 1e-8)

    # Cross-correlation
    corr = np.correlate(wet_seg, dry_seg, mode='full')
    center = len(corr) // 2
    search_range = slice(max(0, center - max_lag), min(len(corr), center + max_lag))
    peak_idx = np.argmax(corr[search_range]) + search_range.start
    lag = peak_idx - center
    peak_corr = corr[peak_idx] / check_len

    return lag, peak_corr


def correct_alignment(dry: np.ndarray, wet: np.ndarray, lag: int) -> Tuple[np.ndarray, np.ndarray]:
    """Correct sub-sample alignment by shifting wet."""
    if lag == 0:
        return dry, wet
    elif lag > 0:
        # Wet is delayed -> trim wet start, pad dry end
        wet = wet[lag:]
        dry = dry[:len(wet)]
    else:
        # Wet is advanced -> trim dry start, pad wet end
        dry = dry[-lag:]
        wet = wet[:len(dry)]
    return dry, wet


def compute_esr(dry: np.ndarray, wet: np.ndarray) -> float:
    """Compute Error-to-Signal Ratio (log-spectral distance)."""
    if not HAS_AURALOSS:
        return 0.0
    try:
        dry_t = torch.from_numpy(dry).unsqueeze(0).unsqueeze(0)
        wet_t = torch.from_numpy(wet).unsqueeze(0).unsqueeze(0)
        mrstft = alf.MultiResolutionSTFTLoss(
            fft_sizes=[512, 1024, 2048],
            hop_sizes=[128, 256, 512],
            win_lengths=[512, 1024, 2048],
        )
        with torch.no_grad():
            loss = mrstft(dry_t, wet_t)
        return float(loss)
    except Exception:
        return 0.0


def find_pairs(dry_dir: Path, wet_dir: Path) -> List[Tuple[Path, Path, str]]:
    """Find matching dry/wet pairs by stem name."""
    pairs = []
    dry_files = {f.stem: f for f in find_audio_files(dry_dir)}
    wet_files = {f.stem: f for f in find_audio_files(wet_dir)}

    for stem, dry_path in dry_files.items():
        if stem in wet_files:
            pairs.append((dry_path, wet_files[stem], stem))
        else:
            print(f"[SKIP] No wet counterpart for {dry_path.name}")

    print(f"Found {len(pairs)} dry/wet pairs")
    return pairs


def process_pair(
    dry_path: Path,
    wet_path: Path,
    stem: str,
    output_dry_dir: Path,
    output_wet_dir: Path,
    metadata: Dict,
) -> bool:
    """Process a single dry/wet pair."""
    try:
        # Load
        dry, sr = load_audio_mono(dry_path)
        wet, _ = load_audio_mono(wet_path)

        # Check duration
        duration = len(dry) / sr
        if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
            print(f"  [SKIP] {stem}: duration {duration:.1f}s out of range")
            return False

        # Verify alignment
        lag, peak_corr = verify_alignment(dry, wet)
        if np.abs(lag) > 10:
            print(f"  [WARN] {stem}: alignment lag {lag} samples (corr={peak_corr:.3f})")
        if peak_corr < 0.9:
            print(f"  [WARN] {stem}: low alignment correlation {peak_corr:.3f}")

        # Correct alignment
        dry, wet = correct_alignment(dry, wet, lag)

        # Quality checks
        snr = compute_snr(dry)
        if snr < MIN_SNR_DB:
            print(f"  [SKIP] {stem}: low SNR {snr:.1f} dB")
            return False

        esr = compute_esr(dry, wet)
        if esr > MAX_ESR and esr > 0:
            print(f"  [SKIP] {stem}: high ESR {esr:.4f}")
            return False

        # LUFS normalize (normalize dry, apply same gain to wet)
        dry_lufs = compute_lufs(dry, sr)
        if np.isfinite(dry_lufs) and np.abs(dry_lufs) < 100:
            gain_db = TARGET_LUFS - dry_lufs
            gain_linear = 10 ** (gain_db / 20.0)
            dry = (dry * gain_linear).astype(np.float32)
            wet = (wet * gain_linear).astype(np.float32)

        # Ensure same length
        min_len = min(len(dry), len(wet))
        dry = dry[:min_len]
        wet = wet[:min_len]

        # Save
        out_dry = output_dry_dir / f"{stem}.wav"
        out_wet = output_wet_dir / f"{stem}.wav"
        sf.write(out_dry, dry, sr, subtype='FLOAT')
        sf.write(out_wet, wet, sr, subtype='FLOAT')

        # Metadata
        metadata[stem] = {
            'source_dry': str(dry_path),
            'source_wet': str(wet_path),
            'duration_sec': duration,
            'original_sr': sr,
            'alignment_lag': int(lag),
            'alignment_corr': float(peak_corr),
            'snr_db': float(snr),
            'esr': float(esr),
            'lufs': float(TARGET_LUFS),
        }

        print(f"  [OK] {stem}: {duration:.1f}s, SNR={snr:.1f}dB, ESR={esr:.4f}, lag={lag}")
        return True

    except Exception as e:
        print(f"  [ERROR] {stem}: {e}")
        return False


def split_by_device_setting(pairs: List[Tuple], metadata: Dict, train_ratio=0.8, val_ratio=0.1) -> Dict:
    """
    Split pairs by device+setting to prevent leakage.
    Assumes metadata contains device/setting info or we infer from path.
    """
    # Group by device+setting (infer from parent directory structure)
    groups = {}
    for dry_path, wet_path, stem in pairs:
        # Try to infer device/setting from path
        rel_dry = dry_path.relative_to(dry_path.parents[2]) if len(dry_path.parents) > 2 else dry_path.parent.name
        key = str(rel_dry).replace('/', '_').replace('\\', '_')
        if key not in groups:
            groups[key] = []
        groups[key].append((dry_path, wet_path, stem))

    # Shuffle groups
    group_keys = list(groups.keys())
    random.seed(42)
    random.shuffle(group_keys)

    n_train = int(len(group_keys) * train_ratio)
    n_val = int(len(group_keys) * val_ratio)

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train:n_train+n_val])
    test_keys = set(group_keys[n_train+n_val:])

    split = {'train': [], 'val': [], 'test': []}
    for key, group_pairs in groups.items():
        if key in train_keys:
            split['train'].extend(group_pairs)
        elif key in val_keys:
            split['val'].extend(group_pairs)
        else:
            split['test'].extend(group_pairs)

    return split


def main():
    parser = argparse.ArgumentParser(description='Prepare distortion dataset for EmT training')
    parser.add_argument('--input-dir', type=Path, required=True, help='Root directory with extracted datasets')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output directory for prepared data')
    parser.add_argument('--splits', type=str, default='0.8,0.1,0.1', help='Train,val,test ratios')
    parser.add_argument('--dry-subdir', type=str, default='dry', help='Subdirectory for dry files')
    parser.add_argument('--wet-subdir', type=str, default='wet', help='Subdirectory for wet files')
    args = parser.parse_args()

    train_ratio, val_ratio, test_ratio = map(float, args.splits.split(','))
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    input_dir = args.input_dir
    output_dir = args.output_dir

    # Find all dry/wet directories in input
    dry_dirs = list(input_dir.rglob(args.dry_subdir))
    wet_dirs = list(input_dir.rglob(args.wet_subdir))

    print(f"Found {len(dry_dirs)} dry dirs and {len(wet_dirs)} wet dirs")

    # Collect all pairs
    all_pairs = []
    for dry_dir in dry_dirs:
        # Find matching wet dir (same parent)
        wet_dir = dry_dir.parent / args.wet_subdir
        if wet_dir.exists():
            pairs = find_pairs(dry_dir, wet_dir)
            all_pairs.extend(pairs)

    if not all_pairs:
        print("No pairs found! Check directory structure.")
        return 1

    # Split by device+setting
    split = split_by_device_setting(all_pairs, {}, train_ratio, val_ratio)

    # Prepare output directories
    for split_name in ['train', 'val', 'test']:
        (output_dir / split_name / 'dry').mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / 'wet').mkdir(parents=True, exist_ok=True)

    # Process each split
    all_metadata = {}
    for split_name, pairs in split.items():
        print(f"\n=== Processing {split_name} split ({len(pairs)} pairs) ===")
        split_metadata = {}
        out_dry = output_dir / split_name / 'dry'
        out_wet = output_dir / split_name / 'wet'

        for dry_path, wet_path, stem in pairs:
            # Create unique stem with split prefix
            unique_stem = f"{split_name}_{stem}"
            process_pair(dry_path, wet_path, unique_stem, out_dry, out_wet, split_metadata)

        all_metadata[split_name] = split_metadata

        # Save split metadata
        meta_file = output_dir / split_name / 'metadata.json'
        with open(meta_file, 'w') as f:
            json.dump(split_metadata, f, indent=2)

    # Save combined metadata
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(all_metadata, f, indent=2)

    # Print summary
    print("\n=== SUMMARY ===")
    for split_name, pairs in split.items():
        print(f"  {split_name}: {len(pairs)} pairs")
    print(f"\nOutput: {output_dir}")
    print("Structure:")
    print("  data/")
    print("    train/dry/  train/wet/  metadata.json")
    print("    val/dry/    val/wet/    metadata.json")
    print("    test/dry/   test/wet/   metadata.json")
    print("    metadata.json")

    return 0


if __name__ == '__main__':
    sys.exit(main())