#!/usr/bin/env python3
"""
Active monitor for the EmT Kaggle training kernel.

Polls the Kaggle API every 30 seconds. When the kernel completes, downloads
all output artifacts immediately so we never lose data again.
"""

import os
import sys
import time
import shutil
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KAGGLE_KERNEL = "scottmills306/emt-mamba-3-plugin-training"
LOCAL_OUTPUT = Path("kaggle_output")
POLL_INTERVAL = 30  # seconds
MAX_POLLS = 240  # ~2 hours max monitoring

def main():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        print("ERROR: KAGGLE_API_TOKEN environment variable not set")
        sys.exit(1)

    api = KaggleApi()
    api.authenticate()
    print(f"Authenticated with Kaggle")
    print(f"Monitoring kernel: {KAGGLE_KERNEL}")
    print(f"Output will be saved to: {LOCAL_OUTPUT.absolute()}")
    print(f"Poll interval: {POLL_INTERVAL}s, max polls: {MAX_POLLS}")

    LOCAL_OUTPUT.mkdir(parents=True, exist_ok=True)

    for poll in range(1, MAX_POLLS + 1):
        try:
            status = api.kernels_status(kernel=KAGGLE_KERNEL)
        except Exception as e:
            print(f"Poll {poll}: Error getting status: {e}")
            time.sleep(POLL_INTERVAL)
            continue

        status_str = str(status.status)
        failure = status.failureMessage or ""

        print(f"Poll {poll:3d}: status={status_str}" + (f" | failure={failure}" if failure else ""))

        # Extract just the status name from the enum string (e.g. "KernelWorkerStatus.RUNNING" -> "RUNNING")
        status_name = status_str.split(".")[-1] if "." in status_str else status_str

        if status_name not in ("RUNNING", "PENDING", "QUEUED"):
            # Terminal state
            if status_name == "COMPLETE":
                print("\n*** KERNEL COMPLETE! Downloading artifacts... ***")
                try:
                    files, _ = api.kernels_output(
                        kernel=KAGGLE_KERNEL,
                        path=str(LOCAL_OUTPUT),
                        force=True,
                        quiet=False,
                    )
                    print(f"\nDownloaded {len(files)} files:")
                    for f in files:
                        fpath = LOCAL_OUTPUT / f
                        if fpath.exists():
                            print(f"  {f} ({fpath.stat().st_size} bytes)")
                        else:
                            print(f"  {f} (not found on disk)")
                    print("\n*** Artifacts saved successfully! ***")
                    print(f"Next steps:")
                    print(f"  cp {LOCAL_OUTPUT}/plugin_weights.bin models/trained_model.bin")
                    print(f"  cp {LOCAL_OUTPUT}/config.h src/config.h")
                    print(f"  cmake --build build --config Release")
                    return 0
                except Exception as e:
                    print(f"ERROR downloading artifacts: {e}")
                    return 1
            else:
                print(f"\n*** KERNEL ENDED WITH STATUS: {status_str} ***")
                if failure:
                    print(f"Failure message: {failure}")
                return 1

        time.sleep(POLL_INTERVAL)

    print(f"\n*** MAX POLLS ({MAX_POLLS}) REACHED - kernel still running ***")
    print("Continue monitoring manually or increase MAX_POLLS")
    return 2

if __name__ == "__main__":
    sys.exit(main())