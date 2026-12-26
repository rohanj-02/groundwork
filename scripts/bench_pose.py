"""Time pose extraction on real clips: where the time goes, and frames per second end to end.

    uv run python scripts/bench_pose.py [--repeat 3] data/clips/arellano2015_s003.mov ...

"frames/s" is frames of video tracked per second of wall time for the whole of pose.extract: both passes,
decoding, and creating the pose models. "pass 2 frames/s" is the tracking pass alone. --workers 1 is the
original single-threaded extraction.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from gaitcoach.pipeline import DEFAULT_MODEL
from gaitcoach.pose import extract


def machine() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        chip = ""
    return f"{chip or platform.processor()} ({os.cpu_count()} cores), {platform.system()} {platform.release()}"


def load() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 0],
                    help="settings to compare, run alternately so machine load hits them alike; 0 means "
                         "pose.default_workers() (default: 1 0)")
    args = ap.parse_args()
    print(machine())
    print(f"load average before: {load()}")
    print("| clip | frames | workers | frames/s (median, min-max of runs) | pass 2 frames/s | pass 1 s | pass 2 s | total s |")
    print("|---|---|---|---|---|---|---|---|")
    for clip in args.clips:
        runs: dict[int, list] = {w: [] for w in args.workers}
        for _ in range(args.repeat):
            for w in args.workers:                      # alternate, so a busy moment hits every setting
                t: dict = {}
                extract(clip, DEFAULT_MODEL, timings=t, workers=w or None)
                runs[w].append(t)
        for w, rs in runs.items():
            med = {k: float(np.median([r[k] for r in rs])) for k in ("frames", "workers", "pass1_s", "pass2_s", "total_s")}
            fps = [r["frames"] / r["total_s"] for r in rs]
            print(f"| {clip.stem} | {int(med['frames'])} | {int(med['workers'])} | {np.median(fps):.1f} "
                  f"({min(fps):.1f}-{max(fps):.1f}) | {med['frames'] / med['pass2_s']:.1f} | {med['pass1_s']:.2f} "
                  f"| {med['pass2_s']:.2f} | {med['total_s']:.2f} |", flush=True)
    print(f"load average after: {load()}")

if __name__ == "__main__":
    main()
