"""Time pose extraction on real clips: where the time goes, and frames per second end to end.

    uv run python scripts/bench_pose.py [--repeat 3] data/clips/arellano2015_s003.mov ...

"frames/s" is frames of video tracked per second of wall time for the whole of pose.extract: both passes,
decoding, and creating the landmarkers. "pass 2 frames/s" is the per-frame tracking rate alone.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    print(machine())
    print("| clip | frames | frames/s (median of runs) | pass 2 frames/s | setup s | decode s | pass 1 s | pass 2 s | total s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for clip in args.clips:
        runs = []
        for _ in range(args.repeat):
            t: dict = {}
            extract(clip, DEFAULT_MODEL, timings=t)
            runs.append(t)
        med = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
        fps = [r["frames"] / r["total_s"] for r in runs]
        print(f"| {clip.stem} | {int(med['frames'])} | {np.median(fps):.1f} ({min(fps):.1f}-{max(fps):.1f}) "
              f"| {med['frames'] / med['pass2_s']:.1f} | {med['setup_s']:.2f} | {med['decode_s']:.2f} "
              f"| {med['pass1_s']:.2f} | {med['pass2_s']:.2f} | {med['total_s']:.2f} |", flush=True)


if __name__ == "__main__":
    main()
