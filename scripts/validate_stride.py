"""Check stride length against force-plate truth on the Fukuchi 2017 treadmill dataset.

Truth for a trial is belt speed times the median stride time between force-plate
contacts (a stride is two steps). The estimate goes through the same code as a
video: mocap joint centres projected to the sagittal plane, downsampled to a
video frame rate, optionally jittered, then `side.analyze_side`,
`verdict.resolve_speed` and `verdict.stride_length`.

Three ways a runner can use the tool:
  A  treadmill speed and height entered
  B  speed estimated from the video, height entered
  C  speed estimated from the video, height not entered (172 cm assumed)
Errors are relative: (estimate - truth) / truth, in metres, and for B also in leg lengths.

    uv run python scripts/validate_stride.py [--root data/fukuchi2017] [--cache data/cache/fukuchi_trials.pkl]
"""
from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from gaitcoach.fukuchi import SPEEDS, duplicate_trials, load_trial, subjects, to_pose
from gaitcoach.side import analyze_side
from gaitcoach.verdict import resolve_speed, stride_length

REPO = Path(__file__).resolve().parents[1]


def load_trials(root: Path, cache: Path):
    if cache.exists():
        trials = pickle.load(open(cache, "rb"))
    else:
        trials = [load_trial(root, s, sp) for s in subjects(root) for sp in SPEEDS
                  if (root / f"{s}run{sp}markers.txt").exists()]
        cache.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(trials, open(cache, "wb"))
    key = {v: k for k, v in SPEEDS.items()}
    dups = duplicate_trials(root)
    return [t for t in trials if (t.subject, key[t.speed_ms]) not in dups]


def heights_cm(root: Path) -> dict[str, float]:
    """Subject -> standing height in cm, from the dataset's RBDSinfo.txt."""
    out = {}
    with open(root / "RBDSinfo.txt", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["FileName"].endswith("static.txt"):
                out[row["FileName"][:7]] = float(row["Height"])
    return out


def truth_stride_s(trial) -> float:
    """Median stride time from force-plate contacts: twice the median step time, skipping missed contacts."""
    dt = np.diff(trial.contacts_s)
    med = np.median(dt)
    dt = dt[(dt > 0.5 * med) & (dt < 1.5 * med)]
    return float(2 * np.median(dt))


def evaluate(trials, heights, fps, noise):
    rows = []
    for t in trials:
        truth_m = t.speed_ms * truth_stride_s(t)
        truth_ll = truth_m * 1000.0 / t.leg_mm
        a = analyze_side(to_pose(t, fps, noise_px=noise, seed=1))
        h = heights.get(t.subject)        # RBDSinfo.txt lists heights for only some runners
        est = {
            "A": stride_length(a.cadence_spm, resolve_speed(a, t.speed_ms, h)) if a.steps else None,
            "B": stride_length(a.cadence_spm, resolve_speed(a, None, h)) if a.steps and h else None,
            "C": stride_length(a.cadence_spm, resolve_speed(a, None, None)) if a.steps else None,
        }
        rows.append({m: (np.nan if e is None else e["stride_m"] / truth_m - 1) for m, e in est.items()}
                    | {"B_ll": np.nan if est["B"] is None else est["B"]["stride_ll"] / truth_ll - 1,
                       "truth_m": truth_m})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data/fukuchi2017")
    ap.add_argument("--cache", type=Path, default=REPO / "data/cache/fukuchi_trials.pkl")
    args = ap.parse_args()
    trials = load_trials(args.root, args.cache)
    heights = heights_cm(args.root)
    print(f"heights listed for {sum(t.subject in heights for t in trials)} of {len(trials)} trials (B needs one)")
    print(f"{len(trials)} trials from {len(set(t.subject for t in trials))} runners; "
          f"true stride {np.min([t.speed_ms * truth_stride_s(t) for t in trials]):.2f} to "
          f"{np.max([t.speed_ms * truth_stride_s(t) for t in trials]):.2f} m")
    print("| fps | jitter (mm) | measured | A: speed + height entered | B: speed from video, height entered "
          "| B in leg lengths | C: speed from video, height assumed |")
    print("|---|---|---|---|---|---|---|")
    for noise in (0.0, 10.0):
        for fps in (50, 30):
            rows = evaluate(trials, heights, fps, noise)
            ok = sum(np.isfinite(r["A"]) for r in rows)
            ok_b = sum(np.isfinite(r["B"]) for r in rows)

            def q(k):
                x = 100 * np.array([r[k] for r in rows])
                x = x[np.isfinite(x)]
                p50, p10, p90 = np.percentile(x, [50, 10, 90])
                return f"{p50:+.1f}% ({p10:+.1f} to {p90:+.1f}); \\|err\\| median {np.median(np.abs(x)):.1f}%"
            print(f"| {fps} | {noise:.0f} | {ok}/{len(rows)} (B: {ok_b}) | {q('A')} | {q('B')} | {q('B_ll')} | {q('C')} |")


if __name__ == "__main__":
    main()
