"""Check `side.analyze_side` against force-plate truth on the Fukuchi 2017 dataset.

Mocap joint centres are projected to the sagittal plane, downsampled to video
frame rates, optionally jittered, and fed through the same code that handles
MediaPipe output. Reports contact-timing error, reach error and the ratio of the
recovered stance-foot speed to the true belt speed.

    python scripts/validate_side.py [--noise-mm 10] [--method velocity --alpha 0.65]
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from gaitcoach.fukuchi import SPEEDS, duplicate_trials, load_trial, subjects, to_pose, truth_landings
from gaitcoach.side import analyze_side

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data/fukuchi2017"
CACHE = REPO / "data/cache/fukuchi_trials.pkl"


def load_all():
    """Every Fukuchi running trial, minus the duplicated recordings (see fukuchi.duplicate_trials)."""
    if CACHE.exists():
        trials = pickle.load(open(CACHE, "rb"))
    else:
        trials = []
        for s in subjects(ROOT):
            for sp in SPEEDS:
                if (ROOT / f"{s}run{sp}markers.txt").exists():
                    trials.append(load_trial(ROOT, s, sp))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(trials, open(CACHE, "wb"))
    key = {v: k for k, v in SPEEDS.items()}
    dups = duplicate_trials(ROOT)
    return [t for t in trials if (t.subject, key[t.speed_ms]) not in dups]


def evaluate(trials, fps, noise, **kw):
    rows = []
    for t in trials:
        truth = truth_landings(t)
        tt = np.array([x["t"] for x in truth])
        a = analyze_side(to_pose(t, fps, noise_px=noise, seed=1), **kw)
        if not a.steps:
            rows.append((t.speed_ms, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan))
            continue
        dt, dr = [], []
        for s in a.steps:
            i = int(np.argmin(np.abs(tt - s.t_contact)))
            if abs(tt[i] - s.t_contact) < 0.1:
                dt.append(s.t_contact - tt[i])
                dr.append(s.reach_ic - truth[i]["reach_ic"])
        true_reach = np.median([x["reach_ic"] for x in truth])
        rows.append((t.speed_ms, np.mean(dt) * 1e3, np.std(dt) * 1e3,
                     np.median([s.reach_ic for s in a.steps]) - true_reach, np.std(dr),
                     len(dt) / len(truth), a.belt_speed / t.speed_ll))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-mm", type=float, nargs="*", default=[0.0, 10.0])
    ap.add_argument("--method", default="velocity")
    ap.add_argument("--alpha", type=float, default=0.65)
    ap.add_argument("--delay", type=float, default=0.03)
    args = ap.parse_args()
    trials = load_all()
    print(f"{len(trials)} trials, method={args.method} alpha={args.alpha} delay={args.delay}")
    print("fps noise | timing bias ms (med, 10-90% across runners) | within-runner sd ms | "
          "runner-median reach error LL (med, 10-90%) | steps found | speed ratio (med, 10-90%)")
    for noise in args.noise_mm:
        for fps in (150, 75, 50, 30):
            r = evaluate(trials, fps, noise, contact_method=args.method, alpha=args.alpha, delay_s=args.delay)
            q = lambda c: np.nanpercentile(r[:, c], [50, 10, 90])
            b, sd, re, fr, sp = q(1), q(2), q(3), q(5), q(6)
            print(f"{fps:3d} {noise:4.0f}  | {b[0]:+5.1f} ({b[1]:+5.1f},{b[2]:+5.1f}) | {sd[0]:4.1f} | "
                  f"{re[0]:+.3f} ({re[1]:+.3f},{re[2]:+.3f}) | {fr[0]:.2f} (min {np.nanmin(r[:,5]):.2f}) | "
                  f"{sp[0]:.2f} ({sp[1]:.2f},{sp[2]:.2f})")


if __name__ == "__main__":
    main()
