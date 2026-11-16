"""Reference ranges for the overstride measurements, from Fukuchi et al. 2017.

For every runner and speed the measurements are read at force-plate contact
(`fukuchi.truth_landings`) and reduced to the runner's median. Each measurement
is then fitted against speed (in leg lengths per second) with a straight line,
and the spread of runners around the line is stored as residual percentiles.
A new runner is placed by: percentile of (value - line(speed)) in that spread.

    python scripts/build_reference.py   ->  src/gaitcoach/data/reference_fukuchi2017.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gaitcoach.fukuchi import truth_landings
from validate_side import REPO, load_all

OUT = REPO / "src/gaitcoach/data/reference_fukuchi2017.json"
MEASURES = ["reach_ic", "reach_lr", "tibia_ic_deg", "tibia_lr_deg", "knee_flex_ic_deg",
            "foot_incl_ic_deg", "contact_time_s", "cadence_spm"]
PCTS = [5, 10, 25, 50, 75, 90, 95]


def main():
    trials = load_all()
    rows = []
    for t in trials:
        L = truth_landings(t)
        row = {"subject": t.subject, "speed_ms": t.speed_ms, "speed_ll": t.speed_ll, "leg_mm": t.leg_mm}
        for m in MEASURES[:-1]:
            row[m] = float(np.nanmedian([x[m] for x in L]))
        row["cadence_spm"] = float(60.0 / np.median(np.diff(t.contacts_s)))
        rows.append(row)
    x = np.array([r["speed_ll"] for r in rows])
    ref = {
        "source": "Fukuchi RK, Fukuchi CA, Duarte M. PeerJ 2017;5:e3298. doi:10.7717/peerj.3298. "
                  "Data: figshare 4543435, CC BY 4.0.",
        "population": f"{len({r['subject'] for r in rows})} regular runners on a treadmill at 2.5, 3.5 and 4.5 m/s; "
                      f"{len(rows)} runner-speed trials",
        "method": "Sagittal joint centres from marker clusters; initial contact from vertical force > 50 N; "
                  "loading response 30 ms later; one median per runner and speed; linear fit against speed "
                  "in leg lengths per second; residual percentiles across trials.",
        "speed_ll_range": [float(x.min()), float(x.max())],
        "n_trials": len(rows),
        "measures": {},
    }
    print(f"{len(rows)} trials; speed {x.min():.2f}-{x.max():.2f} leg lengths/s")
    for m in MEASURES:
        y = np.array([r[m] for r in rows])
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        ref["measures"][m] = {
            "slope": float(slope), "intercept": float(intercept),
            "residual_percentiles": {str(p): float(np.percentile(resid, p)) for p in PCTS},
            "residual_sd": float(resid.std()),
        }
        by = "  ".join(f"{sp}: {np.percentile(y[np.isclose([r['speed_ms'] for r in rows], sp)], [5, 50, 95]).round(3)}"
                       for sp in (2.5, 3.5, 4.5))
        print(f"{m:18s} = {intercept:+.3f} {slope:+.3f}*v  resid sd {resid.std():.3f} | p5/50/95 by speed  {by}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ref, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
