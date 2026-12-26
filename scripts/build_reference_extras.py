"""Bounce and step width of the healthy Running Injury Clinic runners, measured by the app's own code.

The runners are the ones behind reference_ric2024.json (same selection and quality checks). Their 3D joint
centres are projected to the side for bounce (`extras.bounce_per_step`) and to the back for step width
(`rear.analyze_rear`), at 30 frames per second like a phone video. The dataset's own step width and
vertical travel are used only as a check. The page draws the landings of one runner, the one nearest the middle of the
group in both step width and how much each foot's landings vary.

    python scripts/build_reference_extras.py      # needs data/ric2024/trials; writes data/reference_extras.json
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_reference_ric as base  # noqa: E402
from gaitcoach import ric  # noqa: E402
from gaitcoach.extras import bounce_per_step  # noqa: E402
from gaitcoach.pose import LM, N_LANDMARKS, PoseSeq  # noqa: E402
from gaitcoach.rear import analyze_rear, belt_positions  # noqa: E402
from gaitcoach.side import analyze_side  # noqa: E402

OUT = REPO / "src/gaitcoach/data/reference_extras.json"
PCTS = (5, 10, 25, 50, 75, 90, 95)
LANDINGS = 32      # about 12 seconds, like a phone clip


def rear_pose(trial: ric.Trial, fps: float) -> PoseSeq:
    """The runner as a camera behind the treadmill sees them: right leg on the right, one millimetre per pixel."""
    step = int(round(trial.hz / fps))
    n = len(trial.joints["r_hip"][::step])
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    for name, xyz in trial.joints.items():
        p = xyz[::step]
        xy[:, LM[name]] = np.c_[2000.0 + p[:, 2], 2000.0 - p[:, 1]]
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=np.isfinite(xy).all(axis=2).astype(float),
                   fps=trial.hz / step, width=4000, height=2000, source="ric")


def measure(args) -> dict:
    path, row = args
    warnings.simplefilter("ignore")
    t = ric.load_trial(path, row)
    side = analyze_side(ric.to_pose(t, t.hz / round(t.hz / 33.3)))
    p = ric.to_pose(t, t.hz / round(t.hz / 33.3))
    hip = ((p.pt("l_hip") + p.pt("r_hip")) / 2)[:, 1]
    b = bounce_per_step(hip, np.array([s.t_contact for s in side.steps]) * p.fps, 60 / side.cadence_spm * p.fps, side.leg_px)
    r = analyze_rear(rear_pose(t, 33.3))
    both = lambda k: float(np.mean([np.nan if t.dv[s].get(k) is None else t.dv[s][k]      # noqa: E731
                                    for s in ("left", "right")]))
    first = r.steps[:LANDINGS]
    x, left = np.array(belt_positions(first)), np.array([s.side == "left" for s in first])
    return {"landings": [[s.side, round(float(v), 4)] for s, v in zip(first, x)],
            "spread": float((x[left].std() + x[~left].std()) / 2),
            "bounce": float(np.median(b)), "step_width": r.step_width, "leg_mm": t.leg_mm, "steps": len(r.steps),
            "turns": float(np.mean([x.side != y.side for x, y in zip(r.steps, r.steps[1:])])) if len(r.steps) > 1 else 0.0,
            "rear_spm": r.cadence_spm, "side_spm": side.cadence_spm,
            "dv_width": both("STEP_WIDTH") * 1000, "dv_bounce": both("VERTICAL_OSCILLATION")}


def main() -> int:
    keep, _ = base.load_rows("healthy")
    sel = {(r["sub_id"], r["filename"]): r for r in base.read_selection()}
    jobs = [(base.npz_path(sel[k]), sel[k]) for k in ((r["sub_id"], r["filename"]) for r in keep)]
    with Pool(4) as pool:
        rows = pool.map(measure, jobs, chunksize=8)
    col = lambda k: np.array([r[k] for r in rows], float)      # noqa: E731
    leg = col("leg_mm")
    print(f"{len(rows)} runners; steps alternate in {np.mean(col('turns') > 0.9):.0%}; "
          f"step rate rear minus side: median {np.nanmedian(col('rear_spm') - col('side_spm')):+.2f}")
    for ours, theirs in (("step_width", "dv_width"), ("bounce", "dv_bounce")):
        a, b = col(ours) * leg, col(theirs)
        ok = np.isfinite(a) & np.isfinite(b)
        print(f"{ours}: r = {np.corrcoef(a[ok], b[ok])[0, 1]:.3f}, ours minus the dataset's: median "
              f"{np.median((a - b)[ok]):+.1f} mm, middle 80% {np.percentile((a - b)[ok], 10):+.1f} to "
              f"{np.percentile((a - b)[ok], 90):+.1f} mm (n = {ok.sum()})")
    ref = json.loads((REPO / "src/gaitcoach/data/reference_ric2024.json").read_text())
    out = {"source": ref["source"], "population": ref["population"],
           "method": "Measured by gaitcoach.extras and gaitcoach.rear on the runners' joint centres at 33 frames per second; "
                     "one median per runner, in leg lengths (thigh + shank).", "n": len(rows), "measures": {}}
    for k in ("bounce", "step_width"):
        v = col(k)[np.isfinite(col(k))]
        out["measures"][k] = {"n": len(v), "percentiles": {str(p): round(float(np.percentile(v, p)), 4) for p in PCTS}}
        print(k, out["measures"][k])
    z = lambda v: (v - np.median(v)) / np.std(v)      # noqa: E731
    full = np.array([len(r["landings"]) == LANDINGS and r["turns"] == 1 for r in rows])
    row = rows[int(np.argmin(np.where(full, np.hypot(z(col("step_width")), z(col("spread"))), np.inf)))]
    out["typical_runner"] = {k: round(row[k], 4) for k in ("step_width", "spread")} | {"landings": row["landings"]}
    print("typical runner", {k: v for k, v in out["typical_runner"].items() if k != "landings"},
          "middle spread", round(float(np.median(col("spread"))), 4))
    text = json.dumps(out, indent=1)
    OUT.write_text(re.sub(r'\[\s+("(?:left|right)"),\s+(-?[\d.e-]+)\s+\]', r"[\1, \2]", text) + "\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
