"""Extra measurements from the side view: bounce and forward lean.

Information only. They are shown beside the overstriding check and never change its verdict: there is
no agreed cut-off for either, and bounce is given with the range of healthy treadmill runners measured
by the same code (scripts/build_reference_extras.py).

- bounce: how far the middle of the hips travels up and down within one step, in leg lengths.
- lean: angle of the hip-to-shoulder line from the picture's vertical in mid-stance; + = forward.
  A camera rolled by one degree changes it by one degree.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources

import numpy as np

from .pose import PoseSeq
from .side import SideAnalysis
from .verdict import LEG_TO_HEIGHT

MID_STANCE = 0.37      # of a step period after landing: half of a typical contact time (about 0.27 s of a 0.37 s step)
MIN_STEPS = 6


@lru_cache
def reference() -> dict:
    return json.loads(resources.files("gaitcoach").joinpath("data/reference_extras.json").read_text())


def typical(measure: str) -> list[float]:
    """10th and 90th percentile of the reference runners, in leg lengths."""
    p = reference()["measures"][measure]["percentiles"]
    return [p["10"], p["90"]]


def to_cm(leg_lengths: float, height_cm: float | None) -> float | None:
    """Centimetres, or None when the height was not entered."""
    return leg_lengths * LEG_TO_HEIGHT * height_cm if height_cm else None


def bounce_per_step(hip_y: np.ndarray, starts: np.ndarray, step_frames: float, leg: float) -> np.ndarray:
    """Vertical travel of the hips (largest minus smallest height) within each step, in leg lengths."""
    out = []
    for t in starts:
        i0, i1 = int(math.ceil(t)), int(math.ceil(t + step_frames))
        y = hip_y[i0:i1 + 1]
        if i1 < len(hip_y) and np.isfinite(y).mean() >= 0.8:
            out.append((np.nanmax(y) - np.nanmin(y)) / leg)
    return np.array(out)


def _lean_per_step(pose: PoseSeq, side: SideAnalysis, starts: np.ndarray, step_frames: float) -> np.ndarray:
    d = 1 if side.facing == "right" else -1
    hip = (pose.pt("l_hip") + pose.pt("r_hip")) / 2
    v = (pose.pt("l_shoulder") + pose.pt("r_shoulder")) / 2 - hip
    ang = np.degrees(np.arctan2(d * v[:, 0], -v[:, 1]))
    out = []
    for t in starts:
        m = int(round(t + MID_STANCE * step_frames))
        w = ang[max(0, m - 1):m + 2]
        if m + 1 < pose.n_frames and np.isfinite(w).any():
            out.append(np.nanmean(w))
    return np.array(out)


def _item(id_: str, label: str, unit: str, x: np.ndarray, nd: int) -> dict:
    q25, med, q75 = np.percentile(x, [25, 50, 75])
    return {"id": id_, "label": label, "unit": unit, "value": round(float(med), nd),
            "middle_half": [round(float(q25), nd), round(float(q75), nd)], "n": len(x)}


def side_extras(pose: PoseSeq, side: SideAnalysis, height_cm: float | None = None) -> list[dict]:
    if not side.steps or not math.isfinite(side.cadence_spm):
        return []
    step = 60.0 / side.cadence_spm * pose.fps
    starts = np.array([s.t_contact for s in side.steps]) * pose.fps
    out = []
    b = bounce_per_step(((pose.pt("l_hip") + pose.pt("r_hip")) / 2)[:, 1], starts, step, side.leg_px)
    if len(b) >= MIN_STEPS:
        e = _item("bounce", "Bounce", "leg lengths", b, 3)
        lo, hi = typical("bounce")
        cm = to_cm(e["value"], height_cm)
        e.update(cm=None if cm is None else round(cm, 1), typical=[round(lo, 3), round(hi, 3)],
                 text="How far your hips move up and down in each step. Quicker, shorter steps usually bring it down.")
        out.append(e)
    a = _lean_per_step(pose, side, starts, step)
    if len(a) >= MIN_STEPS:
        e = _item("lean", "Forward lean", "degrees", a, 1)
        e.update(cm=None, typical=None,
                 text="The angle of your upper body from vertical while one foot is on the belt. A tilted camera "
                      "changes this by the same angle.")
        out.append(e)
    return out
