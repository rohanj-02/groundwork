"""Rear-view analysis on a treadmill: step rate and step width, with the two checks in checks.py.

Hip drop is left out because the tracker's hip points do not follow the pelvis closely enough from behind.

Steps are found from the hips, which are lowest in the middle of each stance; the foot on the belt is
the one whose heel is lower. Left and right come from which hip is on which side of the picture, so
label swaps by the pose model do not matter. In a mirrored video left and right are exchanged.

Step width is the sideways distance between one foot and the line of the feet before and after it, in
leg lengths; negative means the feet cross past each other. It compares feet with feet, so a camera
that is not straight behind the runner does not change it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .checks import heel_width, narrow_steps_check, step_rate_check
from .extras import reference, to_cm, typical
from .pose import PoseSeq
from .quality import CADENCE_RANGE, MIN_FPS, MIN_LEG_PX, MIN_STEPS, MIN_TRACKED, tracked_fraction

_JOINTS = ("shoulder", "hip", "knee", "ankle", "heel")
MIN_ALTERNATING = 0.9
# A bent leg looks short from behind. The 90th percentile over all frames is 0.957 of the true thigh + shank
# (healthy RIC runners seen from behind, sd 0.013); the median is 0.90 and depends more on the runner.
LEG_SEEN_FROM_BEHIND = 0.957
# Step width read from video was 0.017 and 0.021 leg lengths below the average of two raters on the two labelled clips
# (tests/golden/form_labels.json).
WIDTH_ERROR = 0.03


@dataclass
class RearStep:
    side: str          # "left" or "right" leg as seen in the picture
    frame: int         # middle of stance
    heel_x: float      # heel in the picture, leg lengths
    gap: float = float("nan")      # heel from the line of the other foot (the steps before and after), leg lengths; + = on its own side


@dataclass
class RearAnalysis:
    from_behind: bool
    leg_px: float
    cadence_spm: float = float("nan")
    step_width: float = float("nan")
    step_width_middle_half: tuple[float, float] = (float("nan"), float("nan"))
    steps: list[RearStep] = field(default_factory=list)


def _fill(x: np.ndarray) -> np.ndarray:
    i, ok = np.arange(len(x)), np.isfinite(x)
    return np.interp(i, i[ok], x[ok]) if ok.any() else x


def _by_picture_side(pose: PoseSeq) -> tuple[dict, dict]:
    """Joint tracks of the leg whose hip is on the left and on the right of the picture, gaps filled."""
    a, b = ({j: pose.pt(f"{s}_{j}").copy() for j in _JOINTS} for s in "lr")
    with np.errstate(invalid="ignore"):
        swap = a["hip"][:, 0] > b["hip"][:, 0]
    for j in _JOINTS:
        a[j][swap], b[j][swap] = b[j][swap].copy(), a[j][swap].copy()
        for leg in (a, b):
            leg[j] = np.c_[_fill(leg[j][:, 0]), _fill(leg[j][:, 1])]
    return a, b


def analyze_rear(pose: PoseSeq) -> RearAnalysis:
    with np.errstate(invalid="ignore"):
        gap = pose.pt("r_hip")[:, 0] - pose.pt("l_hip")[:, 0]
    # From behind, the runner's left is on the left of the picture (also when mirrored: the model names
    # the legs by how the body looks). From the front it is on the right.
    from_behind = bool(np.isfinite(gap).any() and np.nanmedian(gap) > 0)
    left, right = _by_picture_side(pose)
    seen = np.concatenate([np.linalg.norm(q["hip"] - q["knee"], axis=1) + np.linalg.norm(q["knee"] - q["ankle"], axis=1)
                           for q in (left, right)])
    leg = float(np.percentile(seen, 90) / LEG_SEEN_FROM_BEHIND) if seen.size else float("nan")
    res = RearAnalysis(from_behind=from_behind, leg_px=leg)
    if not np.isfinite(leg) or leg <= 0 or pose.n_frames < 10:
        return res
    hip_y = (left["hip"][:, 1] + right["hip"][:, 1]) / 2
    smooth = np.convolve(np.pad(hip_y, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    lows, _ = find_peaks(smooth, distance=max(2, int(round(0.2 * pose.fps))), prominence=0.02 * leg)
    for m in lows:
        if m < 1 or m + 1 >= pose.n_frames:
            continue
        at = lambda q, j: np.median(q[j][m - 1:m + 2], axis=0)       # noqa: E731
        name, stance = ("left", left) if at(left, "heel")[1] > at(right, "heel")[1] else ("right", right)
        res.steps.append(RearStep(side=name, frame=int(m), heel_x=float(at(stance, "heel")[0] / leg)))
    if len(res.steps) < 4:
        return res
    frames = np.array([s.frame for s in res.steps])
    res.cadence_spm = float(60.0 * pose.fps / np.polyfit(np.arange(len(frames)), frames, 1)[0])
    for p, s, n in zip(res.steps, res.steps[1:], res.steps[2:]):
        if p.side == n.side != s.side:
            s.gap = (1 if s.side == "right" else -1) * (s.heel_x - (p.heel_x + n.heel_x) / 2)
    widths = [s.gap for s in res.steps if np.isfinite(s.gap)]
    if widths:
        q25, med, q75 = np.percentile(widths, [25, 50, 75])
        res.step_width, res.step_width_middle_half = float(med), (float(q25), float(q75))
    return res


def belt_positions(steps: list[RearStep]) -> list[float]:
    """Where each heel lands across the belt, in leg lengths from the line midway between the middle left and middle
    right landing; + = right. These are the positions in the picture, so drifting across the belt shows."""
    x = np.array([s.heel_x for s in steps])
    left = np.array([s.side == "left" for s in steps])
    return list(x - (np.median(x[left]) + np.median(x[~left])) / 2)


def _reasons(pose: PoseSeq, a: RearAnalysis) -> list[str]:
    tracked = tracked_fraction(pose)
    if tracked < MIN_TRACKED:
        return [f"The app only tracked you in {tracked:.0%} of frames and needs at least {MIN_TRACKED:.0%}. "
                "That's usually from motion blur, low light, or part of your body being hidden."]
    out = []
    if not a.from_behind:
        out.append("This looks like a front view. Film from the side or from behind.")
    if pose.fps < MIN_FPS:
        out.append(f"This clip is {pose.fps:.0f} frames per second, and the app needs at least {MIN_FPS}.")
    if a.leg_px < MIN_LEG_PX:
        out.append(f"You're too small in the frame (your leg is about {a.leg_px:.0f} pixels, and it needs to be at least "
                   f"{MIN_LEG_PX}). Move the camera closer or film at a higher resolution.")
    if len(a.steps) < MIN_STEPS:
        out.append(f"The app only measured {len(a.steps)} landings and needs at least {MIN_STEPS}. "
                   "Film for 10 seconds or longer.")
    else:
        if not CADENCE_RANGE[0] <= a.cadence_spm <= CADENCE_RANGE[1]:
            out.append(f"Your step rate came out at {a.cadence_spm:.0f} steps per minute, which is outside the "
                       "range for running. If this is a slow-motion clip, enter its real capture frame rate.")
        turns = np.mean([p.side != q.side for p, q in zip(a.steps, a.steps[1:])])
        if turns < MIN_ALTERNATING or not np.isfinite(a.step_width):
            out.append("The app couldn't follow each foot from step to step. Make sure both feet are in view and "
                       "nobody is standing close to you.")
    return out


def rear_report(pose: PoseSeq, height_cm: float | None = None) -> dict:
    """{"ok", "reasons", "checks", "items", "steps", "typical_steps"}: what the page and the report show for a clip from behind.

    A step's "gap" is in leg lengths and its "x", the place on the belt, in heel widths. "typical_steps" are the landings
    of one healthy reference runner (scripts/build_reference_extras.py)."""
    a = analyze_rear(pose)
    reasons = _reasons(pose, a)
    out = {"ok": not reasons, "reasons": reasons, "checks": [], "items": [], "steps": [], "typical_steps": []}
    if reasons:
        return out
    out["leg_px"] = round(a.leg_px, 1)
    out["checks"] = [narrow_steps_check(a.step_width), step_rate_check(a.cadence_spm)]
    cm = to_cm(a.step_width, height_cm)
    lo, hi = typical("step_width")
    out["items"] = [
        {"id": "step_rate", "label": "Step rate", "unit": "steps per minute", "value": round(a.cadence_spm),
         "n": len(a.steps), "cm": None, "typical": None, "text": "Counting both feet."},
        {"id": "step_width", "label": "Step width", "unit": "leg lengths", "value": round(a.step_width, 3),
         "middle_half": [round(x, 3) for x in a.step_width_middle_half], "n": len(a.steps),
         "cm": None if cm is None else round(cm, 1), "typical": [round(lo, 3), round(hi, 3)],
         "text": "The sideways distance between the middles of your left and right heels as they land."}]
    out["steps"] = [{"side": s.side, "t": round(s.frame / pose.fps, 3), "gap": round(s.gap, 3) if np.isfinite(s.gap) else None,
                     "x": round(x / heel_width(), 2)} for s, x in zip(a.steps, belt_positions(a.steps))]
    out["typical_steps"] = [{"side": side, "x": round(x / heel_width(), 2)} for side, x in reference()["typical_runner"]["landings"]]
    return out
