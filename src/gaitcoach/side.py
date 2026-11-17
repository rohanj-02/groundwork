"""Side-view analysis on a treadmill: steps, initial contact, and the measurements
overstriding is judged from.

Two properties of the setup drive the method.

1. Left/right labels from a 2D pose model swap when the legs cross, so nothing
   here trusts them frame to frame. Every step is found from the *leading* leg:
   whichever leg has its ankle furthest in front of the hip. That choice is the
   same whether or not the labels are swapped.

2. On a treadmill the hip stays put, so the leading ankle's forward offset from
   the hip rises to a peak in late swing and falls through stance. Against
   force plates (Fukuchi 2017, 101 trials) the peak comes 30 ms before initial
   contact, with little dependence on speed, frame rate or keypoint jitter, so
   contact is the sub-frame peak time plus that delay. An earlier version read
   contact where the trajectory joined a straight stance line; that was 20 ms
   early and overstated reach by 0.02-0.05 leg lengths.

All distances are in leg lengths (hip-to-knee plus knee-to-ankle), so results do
not depend on how large the runner is in the frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .pose import PoseSeq

_PARTS = ("hip", "knee", "ankle", "heel", "toe")

# Measured on Fukuchi 2017 (101 trials, scripts/validate_side.py): the planted
# ankle moves backward relative to the hip at 0.70 of belt speed over the part of
# stance in front of the hip (10-90% of runners: 0.60-0.80), because the foot
# rolls and the hip slows during braking. Speed from video is therefore +-15%.
STANCE_SPEED_RATIO = 0.70
# Peak forward reach precedes force-plate contact by ~30 ms at 2.5-4.5 m/s
# (Fukuchi 2017; confirmed on Krumm 2026: best fit 29.7-30.0 ms at 30-250 fps).
PEAK_TO_CONTACT_S = 0.03
# Belt speed from the lowest toe in the image (label-free: per frame, whichever toe
# is lower is the one on the belt), as its backward image speed from 0.25 to 0.55
# step periods after contact. With a fixed camera this equals belt speed: ratio 1.00
# (10-90% of runners 0.98-1.02) in both Fukuchi 2017 and Krumm 2026 at 30-50 fps
# with 10 mm keypoint jitter (scripts/validate_krumm.py). Not yet confirmed on real
# video: on s003 a later window (0.3-0.6) reads 9% lower, so callers should treat
# it as +-10% until a treadmill video with known speed and leg length is checked.
TOE_WINDOW = (0.25, 0.55)


@dataclass
class Step:
    index: int              # step number by timing; consecutive steps alternate legs
    side: str               # "left", "right" or "unknown"
    t_contact: float        # seconds, sub-frame estimate of initial contact
    frame_peak: int         # frame of maximum forward reach
    reach_ic: float         # ankle ahead of hip at contact, leg lengths
    reach_lr: float         # same at loading response
    tibia_lr_deg: float     # shank from vertical at loading response; + = ankle ahead of knee
    knee_flex_ic_deg: float
    foot_incl_ic_deg: float  # sole from horizontal at contact; + = toes up (heel first)


@dataclass
class SideAnalysis:
    facing: str                     # direction of travel in the image: "left" or "right"
    near_side: str                  # runner's side that faces the camera
    leg_px: float
    valid_leg_frac: float           # frames where at least one leg passes the anatomy check
    belt_speed: float               # leg lengths per second, estimated (see STANCE_SPEED_RATIO)
    cadence_spm: float
    contact_scatter_ms: float       # spread of contact times around a perfectly even rhythm
    sides_resolved: bool
    stance_foot_speed: float = float("nan")   # raw backward speed of the planted ankle relative to the hip
    toe_speed: float = float("nan")           # backward image speed of the lowest toe in mid-stance (see TOE_WINDOW)
    steps: list[Step] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _facing(pose: PoseSeq) -> int:
    """+1 if the runner faces image-right, -1 if image-left (toes point the way they run)."""
    d = np.concatenate([
        pose.pt("l_toe")[:, 0] - pose.pt("l_heel")[:, 0],
        pose.pt("r_toe")[:, 0] - pose.pt("r_heel")[:, 0],
    ])
    d = d[np.isfinite(d)]
    return 1 if d.size and np.median(d) > 0 else -1


def _legs(pose: PoseSeq, hip_mid: np.ndarray):
    """Per-label leg chains with a per-frame anatomical validity mask.

    A chain is rejected in a frame when its thigh or shank is far from that
    segment's typical length, or the ankle sits above the hip. This removes the
    frames where the model's skeleton has collapsed or jumped.
    """
    legs = []
    for s in "lr":
        pts = {n: pose.pt(f"{s}_{n}") for n in _PARTS}
        thigh = np.linalg.norm(pts["hip"] - pts["knee"], axis=1)
        shank = np.linalg.norm(pts["knee"] - pts["ankle"], axis=1)
        with np.errstate(invalid="ignore"):
            mt, ms = np.nanmedian(thigh), np.nanmedian(shank)
            ok = (
                (thigh > 0.6 * mt) & (thigh < 1.4 * mt)
                & (shank > 0.6 * ms) & (shank < 1.4 * ms)
                & (pts["ankle"][:, 1] > hip_mid[:, 1])
                & np.isfinite(pts["heel"]).all(axis=1) & np.isfinite(pts["toe"]).all(axis=1)
            )
        legs.append({"pts": pts, "ok": ok, "len": thigh + shank})
    return legs


def _chain_at(legs, front: np.ndarray, hip_mid: np.ndarray, t: float):
    """Leading leg's joints at fractional frame t, linearly interpolated."""
    n = len(front)
    i0 = int(np.floor(t))
    i1 = i0 + 1
    w = t - i0
    if i0 < 0 or i1 >= n:
        return None
    if front[i0] < 0 and front[i1] < 0:
        return None
    if front[i0] < 0:
        i0, w = i1, 0.0
    elif front[i1] < 0:
        i1, w = i0, 0.0
    out = {}
    for name in _PARTS:
        a = legs[front[i0]]["pts"][name][i0]
        b = legs[front[i1]]["pts"][name][i1]
        out[name] = (1 - w) * a + w * b
    out["hip_mid"] = (1 - w) * hip_mid[i0] + w * hip_mid[i1]
    return out


def _angles(c, d: int):
    """Tibia angle, knee flexion and foot inclination from one leg's joints (degrees)."""
    hip, knee, ankle, heel, toe = (c[n] for n in _PARTS)
    # Image y grows downward, so "ankle below knee" is a positive dy.
    tibia = np.degrees(np.arctan2(d * (ankle[0] - knee[0]), ankle[1] - knee[1]))
    u, v = hip - knee, ankle - knee
    cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    knee_flex = 180.0 - np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    foot = np.degrees(np.arctan2(heel[1] - toe[1], d * (toe[0] - heel[0])))
    return float(tibia), float(knee_flex), float(foot)


def _interp(f: np.ndarray, t: float) -> float:
    i = int(np.floor(t))
    if i < 0 or i + 1 >= len(f):
        return float("nan")
    w = t - i
    return float((1 - w) * f[i] + w * f[i + 1])


def _toe_speed(pose: PoseSeq, d: int, leg_px: float, t_contacts: np.ndarray, step_frames: float) -> float:
    """Belt speed in leg lengths per second from the lowest toe (see TOE_WINDOW); NaN if under 3 steps measure."""
    toes = np.stack([pose.pt("l_toe"), pose.pt("r_toe")])          # (2, frames, xy)
    y = np.where(np.isfinite(toes[:, :, 1]), toes[:, :, 1], -np.inf)
    n = toes.shape[1]
    x = toes[np.argmax(y, axis=0), np.arange(n), 0]
    vals = []
    for t in t_contacts:
        i = np.arange(int(np.ceil(t + TOE_WINDOW[0] * step_frames)), int(np.floor(t + TOE_WINDOW[1] * step_frames)) + 1)
        i = i[(i >= 0) & (i < n)]
        if len(i) >= 2 and np.isfinite(x[i]).all():
            vals.append(-d * np.polyfit(i, x[i], 1)[0] * pose.fps / leg_px)
    return float(np.median(vals)) if len(vals) >= 3 else float("nan")


def _contact_time(f: np.ndarray, p: int, v: float, method: str, fps: float, alpha: float, delay_s: float) -> float:
    """Fractional frame of initial contact for the step whose reach peaks at frame p."""
    if method == "peak_delay":
        a, b, c = f[p - 1], f[p], f[p + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if np.isfinite(den) and den < 0 else 0.0
        return p + float(np.clip(off, -0.5, 0.5)) + delay_s * fps
    # "velocity": first time after the peak that the foot's backward speed
    # relative to the hip reaches alpha * v.
    thr = alpha * v
    prev = -(f[p] - f[p - 1])
    for k in range(p, min(len(f) - 1, p + int(0.15 * fps) + 2)):
        cur = -(f[k + 1] - f[k])
        if not np.isfinite(cur):
            break
        if cur >= thr:
            if not np.isfinite(prev) or cur <= prev:
                return k + 0.5
            return (k - 0.5) + float(np.clip((thr - prev) / (cur - prev), 0.0, 1.0))
        prev = cur
    return float("nan")


def analyze_side(pose: PoseSeq, lr_delay_s: float = 0.03, contact_method: str = "peak_delay",
                 alpha: float = 0.65, delay_s: float = PEAK_TO_CONTACT_S) -> SideAnalysis:
    """Find steps in a side-view treadmill clip and measure each landing.

    lr_delay_s is how long after initial contact "loading response" is read.
    """
    fps = pose.fps
    d = _facing(pose)
    hip_mid = (pose.pt("l_hip") + pose.pt("r_hip")) / 2.0
    legs = _legs(pose, hip_mid)
    with np.errstate(invalid="ignore"):
        leg_px = float(np.nanmedian(np.concatenate([lg["len"][lg["ok"]] for lg in legs])))

    # Forward offset of each ankle from the hip; invalid frames can never lead.
    fwd = np.stack([
        np.where(lg["ok"], d * (lg["pts"]["ankle"][:, 0] - hip_mid[:, 0]) / leg_px, -np.inf)
        for lg in legs
    ])
    any_ok = np.isfinite(fwd).any(axis=0)
    front = np.where(any_ok, np.argmax(fwd, axis=0), -1)
    f = np.where(any_ok, np.max(fwd, axis=0), np.nan)

    res = SideAnalysis(
        facing="right" if d > 0 else "left",
        # Facing image-right shows the camera the runner's right side.
        near_side="right" if d > 0 else "left",
        leg_px=leg_px, valid_leg_frac=float(any_ok.mean()),
        belt_speed=float("nan"), cadence_spm=float("nan"),
        contact_scatter_ms=float("nan"), sides_resolved=False,
    )
    if not np.isfinite(leg_px) or any_ok.sum() < 10:
        res.problems.append("legs were not tracked well enough to measure anything")
        return res

    # Peaks of forward reach, one per step. Gaps are bridged only for peak finding.
    idx = np.arange(len(f))
    good = np.isfinite(f)
    f_filled = np.interp(idx, idx[good], f[good])
    # The spacing floor is deliberately far above any running step rate (0.12 s =
    # 500 steps/min); the prominence is what rejects jitter. A floor near real
    # step rates (0.2 s was used before) silently drops every other landing when
    # the frame rate is overstated, leaving a plausible-looking step rate that the
    # quality gate cannot catch. With all landings kept, the doubled rate is refused.
    min_gap = max(2, int(round(0.12 * fps)))
    peaks, _ = find_peaks(f_filled, distance=min_gap, prominence=0.15)
    peaks = np.array([p for p in peaks if good[p]], dtype=int)
    if len(peaks) < 4:
        res.problems.append(f"only {len(peaks)} steps found; at least 4 are needed")
        return res
    step_frames = float(np.median(np.diff(peaks)))

    # Stance samples after each peak: still ahead of the hip and still moving back.
    stance: list[np.ndarray] = []
    for p in peaks:
        js = []
        for j in range(p + 1, min(len(f), p + 1 + int(round(0.6 * step_frames)))):
            prev = f[js[-1]] if js else f[p]
            if not good[j] or f[j] <= 0.02 or f[j] >= prev:
                break
            js.append(j)
        stance.append(np.array(js, dtype=int))

    # Belt speed is constant, so pool every step's slope and take the median.
    # The peak sample itself is left out: it may precede contact.
    slopes = [-np.polyfit(js, f[js], 1)[0] for js in stance if len(js) >= 2]
    if len(slopes) < 3:
        res.problems.append("too few frames per stance to measure belt speed; a higher frame rate is needed")
        return res
    v = float(np.median(slopes))                    # leg lengths per frame
    res.stance_foot_speed = v * fps
    res.belt_speed = v * fps / STANCE_SPEED_RATIO
    if v <= 0:
        res.problems.append("the planted foot does not move backward; is this a treadmill side view?")
        return res

    dlr = lr_delay_s * fps
    raw = []
    for p, js in zip(peaks, stance):
        if len(js) == 0:
            continue
        if p < 1 or p + 1 >= len(f) or not (good[p - 1] and good[p + 1]):
            continue
        t_c = _contact_time(f, int(p), v, contact_method, fps, alpha, delay_s)
        if not np.isfinite(t_c):
            continue
        at_ic = _chain_at(legs, front, hip_mid, t_c)
        at_lr = _chain_at(legs, front, hip_mid, t_c + dlr)
        if at_ic is None or at_lr is None:
            continue
        _tib_ic, knee_ic, foot_ic = _angles(at_ic, d)
        tib_lr, _knee_lr, _foot_lr = _angles(at_lr, d)
        raw.append({
            "p": int(p), "t_c": t_c, "label": int(front[p]),
            "reach_ic": _interp(f_filled, t_c), "reach_lr": _interp(f_filled, t_c + dlr),
            "reach_peak": float(f[p]),
            "tibia_lr": tib_lr, "knee_ic": knee_ic, "foot_ic": foot_ic,
        })
    if len(raw) < 4:
        res.problems.append(f"only {len(raw)} usable landings; at least 4 are needed")
        return res

    # Number the steps by timing so a missed step leaves a gap instead of
    # shifting which leg every later step is attributed to.
    tc = np.array([r["t_c"] for r in raw])
    k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(tc) / step_frames)))]).astype(int)
    slope, intercept = np.polyfit(k, tc, 1)
    res.cadence_spm = float(60.0 * fps / slope)
    res.contact_scatter_ms = float(np.std(tc - (slope * k + intercept)) / fps * 1000.0)
    res.toe_speed = _toe_speed(pose, d, leg_px, tc, float(slope))
    if np.isfinite(res.toe_speed) and res.toe_speed > 0:
        res.belt_speed = res.toe_speed

    # Which parity is the left leg: majority vote of the model's label at each peak.
    labels = np.array([r["label"] for r in raw])
    even, odd = labels[k % 2 == 0], labels[k % 2 == 1]
    if len(even) >= 2 and len(odd) >= 2:
        diff = float(np.mean(even == 0) - np.mean(odd == 0))   # label 0 is "left"
        if abs(diff) >= 0.4:
            res.sides_resolved = True
            left_parity = 0 if diff > 0 else 1
    for r, ki in zip(raw, k):
        side = "unknown"
        if res.sides_resolved:
            side = "left" if ki % 2 == left_parity else "right"
        res.steps.append(Step(
            index=int(ki), side=side, t_contact=r["t_c"] / fps, frame_peak=r["p"],
            reach_ic=r["reach_ic"], reach_lr=r["reach_lr"], tibia_lr_deg=r["tibia_lr"],
            knee_flex_ic_deg=r["knee_ic"], foot_incl_ic_deg=r["foot_ic"],
        ))
    return res
