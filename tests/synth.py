"""Synthetic runners for tests: `PoseSeq` objects with a known answer.

Two gait models:

* ``gait="cosine"`` (default, the original test runner): each ankle's forward
  offset from the hip is a cosine that peaks at ``reach_peak`` leg lengths.
  Simple and smooth, but reach and the stance-foot speed both scale with the
  amplitude, and there is no exact "true" contact instant.

* ``gait="treadmill"``: a piecewise model with a known initial contact. Each
  stance starts at ``reach_ic`` leg lengths in front of the hip and the planted
  ankle then moves back at exactly ``belt`` leg lengths per second for ``duty``
  of the stride. In swing the ankle comes forward, peaks ``peak_lead_s`` before
  contact (30 ms, as measured on Fukuchi 2017) and retracts into contact. Reach,
  speed and contact times are independent, so the truth is known exactly.

Everything else is a perturbation applied on top: facing direction, scale,
shin angle, label swaps, jitter, dropped frames, an occluded far leg, a
bystander's skeleton, slow-motion files stored at the wrong frame rate, and a
front/back view.

``make_runner(**kw)`` returns ``(PoseSeq, Truth)``; ``synthetic_side(**kw)``
returns just the ``PoseSeq``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gaitcoach.pose import LM, N_LANDMARKS, PoseSeq

_LEG_PARTS = ("knee", "ankle", "heel", "toe")


@dataclass
class Truth:
    fps: float                      # real capture rate the motion was sampled at
    stored_fps: float               # rate written into the PoseSeq
    cadence_spm: float
    facing: str
    leg_px: float
    gait: str
    reach_ic: float = float("nan")      # treadmill model only
    belt_ll_s: float = float("nan")     # treadmill model only
    contacts: dict = field(default_factory=dict)   # "left"/"right" -> contact times, s (treadmill model)

    def leg_at(self, t: float, tol: float = 0.06) -> str | None:
        """Which leg truly lands nearest time t (treadmill model), or None."""
        best, best_d = None, tol
        for leg, ts in self.contacts.items():
            if len(ts):
                d = float(np.min(np.abs(ts - t)))
                if d < best_d:
                    best, best_d = leg, d
        return best


def _hermite(p0, m0, p1, m1, s):
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)


def _treadmill_leg(phi, T, reach_ic, belt, duty, peak_lead_s, lift):
    """Forward offset (leg lengths) and lift (fraction of leg) for phase phi in [0, 1) since contact."""
    vT = belt * T                                 # leg lengths travelled per unit phase
    x_to = reach_ic - vT * duty
    phi_p = 1.0 - peak_lead_s / T
    x_peak = reach_ic + belt * peak_lead_s / 2.0
    a = vT / (2.0 * (1.0 - phi_p))
    x = np.empty_like(phi)
    st = phi < duty
    x[st] = reach_ic - vT * phi[st]
    sa = (phi >= duty) & (phi < phi_p)
    s = (phi[sa] - duty) / (phi_p - duty)
    span = phi_p - duty
    x[sa] = _hermite(x_to, -vT * span, x_peak, 0.0, s)
    sb = phi >= phi_p
    x[sb] = x_peak - a * (phi[sb] - phi_p) ** 2
    y_lift = np.zeros_like(phi)
    sw = ~st
    y_lift[sw] = lift * np.sin(np.pi * (phi[sw] - duty) / (1.0 - duty)) ** 2
    return x, y_lift


def make_runner(
    fps: float = 60.0,
    seconds: float = 10.0,
    cadence: float = 170.0,
    reach_peak: float = 0.30,
    swap_every: int = 0,
    noise: float = 0.0,
    seed: int = 0,
    *,
    gait: str = "cosine",
    reach_ic: float = 0.25,
    belt: float = 3.5,
    duty: float = 0.35,
    peak_lead_s: float = 0.03,
    t0: float = 0.11,
    facing: str = "right",
    leg_px: float = 200.0,
    tibia_offset_deg: float = 0.0,
    stored_fps: float | None = None,
    drop_frac: float = 0.0,
    gap_len: int = 1,
    gaps: list[tuple[float, float]] | None = None,
    occlude_far: str | None = None,
    bystander_frac: float = 0.0,
    swap_blocks: bool = False,
    view: str = "side",
    source: str = "synthetic.mp4",
) -> tuple[PoseSeq, Truth]:
    """Build a synthetic runner. See the module docstring; parameters:

    fps            real capture rate of the motion
    stored_fps     frame rate written into the PoseSeq (slow-motion files: 30 while filmed at 240)
    seconds        clip length
    cadence        steps per minute
    reach_peak     cosine model: peak forward reach, leg lengths
    reach_ic, belt, duty, peak_lead_s, t0
                   treadmill model: reach at contact (leg lengths), belt speed (leg lengths/s),
                   stance fraction of the stride, swing peak before contact (s), first left contact (s)
    facing         "right" or "left" (direction of travel in the image)
    leg_px         leg length (thigh + shank) in pixels
    tibia_offset_deg  rotates every knee about its ankle so the shin leans this much further
                   forward at the ankle (ankle further ahead of knee); changes the shin-angle sign
    swap_every     swap left/right leg labels in every n-th frame
    swap_blocks    swap left/right labels in every other stride (labels carry no side information)
    noise          Gaussian keypoint jitter, pixels
    drop_frac, gap_len  drop this fraction of frames (all keypoints NaN) in runs of gap_len frames
    gaps           explicit dropped intervals [(t_start, t_end), ...] in seconds
    occlude_far    None, "crossing" (far leg missing while the legs overlap) or "all"
    bystander_frac fraction of frames in which a standing bystander's skeleton replaces the runner's
    view           "side" or "front" (front/back view: hips far apart, legs move up and down)
    """
    rng = np.random.default_rng(seed)
    stored = float(stored_fps or fps)
    n = int(round(fps * seconds))
    t = np.arange(n) / fps
    stride = 120.0 / cadence
    L = float(leg_px)
    thigh = shank = L / 2.0
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    hip = np.array([400.0, 300.0]) * (L / 200.0) + np.array([0.0, 0.0])
    truth = Truth(fps=float(fps), stored_fps=stored, cadence_spm=float(cadence), facing=facing,
                  leg_px=L, gait=gait)

    if view == "front":
        _front_view(xy, t, stride, hip, L)
    else:
        if gait == "treadmill":
            truth.reach_ic, truth.belt_ll_s = float(reach_ic), float(belt)
        for s, phase in (("l", 0.0), ("r", 0.5)):
            if gait == "cosine":
                ph = 2 * np.pi * (t / stride + phase)
                ax = hip[0] + L * (reach_peak * np.cos(ph) - 0.05)
                ay = hip[1] + 0.925 * L - 0.125 * L * np.clip(np.sin(ph), 0, None)
            elif gait == "treadmill":
                tc0 = t0 + phase * stride
                phi = np.mod((t - tc0) / stride, 1.0)
                fwd, lift = _treadmill_leg(phi, stride, reach_ic, belt, duty, peak_lead_s, 0.15)
                ax = hip[0] + L * fwd
                ay = hip[1] + 0.925 * L - L * lift
                first = tc0 - stride * np.ceil(tc0 / stride)
                cts = np.arange(first, seconds + stride, stride)
                truth.contacts["left" if s == "l" else "right"] = cts[(cts >= 0) & (cts < seconds)]
            else:
                raise ValueError(gait)
            # Knee from the two-circle intersection, bending forward.
            dx, dy = ax - hip[0], ay - hip[1]
            d = np.hypot(dx, dy)
            a = d / 2
            hgt = np.sqrt(np.clip(thigh ** 2 - a ** 2, 0, None))
            kx = hip[0] + dx / 2 + hgt * dy / d
            ky = hip[1] + dy / 2 - hgt * dx / d
            if tibia_offset_deg:
                # Rotate the knee about the ankle; positive moves the knee back, so the
                # ankle ends up further ahead of the knee (a more extended shin).
                th = np.radians(tibia_offset_deg)
                rx, ry = kx - ax, ky - ay
                kx = ax + rx * np.cos(th) + ry * np.sin(th)
                ky = ay - rx * np.sin(th) + ry * np.cos(th)
            k = L / 200.0
            for name, x, y in (("hip", np.full(n, hip[0] + (2 * k if s == "l" else -2 * k)), np.full(n, hip[1])),
                               ("knee", kx, ky), ("ankle", ax, ay),
                               ("heel", ax - 8 * k, ay + 12 * k), ("toe", ax + 30 * k, ay + 14 * k)):
                xy[:, LM[f"{s}_{name}"], 0] = x
                xy[:, LM[f"{s}_{name}"], 1] = y
        xy[:, LM["l_shoulder"]] = hip + np.array([3, -120]) * (L / 200.0)
        xy[:, LM["r_shoulder"]] = hip + np.array([-3, -120]) * (L / 200.0)
        xy[:, LM["nose"]] = hip + np.array([10, -170]) * (L / 200.0)

    if facing == "left":
        xy[..., 0] = 2 * hip[0] - xy[..., 0]
    elif facing != "right":
        raise ValueError(facing)

    if occlude_far and view == "side":
        # Facing image-right shows the runner's right side, so the left leg is the far one.
        far = "l" if facing == "right" else "r"
        near = "r" if far == "l" else "l"
        if occlude_far == "all":
            hide = np.ones(n, bool)
        elif occlude_far == "crossing":
            hide = np.abs(xy[:, LM[f"{far}_ankle"], 0] - xy[:, LM[f"{near}_ankle"], 0]) < 0.15 * L
        else:
            raise ValueError(occlude_far)
        for part in _LEG_PARTS:
            xy[hide, LM[f"{far}_{part}"]] = np.nan

    if bystander_frac:
        m = rng.random(n) < bystander_frac
        xy[m] = _bystander(hip, L)

    if noise:
        xy += rng.normal(0, noise, xy.shape)

    pairs = [(LM[f"l_{p}"], LM[f"r_{p}"]) for p in _LEG_PARTS]
    if swap_every:
        for i in range(0, n, swap_every):
            for a_, b_ in pairs:
                xy[i, [a_, b_]] = xy[i, [b_, a_]]
    if swap_blocks:
        blk = (np.floor(t / stride).astype(int) % 2) == 1
        for a_, b_ in pairs:
            xy[np.ix_(blk, [a_, b_])] = xy[np.ix_(blk, [b_, a_])]

    drop = np.zeros(n, bool)
    if drop_frac:
        n_runs = int(round(drop_frac * n / max(1, gap_len)))
        starts = rng.choice(max(1, n - gap_len), size=n_runs, replace=False) if n_runs else []
        for s0 in starts:
            drop[s0:s0 + gap_len] = True
    for a_s, b_s in gaps or []:
        drop[(t >= a_s) & (t < b_s)] = True
    xy[drop] = np.nan

    vis = np.isfinite(xy).all(axis=2).astype(float)
    z = np.where(vis > 0, 0.0, np.nan)
    pose = PoseSeq(xy=xy, z=z, vis=vis, fps=stored, width=int(800 * L / 200.0), height=int(600 * L / 200.0),
                   source=source)
    return pose, truth


def _front_view(xy, t, stride, hip, L):
    """Front/back view: hips and shoulders wide apart, ankles move mostly up and down."""
    n = len(t)
    for s, sgn, phase in (("l", 1.0, 0.0), ("r", -1.0, 0.5)):
        ph = 2 * np.pi * (t / stride + phase)
        hx = hip[0] + sgn * 0.09 * L
        lift = 0.15 * L * np.clip(np.sin(ph), 0, None)
        ay = hip[1] + 0.925 * L - lift
        ky = hip[1] + 0.45 * L - 0.5 * lift
        for name, x, y in (("hip", np.full(n, hx), np.full(n, hip[1])), ("knee", np.full(n, hx), ky),
                           ("ankle", np.full(n, hx), ay), ("heel", np.full(n, hx), ay + 0.05 * L),
                           ("toe", np.full(n, hx + sgn * 0.01 * L), ay + 0.07 * L)):
            xy[:, LM[f"{s}_{name}"], 0] = x
            xy[:, LM[f"{s}_{name}"], 1] = y
        xy[:, LM[f"{s}_shoulder"]] = [hip[0] + sgn * 0.2 * L, hip[1] - 0.6 * L]
    xy[:, LM["nose"]] = [hip[0], hip[1] - 0.85 * L]


def _bystander(hip, L):
    """A person standing still beside the treadmill, slightly larger (nearer the camera)."""
    b = np.full((N_LANDMARKS, 2), np.nan)
    c = hip + np.array([1.6 * L, 0.15 * L])
    k = 1.1 * L
    for s, sgn in (("l", 1.0), ("r", -1.0)):
        x = c[0] + sgn * 0.03 * k
        b[LM[f"{s}_hip"]] = [x, c[1]]
        b[LM[f"{s}_knee"]] = [x + 0.02 * k, c[1] + 0.5 * k]
        b[LM[f"{s}_ankle"]] = [x, c[1] + k]
        b[LM[f"{s}_heel"]] = [x - 0.04 * k, c[1] + 1.06 * k]
        b[LM[f"{s}_toe"]] = [x + 0.15 * k, c[1] + 1.07 * k]
        b[LM[f"{s}_shoulder"]] = [x, c[1] - 0.6 * k]
    b[LM["nose"]] = [c[0] + 0.05 * k, c[1] - 0.85 * k]
    return b


def synthetic_side(*args, **kw) -> PoseSeq:
    """The runner only (see make_runner)."""
    return make_runner(*args, **kw)[0]


def empty_pose(n: int = 300, fps: float = 30.0) -> PoseSeq:
    """Nobody tracked in any frame."""
    return PoseSeq(xy=np.full((n, N_LANDMARKS, 2), np.nan), z=np.full((n, N_LANDMARKS), np.nan),
                   vis=np.zeros((n, N_LANDMARKS)), fps=fps, width=800, height=600, source="empty.mp4")
