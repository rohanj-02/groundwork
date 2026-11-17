"""Fukuchi et al. 2017 running dataset -> sagittal keypoints and force-plate contacts.

Dataset: Fukuchi RK, Fukuchi CA, Duarte M. "A public dataset of running
biomechanics and the effects of running speed on lower extremity kinematics and
kinetics." PeerJ 2017;5:e3298. figshare 4543435, CC BY 4.0.

Lab axes: X forward, Y up, Z to the runner's right; millimetres. Markers 150 Hz,
forces 300 Hz. Knee and ankle markers exist only in the static trial, so their
joint centres are carried into the running trials on the thigh and shank
marker clusters. Hip joint centres come from the pelvis markers (Harrington
2007 regression).

Used for two things: reference ranges for the overstride measurements, and
checking `side.analyze_side` against force-plate contact times.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pose import LM, N_LANDMARKS, PoseSeq

MARKER_HZ = 150.0
FORCE_HZ = 300.0
SPEEDS = {"T25": 2.5, "T35": 3.5, "T45": 4.5}
_CLUSTER = ("Top.Lateral", "Bottom.Lateral", "Top.Medial", "Bottom.Medial")


def _read(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path) as fh:
        header = fh.readline().strip().split("\t")
    data = np.genfromtxt(path, skip_header=1, delimiter="\t")
    if data.ndim == 1:
        data = data[None, :]
    return header, data


def _markers(path: Path) -> dict[str, np.ndarray]:
    """name -> (T, 3), with short gaps filled by linear interpolation."""
    header, data = _read(path)
    out = {}
    idx = np.arange(len(data))
    for j in range(1, len(header) - 2, 3):
        name = header[j][:-1]
        xyz = data[:, j:j + 3].copy()
        for c in range(3):
            bad = ~np.isfinite(xyz[:, c])
            if bad.any() and not bad.all():
                xyz[bad, c] = np.interp(idx[bad], idx[~bad], xyz[~bad, c])
        out[name] = xyz
    return out


def _rigid_carry(static_cluster: np.ndarray, static_point: np.ndarray, moving_cluster: np.ndarray) -> np.ndarray:
    """Carry a point fixed to a marker cluster into every frame (least-squares rigid fit).

    static_cluster (M, 3), static_point (3,), moving_cluster (T, M, 3) -> (T, 3)
    """
    p0 = static_cluster.mean(axis=0)
    q0 = moving_cluster.mean(axis=1)
    P = static_cluster - p0
    Q = moving_cluster - q0[:, None, :]
    H = np.einsum("mi,tmj->tij", P, Q)
    U, _S, Vt = np.linalg.svd(H)
    det = np.linalg.det(np.einsum("tji,tkj->tik", Vt, U))
    D = np.tile(np.eye(3), (len(Q), 1, 1))
    D[:, 2, 2] = np.sign(det)
    R = np.einsum("tji,tjk,tlk->til", Vt, D, U)       # R = V D U^T
    return np.einsum("tij,j->ti", R, static_point - p0) + q0


def _hip_centres(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Right and left hip joint centres, Harrington et al. 2007 (J Biomech 40:595)."""
    ra, la, rp, lp = m["R.ASIS"], m["L.ASIS"], m["R.PSIS"], m["L.PSIS"]
    origin = (ra + la) / 2
    right = ra - la
    pw = np.linalg.norm(right, axis=1, keepdims=True)
    right = right / pw
    fwd = origin - (rp + lp) / 2
    pd = np.linalg.norm(fwd, axis=1, keepdims=True)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    ant = np.cross(up, right)
    x = -0.24 * pd - 9.9
    y = -0.30 * pw - 10.9
    z = 0.33 * pw + 7.3
    base = origin + x * ant + y * up
    return base + z * right, base - z * right


@dataclass
class Trial:
    subject: str
    speed_ms: float
    joints: dict[str, np.ndarray]     # "r_hip", "l_knee", ... -> (T, 3) mm at 150 Hz
    leg_mm: float                     # sagittal thigh + shank, median over both legs
    contacts_s: np.ndarray            # force-plate initial contacts, seconds
    contact_side: list[str]           # "left"/"right" per contact
    contact_time_s: np.ndarray        # stance duration per contact (nan if cut off)
    static_foot_deg: dict[str, float]  # heel->toe marker inclination standing, per side

    @property
    def speed_ll(self) -> float:
        return self.speed_ms * 1000.0 / self.leg_mm


def load_trial(root: Path, subject: str, speed: str, force_threshold_n: float = 50.0) -> Trial:
    static = {k: v.mean(axis=0) for k, v in _markers(root / f"{subject}static.txt").items()}
    run = _markers(root / f"{subject}run{speed}markers.txt")
    joints: dict[str, np.ndarray] = {}
    joints["r_hip"], joints["l_hip"] = _hip_centres(run)
    static_foot = {}
    for S, s in (("R", "r"), ("L", "l")):
        knee0 = (static[f"{S}.Knee"] + static[f"{S}.Knee.Medial"]) / 2
        ankle0 = (static[f"{S}.Ankle"] + static[f"{S}.Ankle.Medial"]) / 2
        thigh0 = np.stack([static[f"{S}.Thigh.{c}"] for c in _CLUSTER])
        shank0 = np.stack([static[f"{S}.Shank.{c}"] for c in _CLUSTER])
        thigh = np.stack([run[f"{S}.Thigh.{c}"] for c in _CLUSTER], axis=1)
        shank = np.stack([run[f"{S}.Shank.{c}"] for c in _CLUSTER], axis=1)
        joints[f"{s}_knee"] = _rigid_carry(thigh0, knee0, thigh)
        joints[f"{s}_ankle"] = _rigid_carry(shank0, ankle0, shank)
        joints[f"{s}_heel"] = run[f"{S}.Heel.Bottom"]
        joints[f"{s}_toe"] = (run[f"{S}.MT1"] + run[f"{S}.MT5"]) / 2
        h0, t0 = static[f"{S}.Heel.Bottom"], (static[f"{S}.MT1"] + static[f"{S}.MT5"]) / 2
        static_foot[s] = float(np.degrees(np.arctan2(t0[1] - h0[1], t0[0] - h0[0])))

    def seg(a, b):
        return np.linalg.norm((joints[a] - joints[b])[:, :2], axis=1)
    leg = np.concatenate([seg(f"{s}_hip", f"{s}_knee") + seg(f"{s}_knee", f"{s}_ankle") for s in "rl"])
    leg_mm = float(np.nanmedian(leg))

    _h, force = _read(root / f"{subject}run{speed}forces.txt")
    fy = force[:, 2]
    fy = np.where(np.isfinite(fy), fy, 0.0)
    on = fy > force_threshold_n
    rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    fall = np.flatnonzero(~on[1:] & on[:-1]) + 1
    contacts, sides, durations = [], [], []
    n = len(joints["r_ankle"])
    for r in rise:
        later = fall[fall > r]
        dur = (later[0] - r) / FORCE_HZ if len(later) else np.nan
        if np.isfinite(dur) and dur < 0.08:           # force-plate chatter, not a stance
            continue
        t = r / FORCE_HZ
        if contacts and t - contacts[-1] < 0.15:
            continue
        i = int(round(t * MARKER_HZ))
        if i >= n:
            break
        rx, lx = joints["r_ankle"][i, 0], joints["l_ankle"][i, 0]
        contacts.append(t)
        sides.append("right" if rx > lx else "left")
        durations.append(dur)
    return Trial(subject, SPEEDS[speed], joints, leg_mm, np.array(contacts), sides,
                 np.array(durations), static_foot)


def _at(x: np.ndarray, t_s: float) -> np.ndarray:
    f = t_s * MARKER_HZ
    i = int(np.floor(f))
    w = f - i
    return (1 - w) * x[i] + w * x[i + 1]


def truth_landings(trial: Trial, lr_delay_s: float = 0.03) -> list[dict]:
    """The overstride measurements read directly at force-plate contact.

    Same definitions as `side.Step`, in the sagittal (X forward, Y up) plane.
    """
    j = trial.joints
    hip_mid = (j["r_hip"] + j["l_hip"]) / 2
    n = len(hip_mid)
    out = []
    for t, side, dur in zip(trial.contacts_s, trial.contact_side, trial.contact_time_s):
        if (t + lr_delay_s) * MARKER_HZ + 1 >= n:
            continue
        s = side[0]

        def chain(tt):
            return {k: _at(j[f"{s}_{k}"], tt)[:2] for k in ("hip", "knee", "ankle", "heel", "toe")}, _at(hip_mid, tt)[:2]

        def tibia(c):
            return float(np.degrees(np.arctan2(c["ankle"][0] - c["knee"][0], c["knee"][1] - c["ankle"][1])))

        ic, hm_ic = chain(t)
        lr, hm_lr = chain(t + lr_delay_s)
        u, v = ic["hip"] - ic["knee"], ic["ankle"] - ic["knee"]
        cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        foot = np.degrees(np.arctan2(ic["toe"][1] - ic["heel"][1], ic["toe"][0] - ic["heel"][0]))
        out.append({
            "t": float(t), "side": side,
            "reach_ic": float((ic["ankle"][0] - hm_ic[0]) / trial.leg_mm),
            "reach_lr": float((lr["ankle"][0] - hm_lr[0]) / trial.leg_mm),
            "tibia_ic_deg": tibia(ic), "tibia_lr_deg": tibia(lr),
            "knee_flex_ic_deg": float(180.0 - np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
            "foot_incl_ic_deg": float(foot - trial.static_foot_deg[s]),
            "contact_time_s": float(dur),
        })
    return out


def to_pose(trial: Trial, fps: float = MARKER_HZ, noise_px: float = 0.0, seed: int = 0) -> PoseSeq:
    """Sagittal projection as a `PoseSeq`, as a camera on the runner's right would see it.

    One millimetre is one pixel. fps must divide 150. noise_px adds Gaussian
    keypoint jitter (1 px = 1 mm) to imitate a pose model.
    """
    step = int(round(MARKER_HZ / fps))
    if abs(MARKER_HZ / step - fps) > 1e-6:
        raise ValueError("fps must divide 150")
    n = len(trial.joints["r_hip"][::step])
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    rng = np.random.default_rng(seed)
    for name, xyz in trial.joints.items():
        p = xyz[::step]
        xy[:, LM[name], 0] = p[:, 0]
        xy[:, LM[name], 1] = 2000.0 - p[:, 1]
        if noise_px:
            xy[:, LM[name], :] += rng.normal(0, noise_px, (n, 2))
    vis = np.isfinite(xy).all(axis=2).astype(float)
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=vis, fps=float(fps),
                   width=4000, height=2000, source=f"{trial.subject}-{trial.speed_ms}")


def subjects(root: Path) -> list[str]:
    return sorted(p.name[:7] for p in root.glob("RBDS*static.txt"))


def duplicate_trials(root: Path) -> set[tuple[str, str]]:
    """(subject, speed) trials whose marker file is byte-identical to a slower trial of the same runner.

    In the figshare release RBDS029, RBDS030 and RBDS032 carry one recording
    under all three speeds (found by the Krumm 2026 cross-check: their "3.5" and
    "4.5 m/s" trials step like 2.5 m/s). The slowest copy is kept.
    """
    import hashlib

    dups = set()
    for s in subjects(root):
        seen = set()
        for sp in sorted(SPEEDS, key=SPEEDS.get):
            f = root / f"{s}run{sp}markers.txt"
            if not f.exists():
                continue
            h = hashlib.sha1(f.read_bytes()).hexdigest()
            if h in seen:
                dups.add((s, sp))
            seen.add(h)
    return dups
