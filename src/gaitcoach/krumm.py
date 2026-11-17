"""Krumm et al. 2026 treadmill dataset -> sagittal keypoints and force-plate contacts.

Dataset: Krumm D, Koska D, Wakode J, et al. "Multimodal data on bipedal
locomotion during prolonged treadmill recordings at varying speeds." Sci Data
13, 761 (2026). doi:10.1038/s41597-026-07445-3. OSF 10.17605/OSF.IO/KCQTF,
CC BY 4.0. See docs/datasets/krumm2026.md.

Per trial (3 min at one speed) the processed `<ID>n<NN><cond>.mat` holds all 43
Plug-in Gait markers at 250 Hz and both belts of the instrumented dual-belt
treadmill (Motek GRAIL) at 1000 Hz. Running conditions: runA/B/C at 9 km/h
(2.5 m/s) and fastrunA at 12 km/h (3.33 m/s); 6 km/h ("hike") is walking.

Lab axes: X to the runner's left, Y backward, Z up; millimetres. They are
rotated here to the Fukuchi convention (X forward, Y up, Z right) so the same
measurement code applies. Plug-in Gait has lateral knee and ankle markers only,
so their sagittal projections stand in for the knee and ankle centres (on the
flexion axis, so the sagittal error is small). Hip centres come from the pelvis
markers (Harrington 2007). The treadmill ramps up for the first ~20 s of each
trial, so only the steady part is used (see `Trial.t_steady_s`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from .fukuchi import _hip_centres
from .pose import LM, N_LANDMARKS, PoseSeq

MARKER_HZ = 250.0
FORCE_HZ = 1000.0
SPEEDS = {"runA": 2.5, "runB": 2.5, "runC": 2.5, "fastrunA": 12 / 3.6}
_FILE = re.compile(r"(?P<subject>[A-Z]\d\d)n\d\d(?P<cond>runA|runB|runC|fastrunA)\.mat$")


def _load_mat(path: Path) -> dict:
    from scipy.io import loadmat
    return loadmat(str(path), squeeze_me=True, struct_as_record=False)


def _fill(x: np.ndarray) -> np.ndarray:
    """(T, 3) marker; zeros/NaN are gaps, filled linearly (edges held)."""
    x = x.astype(float).copy()
    bad = ~np.isfinite(x).all(axis=1) | (x == 0).all(axis=1)
    if bad.any() and not bad.all():
        idx = np.arange(len(x))
        for c in range(3):
            x[bad, c] = np.interp(idx[bad], idx[~bad], x[~bad, c])
    return x


def _to_sagittal_frame(m_xyz: np.ndarray) -> np.ndarray:
    """Krumm lab (X left, Y back, Z up) -> (forward, up, right)."""
    return np.stack([-m_xyz[:, 1], m_xyz[:, 2], -m_xyz[:, 0]], axis=1)


def detect_contacts(fz_total: np.ndarray, hz: float = FORCE_HZ, threshold_n: float = 50.0,
                    gate_n: float = 250.0, flight_n: float = 120.0, cutoff_hz: float = 50.0):
    """Initial contacts and toe-offs (s) from the summed vertical force of both belts.

    The sum is used because runners often land across the gap between the
    belts: the first ~150 ms of a stance can load the other foot's belt. In
    running the sum returns to zero in every flight phase, so each stance is
    separate. The belts carry ~±50 N of slow vibration, so the zero level is
    taken locally: the median force over the preceding flight phase (samples
    below `flight_n`, minus 5 ms at each end). Contact is the last time before
    the force passes `gate_n` that it was below that level + `threshold_n`
    (linear sub-sample); toe-off is the first time after the stance that it is
    below it again. Stances without a flight phase before them are skipped.
    Returns (contacts, offs, baselines).
    """
    b, a = butter(2, cutoff_hz / (hz / 2))
    f = filtfilt(b, a, fz_total)
    on = f > gate_n
    rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    fall = np.flatnonzero(~on[1:] & on[:-1]) + 1
    low = f < flight_n
    pad = int(round(0.005 * hz))
    cs, offs, bases = [], [], []
    for r in rise:
        later = fall[fall > r]
        if not len(later) or (later[0] - r) < 0.06 * hz:
            continue
        # Flight phase: the run of `low` samples ending just before this onset.
        k = r - 1
        while k > 0 and not low[k]:
            k -= 1
        end = k
        while k > 0 and low[k]:
            k -= 1
        start = k + 1
        if end - start < int(0.02 * hz) or start == 1:
            continue                                   # no clear flight phase
        seg = f[start + pad:end - pad] if end - start > 4 * pad else f[start:end + 1]
        base = float(np.median(seg))
        thr = base + threshold_n
        j = r
        while j > start and f[j - 1] >= thr:
            j -= 1
        if j <= start:
            continue
        w = (thr - f[j - 1]) / (f[j] - f[j - 1]) if f[j] != f[j - 1] else 0.0
        t = (j - 1 + w) / hz
        if cs and t - cs[-1] < 0.15:
            continue
        # Toe-off: back below the same level after the stance peak.
        e = later[0]
        below = np.flatnonzero(f[e:e + int(0.3 * hz)] < thr)
        o = (e + below[0]) / hz if len(below) else np.nan
        cs.append(t)
        offs.append(o)
        bases.append(base)
    return np.array(cs), np.array(offs), np.array(bases)


@dataclass
class Trial:
    subject: str
    condition: str
    speed_ms: float                    # nominal belt speed from the protocol
    joints: dict[str, np.ndarray]      # "r_hip", "l_knee", ... -> (T, 3) mm, (forward, up, right), 250 Hz
    leg_mm: float                      # sagittal thigh + shank, median over both legs
    contacts_s: np.ndarray             # force-plate initial contacts (steady part only), s from trial start
    contact_side: list[str]
    contact_time_s: np.ndarray         # stance duration per contact
    static_foot_deg: dict[str, float]  # heel->toe inclination at mid-stance (foot flat), per side
    belt_speed_ms: float               # measured: planted foot at zero rotation, lab frame (last 90 s)
    t_steady_s: float                  # start of the steady-speed part
    height_mm: float = float("nan")
    mass_kg: float = float("nan")
    side_mismatch: int = 0             # landings whose first 30 ms load the other foot's belt
    contacts_20n_s: np.ndarray = field(default_factory=lambda: np.array([]))
    belt_speed_windows: list = field(default_factory=list)   # (t_start, speed) per 10 s window

    @property
    def speed_ll(self) -> float:
        return self.speed_ms * 1000.0 / self.leg_mm

    @property
    def duration_s(self) -> float:
        return len(self.joints["r_hip"]) / MARKER_HZ


def _foot_angle(heel: np.ndarray, toe: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(toe[:, 1] - heel[:, 1], toe[:, 0] - heel[:, 0]))


def _at(x: np.ndarray, t_s: float, hz: float = MARKER_HZ) -> np.ndarray:
    f = t_s * hz
    i = int(np.floor(f))
    w = f - i
    return (1 - w) * x[i] + w * x[i + 1]


def _belt_per_stance(joints: dict, stances: list, n: int, hz: float = MARKER_HZ) -> list:
    """Belt speed (m/s) per stance from the planted foot, as [(t_contact, speed)].

    A point on a rigid foot moves at belt speed plus (angular velocity x lever
    arm to the pivot), and the foot keeps rolling through most of stance, so a
    plain mid-stance marker speed reads ~1% low. Instead the heel and toe
    forward velocities over 15-70% of stance are regressed on the foot's
    angular velocity (separate intercepts per marker); the mean intercept is
    the speed with the foot not rotating, i.e. the belt.
    """
    out = []
    for t, s, o in stances:
        if not np.isfinite(o) or o - t < 0.1:
            out.append((t, np.nan))
            continue
        a, b = int(round((t + 0.15 * (o - t)) * hz)), int(round((t + 0.7 * (o - t)) * hz))
        if b + 1 >= n or b - a < 6:
            out.append((t, np.nan))
            continue
        h, to = joints[f"{s[0]}_heel"][a - 1:b + 2], joints[f"{s[0]}_toe"][a - 1:b + 2]
        ang = np.unwrap(np.arctan2(to[:, 1] - h[:, 1], to[:, 0] - h[:, 0]))
        om = np.gradient(ang, 1 / hz)[1:-1]
        vh = np.gradient(h[:, 0], 1 / hz)[1:-1] / 1000.0
        vt = np.gradient(to[:, 0], 1 / hz)[1:-1] / 1000.0
        k = len(om)
        A = np.zeros((2 * k, 3))
        A[:k, 0] = 1
        A[k:, 1] = 1
        A[:, 2] = np.r_[om, om]
        coef = np.linalg.lstsq(A, np.r_[vh, vt], rcond=None)[0]
        out.append((t, -0.5 * (coef[0] + coef[1])))
    return out


def load_trial(path: Path, force_threshold_n: float = 50.0, steady_tol: float = 0.03) -> Trial:
    path = Path(path)
    m = _FILE.search(path.name)
    if not m:
        raise ValueError(f"not a Krumm running trial: {path.name}")
    subject, cond = m.group("subject"), m.group("cond")
    d = _load_mat(path)
    if int(d["fsVicon"]) != int(MARKER_HZ):
        raise ValueError(f"unexpected marker rate {d['fsVicon']}")
    M = d.get("M")
    if M is None or "LASI" not in M._fieldnames:
        # Some trials were exported with foot markers only; the Angles_ file
        # of the same trial window has the full marker set.
        alt = path.with_name("Angles_" + path.name)
        if not alt.exists():
            raise ValueError(f"{path.name}: no pelvis markers and no {alt.name}")
        da = _load_mat(alt)
        if (int(da["i1"]), int(da["in"])) != (int(d["i1"]), int(d["in"])):
            raise ValueError(f"{alt.name} covers a different frame range")
        M = da["M"]
    mk = {n: _to_sagittal_frame(_fill(np.asarray(getattr(M, n)).T)) for n in M._fieldnames}
    n = len(mk["LASI"])

    joints: dict[str, np.ndarray] = {}
    pel = {"R.ASIS": mk["RASI"], "L.ASIS": mk["LASI"], "R.PSIS": mk["RPSI"], "L.PSIS": mk["LPSI"]}
    joints["r_hip"], joints["l_hip"] = _hip_centres(pel)
    for S, s in (("R", "r"), ("L", "l")):
        joints[f"{s}_knee"] = mk[f"{S}KNE"]
        joints[f"{s}_ankle"] = mk[f"{S}ANK"]
        joints[f"{s}_heel"] = mk[f"{S}HEE"]
        joints[f"{s}_toe"] = mk[f"{S}TOE"]

    def seg(a, b):
        return np.linalg.norm((joints[a] - joints[b])[:, :2], axis=1)
    leg_mm = float(np.nanmedian(np.concatenate(
        [seg(f"{s}_hip", f"{s}_knee") + seg(f"{s}_knee", f"{s}_ankle") for s in "rl"])))

    # Contacts from both belts summed (Fz is negative under load). The force
    # arrays start at the first marker frame. Side: the leading foot at contact.
    fs_fp = float(d["fsleftFP"])
    fz = -(np.asarray(d["Fzleft"], dtype=float) + np.asarray(d["Fzright"], dtype=float))
    c50, o50, _b = detect_contacts(fz, fs_fp, threshold_n=force_threshold_n)
    c20, _o, _b = detect_contacts(fz, fs_fp, threshold_n=20.0)
    t_max = (n - 2) / MARKER_HZ
    allc = []
    for t, o in zip(c50, o50):
        if t >= t_max - 0.1:
            continue
        i = int(round(t * MARKER_HZ))
        allc.append((t, "right" if mk["RANK"][i, 0] > mk["LANK"][i, 0] else "left", o))

    per = np.array([(t, v) for t, v in _belt_per_stance(joints, allc, n) if np.isfinite(v)])
    late = per[per[:, 0] > per[-1, 0] - 90.0, 1]
    v_final = float(np.median(late))
    # Steady part: from the first 5 s window whose median is within tol of the final speed.
    t_steady = 0.0
    for t0 in np.arange(0.0, per[-1, 0], 1.0):
        w = per[(per[:, 0] >= t0) & (per[:, 0] < t0 + 5.0), 1]
        if len(w) >= 5 and abs(np.median(w) / v_final - 1) < steady_tol:
            t_steady = float(t0)
            break
    windows = [(float(t0), float(np.median(per[(per[:, 0] >= t0) & (per[:, 0] < t0 + 10), 1])))
               for t0 in np.arange(0.0, per[-1, 0] - 5, 10.0)
               if ((per[:, 0] >= t0) & (per[:, 0] < t0 + 10)).sum() >= 3]

    contacts, sides, durations = [], [], []
    mismatch = 0
    fl, fr = -np.asarray(d["Fzleft"], dtype=float), -np.asarray(d["Fzright"], dtype=float)
    for t, s, o in allc:
        if t < t_steady:
            continue
        # Count landings whose first 30 ms load mostly the other foot's belt.
        i0, i1 = int(t * fs_fp), int((t + 0.03) * fs_fp)
        own, other = (fl, fr) if s == "left" else (fr, fl)
        mismatch += int(own[i0:i1].mean() < other[i0:i1].mean())
        contacts.append(t)
        sides.append(s)
        durations.append(o - t if np.isfinite(o) else np.nan)

    # Foot inclination with the foot flat (40% of stance) stands in for a static trial.
    static_foot = {}
    for s in ("left", "right"):
        ang = []
        for t, ss, dur in zip(contacts, sides, durations):
            if ss != s or not np.isfinite(dur):
                continue
            tt = t + 0.4 * dur
            h, to = _at(joints[f"{s[0]}_heel"], tt), _at(joints[f"{s[0]}_toe"], tt)
            ang.append(np.degrees(np.arctan2(to[1] - h[1], to[0] - h[0])))
        static_foot[s[0]] = float(np.median(ang)) if ang else 0.0

    c20 = c20[c20 >= t_steady]
    return Trial(subject, cond, SPEEDS[cond], joints, leg_mm, np.array(contacts), sides,
                 np.array(durations), static_foot, v_final, t_steady,
                 float(d.get("height", np.nan)), float(d.get("mass", np.nan)), mismatch, c20, windows)


def truth_landings(trial: Trial, lr_delay_s: float = 0.03) -> list[dict]:
    """The overstride measurements read directly at force-plate contact.

    Same definitions as `fukuchi.truth_landings` (sagittal plane, X forward, Y up).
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
            return ({k: _at(j[f"{s}_{k}"], tt)[:2] for k in ("hip", "knee", "ankle", "heel", "toe")},
                    _at(hip_mid, tt)[:2])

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


def to_pose(trial: Trial, fps: float = MARKER_HZ, noise_px: float = 0.0, seed: int = 0,
            t0_s: float | None = None, t1_s: float | None = None) -> PoseSeq:
    """Sagittal projection as a `PoseSeq`, as a camera on the runner's right would see it.

    One millimetre is one pixel. Any fps is allowed: frames are sampled at
    t0 + k/fps by linear interpolation of the 250 Hz markers. noise_px adds
    Gaussian keypoint jitter (1 px = 1 mm). Frame 0 is at t0_s (default: start
    of the steady part), so `PoseSeq` times are offset by t0_s from trial time.
    """
    n = len(trial.joints["r_hip"])
    t0 = trial.t_steady_s if t0_s is None else t0_s
    t1 = (n - 1) / MARKER_HZ if t1_s is None else min(t1_s, (n - 1) / MARKER_HZ)
    ts = np.arange(t0, t1, 1.0 / fps)
    src = ts * MARKER_HZ
    i = np.clip(np.floor(src).astype(int), 0, n - 2)
    w = (src - i)[:, None]
    k = len(ts)
    xy = np.full((k, N_LANDMARKS, 2), np.nan)
    rng = np.random.default_rng(seed)
    for name, xyz in trial.joints.items():
        p = (1 - w) * xyz[i] + w * xyz[i + 1]
        xy[:, LM[name], 0] = p[:, 0]
        xy[:, LM[name], 1] = 2000.0 - p[:, 1]
        if noise_px:
            xy[:, LM[name], :] += rng.normal(0, noise_px, (k, 2))
    vis = np.isfinite(xy).all(axis=2).astype(float)
    return PoseSeq(xy=xy, z=np.zeros((k, N_LANDMARKS)), vis=vis, fps=float(fps),
                   width=4000, height=2000, source=f"{trial.subject}-{trial.condition}")


def trial_files(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).glob("*/*.mat")
                  if _FILE.search(p.name) and not p.name.startswith("Angles_"))
