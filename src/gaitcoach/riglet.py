"""Riglet et al. 2024: overground running with a synchronised side-view video, Vicon
mocap and force plates.

Dataset: Riglet L, Delphin C, Claquesin L, et al. "3D motion analysis dataset of
healthy young adult volunteers walking and running on overground and treadmill."
Sci Data 2024;11:556. figshare article 25592865, CC0. See docs/datasets/riglet2024.md.

Layout on disk (members of the figshare zip with the leading "Data_Run_Walk/" cut):

    <root>/<ID>/Session<n>/Overground_Run/Run_<Speed>/Video/Run_<Speed>.avi
    <root>/<ID>/Session<n>/Overground_Run/Run_<Speed>/Post_Process/Run_<Speed><k>.c3d

One AVI covers the whole capture (50 Hz, 644x366, black outside the passes). Each
post-processed C3D is one pass along the walkway, cut out of that capture: its
first frame number (100 Hz, 1-based) places it on the video's timeline, so mocap
frame n is at (n - 1) / 100 s and video frame k at k / 50 s plus a delay that
differs between sessions (0.18-0.50 s seen) and has to be measured per video
(`scripts/validate_riglet.py: estimate_delay`).

Lab axes: X lateral (+X is the runner's right when running towards +Y), Y along
the walkway, Z up; millimetres. The camera stands on the -X side, so passes
towards +Y show the runner's left side moving image-left, passes towards -Y the
right side moving image-right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fukuchi import _hip_centres
from .pose import LM, N_LANDMARKS, PoseSeq

MARKER_HZ = 100.0
FORCE_HZ = 1000.0
VIDEO_FPS = 50.0
# Video frame k shows the instant k / 50 s + delay on the mocap timeline (mocap
# frame n at (n - 1) / 100 s). The delay is not stored in the files and varies by
# session; scripts/validate_riglet.py measures it per video.

# Plate outlines in lab coordinates (FORCE_PLATFORM:CORNERS, identical in every file seen).
PLATES_XY = ((0.0, 400.0, 7.0, 607.0), (0.0, 400.0, -612.0, -12.0))


def read_c3d(path: Path) -> dict:
    """Points, analog channels, events and subject parameters of one C3D file."""
    import c3d

    with open(path, "rb") as fh:
        r = c3d.Reader(fh)
        labels = [s.strip() for s in r.point_labels]
        alabels = [s.strip() for s in r.analog_labels]
        pts, ana = [], []
        for _i, p, a in r.read_frames():
            pts.append(p[:, :3])
            ana.append(a)
        first = int(r.first_frame)
        events = []
        if r.get("EVENT:USED") is not None and r.get("EVENT:TIMES") is not None:
            times = r.get("EVENT:TIMES").float_array.reshape(-1, 2)
            ctx = [s.strip() for s in np.atleast_1d(r.get("EVENT:CONTEXTS").string_array)]
            lab = [s.strip() for s in np.atleast_1d(r.get("EVENT:LABELS").string_array)]
            for (mins, secs), c, l in zip(times, ctx, lab):
                events.append((c, l, float(60.0 * mins + secs)))   # TIMES is (minutes, seconds)
        proc = {}
        grp = r.get("PROCESSING")
        if grp is not None:
            for k, prm in grp.param_items():
                try:
                    proc[k] = float(prm.float_value)
                except Exception:
                    pass
    pts = np.array(pts, dtype=float)
    pts[np.all(pts == 0.0, axis=2)] = np.nan
    ana = np.transpose(np.array(ana, dtype=float), (0, 2, 1)).reshape(-1, len(alabels))
    return {"labels": labels, "points": pts, "analog_labels": alabels, "analog": ana,
            "first_frame": first, "events": events, "processing": proc}


@dataclass
class Trial:
    subject: str
    session: int
    speed: str                        # "Comfortable" or "Fast"
    index: int                        # pass number within the condition
    video: Path
    first_frame: int                  # 1-based mocap frame of joints[...][0] in the capture
    joints: dict[str, np.ndarray]     # lab coordinates, mm, (T, 3) at 100 Hz
    direction: int                    # +1 running towards lab +Y, -1 towards -Y
    leg_mm: float                     # sagittal thigh + shank, median over both legs and all frames
    contacts: list[dict] = field(default_factory=list)   # force-plate initial contacts
    events: list[dict] = field(default_factory=list)     # Vicon foot-strike events (kinematic)
    height_mm: float = float("nan")
    mass_kg: float = float("nan")

    @property
    def t0(self) -> float:
        """Time of joints[...][0] on the capture (and video) timeline, seconds."""
        return (self.first_frame - 1) / MARKER_HZ

    @property
    def t(self) -> np.ndarray:
        return self.t0 + np.arange(len(self.joints["r_hip"])) / MARKER_HZ

    @property
    def near_side(self) -> str:
        """The runner's side facing the camera (camera at lab -X)."""
        return "left" if self.direction > 0 else "right"

    @property
    def speed_ms(self) -> float:
        hip = (self.joints["l_hip"] + self.joints["r_hip"]) / 2
        return float(abs(np.nanmedian(np.diff(hip[:, 1]))) * MARKER_HZ / 1000.0)

    def at(self, name: str, t_s: float | np.ndarray) -> np.ndarray:
        """Joint position at capture time(s) t_s, linearly interpolated; NaN outside the trial."""
        x = self.joints[name]
        f = (np.atleast_1d(t_s) - self.t0) * MARKER_HZ
        out = np.full((len(f), 3), np.nan)
        ok = (f >= 0) & (f <= len(x) - 1)
        for c in range(3):
            out[ok, c] = np.interp(f[ok], np.arange(len(x)), x[:, c])
        return out if np.ndim(t_s) else out[0]


def _contacts(d: dict, joints: dict[str, np.ndarray], threshold_n: float = 50.0) -> list[dict]:
    """Initial contacts from the summed vertical force of both plates.

    A foot that lands across both plates still gives the right onset. A contact is
    marked `clean` when heel and both metatarsal heads are inside the plate area
    at mid-stance, so that no part of the foot touched the floor first.
    """
    lab = d["analog_labels"]
    fz = -(d["analog"][:, lab.index("Force.Fz1")] + d["analog"][:, lab.index("Force.Fz2")])
    fz = np.where(np.isfinite(fz), fz, 0.0)
    on = fz > threshold_n
    rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    fall = np.flatnonzero(~on[1:] & on[:-1]) + 1
    t0 = (d["first_frame"] - 1) / MARKER_HZ
    n = len(joints["r_ankle"])
    out = []
    for r in rise:
        later = fall[fall > r]
        dur = (later[0] - r) / FORCE_HZ if len(later) else np.nan
        if np.isfinite(dur) and dur < 0.08:          # chatter, not a stance
            continue
        # Sub-sample onset: interpolate the threshold crossing.
        a, b = fz[r - 1], fz[r]
        frac = (threshold_n - a) / (b - a) if b != a else 0.0
        t_rel = (r - 1 + frac) / FORCE_HZ
        if out and t_rel + t0 - out[-1]["t"] < 0.15:
            continue
        mid = int(round((t_rel + (dur / 2 if np.isfinite(dur) else 0.05)) * MARKER_HZ))
        if mid >= n:
            continue
        # Side: the foot that is lower and nearer the plates at mid-stance.
        best, best_d = None, np.inf
        for s in "lr":
            p = joints[f"{s}_heel"][mid]
            dd = p[2] + 0.2 * _dist_to_plates(p[0], p[1])
            if dd < best_d:
                best, best_d = s, dd
        foot = [joints[f"{best}_{k}"][mid] for k in ("heel", "mt1", "mt5")]
        clean = all(_dist_to_plates(p[0], p[1]) == 0.0 for p in foot) and np.isfinite(dur)
        out.append({"t": t0 + t_rel, "side": "left" if best == "l" else "right",
                    "contact_time_s": float(dur), "clean": bool(clean)})
    return out


def _dist_to_plates(x: float, y: float) -> float:
    best = np.inf
    for x0, x1, y0, y1 in PLATES_XY:
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        best = min(best, float(np.hypot(dx, dy)))
    return best


def load_trial(c3d_path: Path, joint_hip: str = "harrington") -> Trial:
    """One overground pass. joint_hip: "harrington" (as in the Fukuchi reference) or "cgm"."""
    c3d_path = Path(c3d_path)
    m = re.search(r"([A-Z]{2}\d{3})/Session(\d)/Overground_Run/Run_(\w+?)/Post_Process/Run_\w+?(\d+)\.c3d$",
                  c3d_path.as_posix())
    if not m:
        raise ValueError(f"not an overground-run post-processed file: {c3d_path}")
    subject, session, speed, k = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    video = c3d_path.parents[1] / "Video" / f"Run_{speed}.avi"
    d = read_c3d(c3d_path)
    P = {n: d["points"][:, i] for i, n in enumerate(d["labels"])}

    def mid(a, b):
        return (P[a] + P[b]) / 2

    joints: dict[str, np.ndarray] = {}
    rh, lh = _hip_centres({"R.ASIS": P["RASI"], "L.ASIS": P["LASI"], "R.PSIS": P["RPSI"], "L.PSIS": P["LPSI"]})
    for S, s in (("R", "r"), ("L", "l")):
        joints[f"{s}_hip_harrington"] = rh if s == "r" else lh
        joints[f"{s}_hip_cgm"] = P[f"{S}HJC"]
        joints[f"{s}_hip"] = joints[f"{s}_hip_{joint_hip}"]
        joints[f"{s}_knee"] = P[f"{S}KJC"]
        joints[f"{s}_ankle"] = P[f"{S}AJC"]
        joints[f"{s}_heel"] = P[f"{S}HEE"]
        joints[f"{s}_mt1"] = P[f"{S}FMH"]
        joints[f"{s}_mt5"] = P[f"{S}VMH"]
        joints[f"{s}_toe"] = mid(f"{S}FMH", f"{S}VMH")          # metatarsal heads, as in fukuchi.py
        joints[f"{s}_toe_tip"] = P[f"{S}FootOff"]               # front of the shoe
        joints[f"{s}_shoulder"] = P[f"{S}SJC"]
        joints[f"{s}_elbow"] = P[f"{S}EJC"]
        joints[f"{s}_wrist"] = mid(f"{S}WRA", f"{S}WRB")
    hip = (joints["l_hip"] + joints["r_hip"]) / 2
    direction = 1 if np.nanmedian(np.diff(hip[:, 1])) > 0 else -1

    def seg(a, b):
        return np.linalg.norm((joints[a] - joints[b])[:, 1:], axis=1)     # sagittal = lab Y-Z
    leg = np.concatenate([seg(f"{s}_hip", f"{s}_knee") + seg(f"{s}_knee", f"{s}_ankle") for s in "rl"])

    t0 = (d["first_frame"] - 1) / MARKER_HZ
    events = [{"t": t, "side": c.lower(), "label": l} for c, l, t in d["events"]
              if l == "Foot Strike" and c in ("Left", "Right")]
    events.sort(key=lambda e: e["t"])
    proc = d["processing"]
    return Trial(subject, session, speed, k, video, d["first_frame"], joints, direction,
                 float(np.nanmedian(leg)), _contacts(d, joints), events,
                 proc.get("HEIGHT", np.nan), proc.get("BODYMASS", np.nan))


def trials(root: Path, subject: str | None = None) -> list[Path]:
    """Post-processed overground running C3D files under root, in capture order."""
    pat = f"{subject or '*'}/Session*/Overground_Run/Run_*/Post_Process/Run_*.c3d"

    def key(p: Path):
        k = int(re.search(r"(\d+)\.c3d$", p.name).group(1))
        return (p.parts[-6], p.parts[-5], p.parts[-3], k)
    return sorted(Path(root).glob(pat), key=key)


# ---------------------------------------------------------------- truth values

def sagittal_measures(ic: dict, lr: dict, fwd: int, leg_mm: float) -> dict:
    """Overstride measures from lab points (Y along the walkway, Z up).

    ic / lr: {"hip_mid", "hip", "knee", "ankle"} -> (3,) at initial contact and at
    loading response. fwd: +1 if running towards +Y. Same definitions as
    `side.Step` and `fukuchi.truth_landings`: reach is the ankle ahead of the
    mid-hip in leg lengths, tibia angle is + when the ankle is ahead of the knee,
    knee flexion is 180 minus the hip-knee-ankle angle in the sagittal plane.
    """
    def tibia(c):
        return float(np.degrees(np.arctan2(fwd * (c["ankle"][1] - c["knee"][1]), c["knee"][2] - c["ankle"][2])))

    u, v = (ic["hip"] - ic["knee"])[1:], (ic["ankle"] - ic["knee"])[1:]
    cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return {
        "reach_ic": float(fwd * (ic["ankle"][1] - ic["hip_mid"][1]) / leg_mm),
        "reach_lr": float(fwd * (lr["ankle"][1] - lr["hip_mid"][1]) / leg_mm),
        "tibia_ic_deg": tibia(ic), "tibia_lr_deg": tibia(lr),
        "knee_flex_ic_deg": float(180.0 - np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
    }


def mocap_chain(trial: Trial, side: str, t: float, tilt: float = 0.0) -> dict:
    """Landing-leg joints and mid-hip at capture time t, levelled to the floor."""
    s = side[0]
    c = {k: trial.at(f"{s}_{k}", t) for k in ("hip", "knee", "ankle", "heel", "toe")}
    c["hip_mid"] = (trial.at("l_hip", t) + trial.at("r_hip", t)) / 2
    return {k: level(v, tilt) for k, v in c.items()}


def truth_landing(trial: Trial, t: float, side: str, lr_delay_s: float = 0.03, tilt: float = 0.0) -> dict:
    """Overstride measures from mocap at contact time t (see `sagittal_measures`)."""
    return sagittal_measures(mocap_chain(trial, side, t, tilt), mocap_chain(trial, side, t + lr_delay_s, tilt),
                             trial.direction, trial.leg_mm)


# ---------------------------------------------------------------- camera

_R0 = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])   # looking +X, image right = -Y, down = -Z


@dataclass
class Camera:
    """Pinhole camera, optionally with one radial distortion term and non-square pixels.

    The AVIs are 644 px wide and 366, 286 or 276 rows high depending on the
    session, from a 648x488 sensor: a cropped sensor window, so pixels are
    square and the principal point need not be at the image centre.
    """
    rotvec: np.ndarray        # rotation relative to _R0, radians
    centre: np.ndarray        # camera position, lab mm
    f: float                  # horizontal focal length, px
    aspect: float             # vertical / horizontal pixel scale
    k1: float = 0.0
    cx: float = 322.0
    cy: float = 183.0

    @property
    def R(self) -> np.ndarray:
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(self.rotvec).as_matrix() @ _R0

    def params(self) -> np.ndarray:
        return np.r_[self.rotvec, self.centre, self.f, self.aspect, self.k1, self.cx, self.cy]

    @classmethod
    def from_params(cls, p) -> "Camera":
        return cls(np.asarray(p[:3]), np.asarray(p[3:6]), *(float(v) for v in p[6:11]))

    def project(self, X: np.ndarray) -> np.ndarray:
        """Image coordinates (..., 2) of lab points X (..., 3)."""
        Xc = (np.asarray(X) - self.centre) @ self.R.T
        u, v = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
        d = 1.0 + self.k1 * (u * u + v * v)
        return np.stack([self.cx + self.f * d * u, self.cy + self.f * self.aspect * d * v], axis=-1)

    def to_plane(self, x: np.ndarray, plane_x: np.ndarray) -> np.ndarray:
        """Back-project image points x (N, 2) onto the lab planes X = plane_x (N,): lab points (N, 3)."""
        x = np.atleast_2d(x)
        un = (x[:, 0] - self.cx) / self.f
        vn = (x[:, 1] - self.cy) / (self.f * self.aspect)
        u, v = un.copy(), vn.copy()
        for _ in range(10):
            d = 1.0 + self.k1 * (u * u + v * v)
            u, v = un / d, vn / d
        ray = np.c_[u, v, np.ones_like(u)] @ self.R        # camera -> lab direction
        s = (np.asarray(plane_x) - self.centre[0]) / ray[:, 0]
        return self.centre + s[:, None] * ray


def fit_camera(X: np.ndarray, x: np.ndarray, init: Camera | None = None, fit_k1: bool = False,
               fit_aspect: bool = False, fit_pp: bool = True, f_scale_px: float = 3.0,
               trim: float = 3.0, sensor: tuple[int, int] | None = (648, 488),
               image: tuple[int, int] | None = None) -> tuple[Camera, np.ndarray]:
    """Fit a `Camera` to lab points X (N, 3) and image points x (N, 2).

    Robust: soft-L1 loss, then a refit on the points whose error is within
    `trim` times the median (MediaPipe sometimes shrinks the whole skeleton when
    the head is out of frame; those frames should not steer the camera).
    With `sensor` and `image` sizes, the principal point is kept inside the
    range a cropped sensor window allows (otherwise near-planar data can trade
    it off against rotation).
    Returns the camera and the reprojection error of every input point (px).
    """
    from scipy.optimize import least_squares

    ok = np.isfinite(X).all(axis=1) & np.isfinite(x).all(axis=1)
    cam = init or Camera(np.zeros(3), np.array([-3500.0, -1200.0, 1600.0]), 900.0, 1.0, 0.0, 322.0, 183.0)
    mask = np.array([1, 1, 1, 1, 1, 1, 1, fit_aspect, fit_k1, fit_pp, fit_pp], bool)
    use = ok.copy()
    for _round in range(3):
        p0 = cam.params()
        Xu, xu = X[use], x[use]

        def res(q):
            p = p0.copy()
            p[mask] = q
            return (Camera.from_params(p).project(Xu) - xu).ravel()

        lo = np.full(11, -np.inf)
        hi = np.full(11, np.inf)
        lo[6], hi[6] = 300.0, 3000.0
        if fit_pp and sensor and image:
            for i, (sz, im) in ((9, (sensor[0], image[0])), (10, (sensor[1], image[1]))):
                lo[i], hi[i] = im / 2 - (sz - im) / 2 - 0.5, im / 2 + (sz - im) / 2 + 0.5
        q0 = np.clip(p0[mask], lo[mask] + 1e-6, hi[mask] - 1e-6)
        r = least_squares(res, q0, loss="soft_l1", f_scale=f_scale_px, x_scale="jac",
                          bounds=(lo[mask], hi[mask]))
        p = p0.copy()
        p[mask] = r.x
        cam = Camera.from_params(p)
        e = np.full(len(X), np.nan)
        e[ok] = np.linalg.norm(cam.project(X[ok]) - x[ok], axis=1)
        use = ok & (e < trim * np.nanmedian(e[ok]))
    return cam, e


def floor_tilt(trials: list[Trial]) -> float:
    """Slope of the floor along lab Y, radians, from planted-heel heights in these passes.

    In some sessions the lab Z axis is tilted by up to ~1.2 degrees relative to
    the floor along the walkway (heel markers on a planted foot sit ~100 mm
    higher at one end). Measures are read relative to the floor, as on a
    treadmill.
    """
    Ys, Zs = [], []
    for t in trials:
        heel = np.stack([t.joints["l_heel"], t.joints["r_heel"]])
        sp = np.linalg.norm(np.gradient(heel, axis=1), axis=2) * MARKER_HZ
        m = (sp < 300.0) & (heel[..., 2] < np.nanmin(heel[..., 2]) + 200.0)
        Ys.append(heel[..., 1][m])
        Zs.append(heel[..., 2][m])
    Y, Z = np.concatenate(Ys), np.concatenate(Zs)
    if len(Y) < 20:
        return 0.0
    keep = np.ones(len(Y), bool)
    for _ in range(3):
        c = np.polyfit(Y[keep], Z[keep], 1)
        r = Z - np.polyval(c, Y)
        keep = np.abs(r) < 3 * np.median(np.abs(r[keep])) + 5
    return float(np.arctan(c[0]))


def level(X: np.ndarray, tilt: float) -> np.ndarray:
    """Rotate lab points about the X axis so the floor (slope `tilt` along Y) becomes horizontal."""
    c, s = np.cos(tilt), np.sin(tilt)
    out = np.array(X, dtype=float, copy=True)
    Y, Z = X[..., 1], X[..., 2]
    out[..., 1] = c * Y + s * Z
    out[..., 2] = -s * Y + c * Z
    return out


# ---------------------------------------------------------------- PoseSeq export

_EXPORT = ("hip", "knee", "ankle", "heel", "toe", "shoulder", "elbow", "wrist")


def to_pose(trial: Trial, frames: np.ndarray, camera: "Camera | None" = None,
            delay_s: float = 0.5, width: int = 644, height: int = 366) -> PoseSeq:
    """Mocap joint centres at the instants of the given video frames, as a `PoseSeq`.

    With a `Camera` (from `fit_camera`) the joints are projected into the
    video image, so they can be compared pixel for pixel with MediaPipe. Without
    one, the sagittal plane is drawn as the camera would see it from lab -X
    (image x = -Y, image y = -Z; 1 px = 1 mm, origin shifted to keep it positive).
    The PoseSeq's frame i is video frame frames[i]; fps is the video rate.
    delay_s is the video-to-capture offset of this video (see module docstring).
    """
    frames = np.asarray(frames)
    ts = frames / VIDEO_FPS + delay_s
    n = len(frames)
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    for s in "lr":
        for k in _EXPORT:
            X = trial.at(f"{s}_{k}", ts)
            if camera is not None:
                p = camera.project(X)
            else:
                p = np.c_[4000.0 - X[:, 1], 2000.0 - X[:, 2]]
            xy[:, LM[f"{s}_{k}"], :] = p
    vis = np.isfinite(xy).all(axis=2).astype(float)
    w, h = (width, height) if camera is not None else (8000, 2000)
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=vis, fps=VIDEO_FPS, width=w, height=h,
                   source=f"{trial.subject}-S{trial.session}-{trial.speed}{trial.index}-mocap")
