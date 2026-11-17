"""Running Injury Clinic Kinematic Dataset -> sagittal joint centres for treadmill running.

Dataset: Ferber R, Brett A, Fukuchi RK, Hettinga B, Osis ST. A biomechanical dataset of
1,798 healthy and injured subjects during treadmill walking and running. Sci Data
2024;11:1232, doi:10.1038/s41597-024-04011-7. Data: Figshare+
doi:10.25452/figshare.plus.24255795, CC BY 4.0 (the article itself is CC BY-NC-ND).
See docs/datasets/ric2024.md.

Each session file holds a static trial (`joints`: anatomical markers on the greater
trochanters, femoral epicondyles and malleoli, in some sessions also 1st/5th metatarsal
heads; `neutral`: the segment-cluster markers in the same pose) and treadmill running
with cluster markers only (`running`, at `hz_r`, 200 Hz). File axes: X to the runner's
right, Y up, Z backward; millimetres. Here they are turned into the Fukuchi convention
(X forward, Y up, Z right), with "forward" taken from the belt direction measured on
the planted foot rather than assumed.

Joint centres (no ASIS/PSIS markers exist, so Harrington is not available):
- hip: trochanter marker moved 25% of the inter-trochanter distance medially, the
  dataset's own definition (gait_kinematics.m). Carried on the pelvis cluster; RIC
  carries it on the thigh cluster, which is kept as a quality check.
- knee: epicondyle midpoint carried on the thigh cluster (as fukuchi.py); the same
  point carried on the shank cluster is a quality check.
- ankle: malleolus midpoint carried on the shank cluster.
- heel, toe: the foot is only a heel-counter cluster (most sessions have no MT or toe
  markers), so both are virtual points carried on it: the heel under the cluster at
  its lowest marker's standing height, the toe 150 mm straight ahead of it. Standing
  feet are aligned with the lab's forward axis on a template (RIC's own foot axis
  assumes the same), so heel-toe inclination is foot pitch relative to standing,
  as in fukuchi.py and RIC's FOOT_ANG.

There are no force plates: initial contact comes from `side.analyze_side` on
`to_pose(trial)`.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pose import LM, N_LANDMARKS, PoseSeq

SEGMENTS = ("pelvis", "L_thigh", "R_thigh", "L_shank", "R_shank", "L_foot", "R_foot")
VIRTUAL_FOOT_MM = 150.0
_EMPTY = {"", "null", "n/a", "nan", "no injury", "no injury,no injury"}


# ---------------------------------------------------------------- raw files

def compact(raw: dict) -> dict[str, np.ndarray]:
    """Running part of a session JSON as flat float32 arrays (for np.savez_compressed)."""
    out = {"hz": np.array(float(raw["hz_r"]))}
    for k, v in raw["running"].items():
        out[f"run/{k}"] = np.asarray(v, dtype=np.float32)
    for grp in ("joints", "neutral"):
        for k, v in raw[grp].items():
            out[f"{grp}/{k}"] = np.asarray(v, dtype=np.float64).reshape(3)
    dv = raw.get("dv_r") or {}
    out["dv_r"] = np.array(json.dumps(dv))
    return out


def read_raw(path: Path) -> dict:
    """A session file (.json from the archive, or the .npz written from `compact`)."""
    path = Path(path)
    if path.suffix == ".json":
        with open(path) as fh:
            raw = json.load(fh)
        if not raw.get("running"):
            raise ValueError(f"{path.name}: no running data")
        return {k: v for k, v in compact(raw).items()}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _groups(raw: dict):
    run = {k[4:]: np.asarray(v, dtype=np.float64) for k, v in raw.items() if k.startswith("run/")}
    joints = {k[7:]: v for k, v in raw.items() if k.startswith("joints/")}
    neutral = {k[8:]: v for k, v in raw.items() if k.startswith("neutral/")}
    return run, joints, neutral


# ---------------------------------------------------------------- geometry

def _fill(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation over NaN (or exact-zero) runs no longer than max_gap frames."""
    x = x.copy()
    x[(x == 0).all(axis=1)] = np.nan
    bad = ~np.isfinite(x).all(axis=1)
    if not bad.any() or bad.all():
        return x
    idx = np.arange(len(x))
    edges = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    filled = np.column_stack([np.interp(idx, idx[~bad], x[~bad, c]) for c in range(3)])
    for s, e in zip(starts, ends):
        if e - s <= max_gap and s > 0 and e < len(x):
            x[s:e] = filled[s:e]
    return x


def _carry(static_cluster: np.ndarray, static_point: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Carry a point fixed to a marker cluster into every frame (least-squares rigid fit).

    static_cluster (M, 3), static_point (3,), moving (T, M, 3) -> (T, 3); NaN where any
    cluster marker is missing.
    """
    out = np.full((moving.shape[0], 3), np.nan)
    ok = np.isfinite(moving).all(axis=(1, 2))
    if not ok.any():
        return out
    Q = moving[ok]
    p0 = static_cluster.mean(axis=0)
    q0 = Q.mean(axis=1)
    P = static_cluster - p0
    H = np.einsum("mi,tmj->tij", P, Q - q0[:, None, :])
    U, _S, Vt = np.linalg.svd(H)
    det = np.linalg.det(np.einsum("tji,tkj->tik", Vt, U))
    D = np.tile(np.eye(3), (len(Q), 1, 1))
    D[:, 2, 2] = np.sign(det)
    R = np.einsum("tji,tjk,tlk->til", Vt, D, U)       # R = V D U^T
    out[ok] = np.einsum("tij,j->ti", R, static_point - p0) + q0
    return out


def _belt(feet: list[np.ndarray], hz: float):
    """Backward unit vector (horizontal, file axes) and speed of the planted foot.

    For each foot the cluster centroid's velocity is taken over the frames where the
    centroid is within 10 mm of its lowest level (flat-foot stance), and the median
    over those frames gives the belt's direction and speed.
    """
    vs = []
    for c in feet:
        y = c[:, 1]
        if np.isfinite(y).sum() < 50:
            continue
        low = y < np.nanpercentile(y, 2) + 10.0
        v = np.gradient(c, axis=0) * hz
        vs.append(v[low & np.isfinite(v).all(axis=1)])
    v = np.concatenate(vs) if vs else np.zeros((0, 3))
    if len(v) < 20:
        return np.array([0.0, 0.0, 1.0]), float("nan")
    med = np.median(v, axis=0)
    back = np.array([med[0], 0.0, med[2]])
    back /= np.linalg.norm(back)
    return back, float(np.median(np.einsum("ti,i->t", v, back))) / 1000.0


# ---------------------------------------------------------------- trials

@dataclass
class Trial:
    sub_id: str
    filename: str
    hz: float
    joints: dict[str, np.ndarray]     # "r_hip", "l_knee", ... -> (T, 3) mm; X forward, Y up, Z right
    leg_mm: float                     # sagittal thigh + shank, median over both legs
    belt_speed_ms: float              # backward speed of the planted foot (flat-foot stance)
    heading_deg: float                # belt direction relative to the file's -Z axis
    meta: dict = field(default_factory=dict)   # row of run_data_meta.csv (see read_meta)
    dv: dict = field(default_factory=dict)     # dataset's own descriptive variables, per side
    qc: dict = field(default_factory=dict)

    @property
    def speed_ms(self) -> float:
        """Running speed in the metadata (`speed_r`, from heel-marker kinematics)."""
        return float(self.meta.get("speed_ms", np.nan))

    def speed_ll(self, which: str = "meta") -> float:
        v = self.speed_ms if which == "meta" else self.belt_speed_ms
        return v * 1000.0 / self.leg_mm


def load_trial(path: Path, meta: dict | None = None, max_gap_s: float = 0.1) -> Trial:
    raw = read_raw(path)
    hz = float(raw["hz"])
    run, J, N = _groups(raw)
    run = {k: _fill(v, int(round(max_gap_s * hz))) for k, v in run.items()}

    def cluster(seg):
        names = sorted(k for k in N if k.startswith(seg + "_") and k[len(seg) + 1:].isdigit())
        return np.stack([N[k] for k in names]), np.stack([run[k] for k in names], axis=1)

    cl = {seg: cluster(seg) for seg in SEGMENTS}
    gt_l, gt_r = J["L_hip"], J["R_hip"]
    hip0 = {"L": gt_l + (gt_r - gt_l) / 4, "R": gt_r + (gt_l - gt_r) / 4}
    out: dict[str, np.ndarray] = {}
    qc: dict[str, float] = {}
    for S, s in (("L", "l"), ("R", "r")):
        knee0 = (J[f"{S}_lat_knee"] + J[f"{S}_med_knee"]) / 2
        ankle0 = (J[f"{S}_lat_ankle"] + J[f"{S}_med_ankle"]) / 2
        foot0 = cl[f"{S}_foot"][0]
        c0 = foot0.mean(axis=0)
        heel0 = np.array([c0[0], foot0[:, 1].min(), c0[2]])
        toe0 = heel0 + np.array([0.0, 0.0, -VIRTUAL_FOOT_MM])     # file -Z is forward when standing
        out[f"{s}_hip"] = _carry(cl["pelvis"][0], hip0[S], cl["pelvis"][1])
        out[f"{s}_knee"] = _carry(cl[f"{S}_thigh"][0], knee0, cl[f"{S}_thigh"][1])
        out[f"{s}_ankle"] = _carry(cl[f"{S}_shank"][0], ankle0, cl[f"{S}_shank"][1])
        out[f"{s}_toe"] = _carry(foot0, toe0, cl[f"{S}_foot"][1])
        out[f"{s}_heel"] = _carry(foot0, heel0, cl[f"{S}_foot"][1])
        hip_th = _carry(cl[f"{S}_thigh"][0], hip0[S], cl[f"{S}_thigh"][1])
        knee_sh = _carry(cl[f"{S}_shank"][0], knee0, cl[f"{S}_shank"][1])
        with np.errstate(invalid="ignore"):
            qc[f"{s}_hip_carry_mm"] = float(np.nanmedian(np.linalg.norm(hip_th - out[f"{s}_hip"], axis=1)))
            qc[f"{s}_knee_carry_mm"] = float(np.nanmedian(np.linalg.norm(knee_sh - out[f"{s}_knee"], axis=1)))
        qc[f"{s}_missing_frac"] = float(np.mean(~np.isfinite(np.stack(
            [out[f"{s}_{k}"] for k in ("hip", "knee", "ankle", "heel", "toe")])).any(axis=(0, 2))))

    back, belt = _belt([cl["L_foot"][1].mean(axis=1), cl["R_foot"][1].mean(axis=1)], hz)
    # File axes -> X forward (against the belt), Y up, Z right (= forward x up).
    fwd = -back
    up = np.array([0.0, 1.0, 0.0])
    Rm = np.stack([fwd, up, np.cross(fwd, up)])
    joints = {k: np.einsum("ti,ji->tj", v, Rm) for k, v in out.items()}
    heading = float(np.degrees(np.arctan2(fwd[0], -fwd[2])))
    with np.errstate(invalid="ignore"):
        qc["toe_ahead_mm"] = float(np.nanmedian(np.concatenate(
            [joints[f"{s}_toe"][:, 0] - joints[f"{s}_heel"][:, 0] for s in "lr"])))
        qc["right_is_right_mm"] = float(np.nanmedian(joints["r_hip"][:, 2] - joints["l_hip"][:, 2]))

    def seg(a, b):
        return np.linalg.norm((joints[a] - joints[b])[:, :2], axis=1)
    with np.errstate(invalid="ignore"):
        leg = np.concatenate([seg(f"{s}_hip", f"{s}_knee") + seg(f"{s}_knee", f"{s}_ankle") for s in "rl"])
        leg_mm = float(np.nanmedian(leg))
        # Standing leg length (3D, static markers) for comparison with the running value.
        qc["static_leg_mm"] = float(np.mean([np.linalg.norm(hip0[S] - (J[f"{S}_lat_knee"] + J[f"{S}_med_knee"]) / 2)
                                             + np.linalg.norm((J[f"{S}_lat_knee"] + J[f"{S}_med_knee"]) / 2
                                                              - (J[f"{S}_lat_ankle"] + J[f"{S}_med_ankle"]) / 2)
                                             for S in "LR"]))
    dv = json.loads(str(raw["dv_r"])) if "dv_r" in raw else {}
    p = Path(path)
    return Trial(sub_id=str((meta or {}).get("sub_id", p.stem.split("_")[0])),
                 filename=str((meta or {}).get("filename", p.stem.split("_", 1)[-1] + ".json")),
                 hz=hz, joints=joints, leg_mm=leg_mm, belt_speed_ms=belt, heading_deg=heading,
                 meta=dict(meta or {}), dv=dv, qc=qc)


def to_pose(trial: Trial, fps: float | None = None) -> PoseSeq:
    """Sagittal projection as a `PoseSeq`, as a camera on the runner's right would see it.

    One millimetre is one pixel. fps (default: the capture rate) must divide it.
    """
    fps = fps or trial.hz
    step = int(round(trial.hz / fps))
    if step < 1 or abs(trial.hz / step - fps) > 1e-6:
        raise ValueError(f"fps must divide {trial.hz}")
    n = len(trial.joints["r_hip"][::step])
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    for name, xyz in trial.joints.items():
        p = xyz[::step]
        xy[:, LM[name], 0] = p[:, 0]
        xy[:, LM[name], 1] = 2000.0 - p[:, 1]
    vis = np.isfinite(xy).all(axis=2).astype(float)
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=vis, fps=float(fps),
                   width=4000, height=2000, source=f"ric-{trial.sub_id}-{trial.filename}")


def landing_angles(trial: Trial, t: float, side: str) -> dict:
    """Tibia angle from vertical at time t (s) for one leg, + = ankle ahead of knee (deg)."""
    f = t * trial.hz
    i = int(np.floor(f))
    w = f - i
    s = side[0]
    if i < 0 or i + 1 >= len(trial.joints["r_hip"]):
        return {"tibia_deg": float("nan")}
    k = (1 - w) * trial.joints[f"{s}_knee"][i] + w * trial.joints[f"{s}_knee"][i + 1]
    a = (1 - w) * trial.joints[f"{s}_ankle"][i] + w * trial.joints[f"{s}_ankle"][i + 1]
    return {"tibia_deg": float(np.degrees(np.arctan2(a[0] - k[0], k[1] - a[1])))}


# ---------------------------------------------------------------- metadata

def _num(x: str, lo: float, hi: float) -> float:
    try:
        v = float(x)
    except ValueError:
        return float("nan")
    return v if lo <= v <= hi else float("nan")


def injury_status(row: dict) -> str:
    """'healthy', 'injured', 'conflict' (says no injury but names one) or 'unknown'.

    README rule: uninjured if InjDefn is 'No injury', InjJoint is 'No injury' or empty,
    and SpecInjury is empty ('No injury' there is accepted too).
    """
    d = row["InjDefn"].strip().lower()
    if d == "no injury":
        ok = row["InjJoint"].strip().lower() in _EMPTY and row["SpecInjury"].strip().lower() in _EMPTY
        return "healthy" if ok else "conflict"
    return "unknown" if d == "" else "injured"


def read_meta(path: Path) -> list[dict]:
    """run_data_meta.csv rows with typed fields; implausible numbers become NaN."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            sex = r["Gender"].strip().lower()
            rows.append({
                "sub_id": r["sub_id"].strip(), "filename": r["filename"].strip(),
                "datestring": r["datestring"].strip(),
                "speed_ms": _num(r["speed_r"], 0.5, 8.0),
                "age": _num(r["age"], 10, 100), "height_cm": _num(r["Height"], 120, 220),
                "weight_kg": _num(r["Weight"], 30, 200),
                "sex": sex if sex in ("female", "male") else "unknown",
                "level": r["Level"].strip().lower() or "unknown",
                "status": injury_status(r),
                "inj_joint": r["InjJoint"].strip(), "inj_spec": r["SpecInjury"].strip().lower(),
                "inj_defn": r["InjDefn"].strip(),
            })
    return rows


def member_name(row: dict) -> str:
    """Path of a session file inside ric_data.zip."""
    return f"reformat_data/{row['sub_id']}/{row['filename']}"
