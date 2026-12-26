"""MediaPipe keypoints from real side-view video against synchronised mocap and
force plates (Riglet et al. 2024, overground running). See docs/validation/riglet.md.

Per video (one subject, session and speed; ~10 passes along the walkway):

1. MediaPipe (same model and thresholds as `pose.extract`) on every non-black
   frame, whole image, cached to data/cache/riglet_<ID>_S<n>_<Speed>.npz.
   `pose.extract` itself is not used for tracking: it assumes the runner stays
   in one place (treadmill) and drops a runner who crosses the frame.
2. Video-to-mocap delay: grid search on how well the mid-hip image x maps onto
   lab Y across passes in both directions (a constant lag shifts the two
   directions opposite ways), refined with the camera fit.
3. Camera: pinhole + non-square pixels + one radial term, fitted to MediaPipe
   ankles, knees, heels and toe tips against the mocap equivalents. Hips are left
   out so that their offset is measured, not absorbed.
4. At every force-plate contact, MediaPipe image points are back-projected onto
   the sagittal plane of the matching mocap joint (depth from mocap), so both are
   in lab millimetres and the overstride measures can be computed identically.
5. Contact timing: `side.py`'s peak-forward-reach + 30 ms rule on the MediaPipe
   image track, matched to force-plate onsets.

    .venv/bin/python -I scripts/validate_riglet.py [--root data/riglet2024] [--subjects AJ026 ...]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from gaitcoach import riglet as R
from gaitcoach.pose import LM, N_LANDMARKS, PoseSeq, _people
from gaitcoach.side import PEAK_TO_CONTACT_S, _contact_time

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "models/pose_landmarker_heavy.task"
CACHE = REPO / "data/cache"
FPS = R.VIDEO_FPS
CAL_JOINTS = ("ankle", "knee", "heel", "toe_tip")
MP_NAME = {"hip": "hip", "knee": "knee", "ankle": "ankle", "heel": "heel", "toe_tip": "toe", "shoulder": "shoulder"}

warnings.filterwarnings("ignore", category=RuntimeWarning)


@contextlib.contextmanager
def quiet_stderr():
    """MediaPipe writes its logs straight to file descriptor 2."""
    fd = os.dup(2)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(fd, 2)
            os.close(fd)


def track(video: Path) -> PoseSeq:
    """MediaPipe PoseLandmarker on every non-black frame of the whole image."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO,
        num_poses=1, min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3)
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    z = np.full((n, N_LANDMARKS), np.nan)
    vis = np.zeros((n, N_LANDMARKS))
    import time
    t0, k = time.perf_counter(), 0
    with quiet_stderr(), vision.PoseLandmarker.create_from_options(opts) as lm:
        for i in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            if fr.mean() < 5:                      # black between passes
                continue
            k += 1
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(i * 1000 / FPS))
            ppl = _people(res, W, H)
            if ppl:
                xy[i], z[i], vis[i] = ppl[0]
    cap.release()
    return PoseSeq(xy=xy, z=z, vis=vis, fps=FPS, width=W, height=H, source=str(video),
                   throughput_fps=k / max(1e-9, time.perf_counter() - t0))


def load_pose(video: Path, key: str) -> PoseSeq:
    path = CACHE / f"riglet_{key}.npz"
    if path.exists():
        return PoseSeq.load(path)
    pose = track(video)
    CACHE.mkdir(parents=True, exist_ok=True)
    pose.save(path)
    return pose


# ------------------------------------------------------------------ alignment

def mp_at(pose: PoseSeq, name: str, k: float, min_vis: float = 0.0) -> np.ndarray:
    """MediaPipe image point at fractional video frame k (NaN unless both neighbours exist)."""
    i = int(np.floor(k))
    if i < 0 or i + 1 >= pose.n_frames:
        return np.full(2, np.nan)
    a, b = pose.xy[i, LM[name]], pose.xy[i + 1, LM[name]]
    if min(pose.vis[i, LM[name]], pose.vis[i + 1, LM[name]]) < min_vis:
        return np.full(2, np.nan)
    w = k - i
    return (1 - w) * a + w * b


def estimate_delay(pose: PoseSeq, trials: list[R.Trial]) -> float:
    """Lag that best maps the MediaPipe mid-hip image x onto mocap lab Y over all passes."""
    hipx = (pose.pt("l_hip")[:, 0] + pose.pt("r_hip")[:, 0]) / 2
    tracked = np.flatnonzero(np.isfinite(hipx))

    def cost(d):
        Y, x = [], []
        for t in trials:
            k0 = (t.t0 - d) * FPS
            fr = tracked[(tracked >= k0) & (tracked <= k0 + len(t.t) / 2)]
            H = (t.at("l_hip", fr / FPS + d) + t.at("r_hip", fr / FPS + d)) / 2
            ok = np.isfinite(H).all(axis=1)
            Y.append(H[ok, 1])
            x.append(hipx[fr][ok])
        Y, x = np.concatenate(Y), np.concatenate(x)
        if len(Y) < 50:
            return np.inf
        A = np.c_[np.ones_like(Y), Y, Y ** 2]
        r = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
        return float(np.median(np.abs(r)))

    # 1) Where are the passes? Maximise the number of tracked frames that fall
    #    inside a pass, over +-10 min (some AVIs start long before the capture).
    wins = np.array([(t.t0, t.t[-1]) for t in trials])
    grid = np.arange(-600.0, 600.0, 0.02)
    cover = np.zeros(len(grid))
    for a, b in wins:
        lo = np.searchsorted(tracked, (a - grid) * FPS)
        hi = np.searchsorted(tracked, (b - grid) * FPS, side="right")
        cover += hi - lo
    top = grid[cover >= 0.9 * cover.max()]
    centre = float(np.median(top[np.abs(top - grid[int(np.argmax(cover))]) < 1.0]))
    # 2) Refine: the lag at which a camera fitted to the label-free mid-ankle,
    #    mid-knee, mid-heel and mid-toe fits best. Fast motion of the feet makes
    #    this sharp (a 20 ms error moves a swinging foot by ~30 px).
    def cam_cost(d):
        X, x, _ = correspondences(pose, trials, d, CAL_JOINTS)
        if len(X) < 50:
            return np.inf
        init = R.Camera(np.zeros(3), np.array([-3500.0, -1200.0, 1600.0]), 900.0, 1.0, 0.0,
                        pose.width / 2, pose.height / 2)
        _c, e = R.fit_camera(X, x, init=init, image=(pose.width, pose.height))
        return float(np.nanmedian(e))

    coarse = np.arange(centre - 0.6, centre + 0.6, 0.02)
    d0 = coarse[int(np.argmin([cam_cost(d) for d in coarse]))]
    fine = np.arange(d0 - 0.018, d0 + 0.0181, 0.003)
    return float(fine[int(np.argmin([cam_cost(d) for d in fine]))])


def correspondences(pose, trials, delay, joints, cam=None):
    """Lab points and MediaPipe image points for camera fitting.

    Without a camera, left and right are averaged (labels from a side view are
    unreliable). With one, each frame's MediaPipe left/right labels are matched
    to the mocap legs by reprojection error.
    """
    X, x, J = [], [], []
    for t in trials:
        k0 = int(np.ceil((t.t0 - delay) * FPS))
        frames = np.arange(k0, k0 + len(t.t) // 2)
        frames = frames[(frames >= 0) & (frames < pose.n_frames)]
        ts = frames / FPS + delay
        for j in joints:
            m = MP_NAME[j]
            A = {s: t.at(f"{s}_{j}", ts) for s in "lr"}
            q = {s: pose.xy[frames, LM[f"{s}_{m}"]] for s in "lr"}
            v = {s: pose.vis[frames, LM[f"{s}_{m}"]] for s in "lr"}
            if cam is None:
                Xs, qs, ok = (A["l"] + A["r"]) / 2, (q["l"] + q["r"]) / 2, np.minimum(v["l"], v["r"]) > 0.5
                pairs = [(Xs, qs, ok)]
            else:
                pl, pr = cam.project(A["l"]), cam.project(A["r"])
                direct = np.linalg.norm(q["l"] - pl, axis=1) + np.linalg.norm(q["r"] - pr, axis=1)
                swap = np.linalg.norm(q["l"] - pr, axis=1) + np.linalg.norm(q["r"] - pl, axis=1)
                sw = swap < direct
                ql = np.where(sw[:, None], q["r"], q["l"])
                qr = np.where(sw[:, None], q["l"], q["r"])
                vl = np.where(sw, v["r"], v["l"])
                vr = np.where(sw, v["l"], v["r"])
                pairs = [(A["l"], ql, vl > 0.5), (A["r"], qr, vr > 0.5)]
            for Xs, qs, ok in pairs:
                ok = ok & np.isfinite(Xs).all(axis=1) & np.isfinite(qs).all(axis=1) \
                    & (qs[:, 0] > 3) & (qs[:, 0] < pose.width - 3) & (qs[:, 1] > 3) & (qs[:, 1] < pose.height - 3)
                X.append(Xs[ok])
                x.append(qs[ok])
                J += [j] * int(ok.sum())
    return np.concatenate(X), np.concatenate(x), np.array(J)


CAM_OPTS = {"fit_aspect": False, "fit_k1": False, "fit_pp": True, "image": None}
# Force-plate outline (lab X, Y; Z = 0) and where its corners appear in the image,
# read by eye from a 4x zoom of the background (+-2 px), per sensor window height.
# Used as fixed anchors so that the camera's distance and pitch come from the
# floor, not only from MediaPipe's leg points.
PLATE_LAB = np.array([[400, 607, 0], [400, -612, 0], [0, -612, 0], [0, 607, 0]], float)
PLATE_PX: dict[int, np.ndarray] = {366: np.array([[176, 246], [430, 266], [416, 304], [135, 276]], float)}
PLATE_WEIGHT = 0   # copies of each corner in the fit (0 = check only)
# A video counts as tracked when the fitted camera reproduces MediaPipe's ankles
# and knees to within this median error. Above it MediaPipe is mostly tracking
# something else (blurred, head and torso out of frame).
MAX_CAL_ERR_PX = 12.0


def calibrate(videos):
    """One camera for a session (the camera does not move between the speed
    conditions) and a refined delay per video. videos: list of (pose, trials, delay)."""
    pose0 = videos[0][0]
    CAM_OPTS["image"] = (pose0.width, pose0.height)

    plates = PLATE_PX.get(pose0.height) if PLATE_WEIGHT else None

    def pooled(delays, cam=None):
        parts = [correspondences(p, t, d, CAL_JOINTS, cam) for (p, t, _), d in zip(videos, delays)]
        if plates is not None:
            parts.append((np.repeat(PLATE_LAB, PLATE_WEIGHT, axis=0), np.repeat(plates, PLATE_WEIGHT, axis=0),
                          np.array(["plate"] * 4 * PLATE_WEIGHT)))
        return (np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]),
                np.concatenate([q[2] for q in parts]))

    delays = [d for _, _, d in videos]
    X, x, _ = pooled(delays)
    init = R.Camera(np.zeros(3), np.array([-3500.0, -1200.0, 1600.0]), 900.0, 1.0, 0.0,
                    pose0.width / 2, pose0.height / 2)
    cam, _ = R.fit_camera(X, x, init=init, **CAM_OPTS)
    for _round in range(2):
        for i, (pose, trials, _d) in enumerate(videos):
            best = None
            for d in np.arange(delays[i] - 0.016, delays[i] + 0.0161, 0.002):
                Xi, xi, _J = correspondences(pose, trials, d, CAL_JOINTS, cam)
                m = float(np.median(np.linalg.norm(cam.project(Xi) - xi, axis=1)))
                if best is None or m < best[0]:
                    best = (m, d)
            delays[i] = best[1]
        X, x, J = pooled(delays, cam)
        cam, e = R.fit_camera(X, x, init=cam, **CAM_OPTS)
    errs = []
    for (pose, trials, _d), d in zip(videos, delays):
        Xi, xi, Ji = correspondences(pose, trials, d, CAL_JOINTS, cam)
        ei = np.linalg.norm(cam.project(Xi) - xi, axis=1)
        errs.append({j: float(np.median(ei[Ji == j])) for j in CAL_JOINTS})
        if pose0.height in PLATE_PX:
            errs[-1]["plate_corners"] = float(np.max(np.linalg.norm(cam.project(PLATE_LAB) - PLATE_PX[pose0.height], axis=1)))
    return cam, delays, errs


# ------------------------------------------------------------------ per landing

def mp_chain_lab(pose, cam, trial, k, t, tilt, label_of):
    """MediaPipe hip/knee/ankle of both labels at video frame k, back-projected to lab mm.

    label_of maps MediaPipe label -> mocap side (from matching the ankles), and
    each point goes onto the sagittal plane of its matching mocap joint.
    """
    out = {}
    for lab in "lr":
        side = label_of[lab]
        c = {}
        for j in ("hip", "knee", "ankle"):
            q = mp_at(pose, f"{lab}_{j}", k)
            plane = trial.at(f"{side}_{j}", t)[0]
            c[j] = R.level(cam.to_plane(q[None], np.array([plane]))[0], tilt) if np.isfinite(q).all() else np.full(3, np.nan)
        out[side] = c
    return out


def match_labels(pose, cam, trial, k, t):
    """Which mocap leg each MediaPipe label is, by ankle and knee image distance."""
    pr = {s: cam.project(np.stack([trial.at(f"{s}_ankle", t), trial.at(f"{s}_knee", t)])) for s in "lr"}
    q = {s: np.stack([mp_at(pose, f"{s}_ankle", k), mp_at(pose, f"{s}_knee", k)]) for s in "lr"}
    direct = np.nansum(np.linalg.norm(q["l"] - pr["l"], axis=1) + np.linalg.norm(q["r"] - pr["r"], axis=1))
    swap = np.nansum(np.linalg.norm(q["l"] - pr["r"], axis=1) + np.linalg.norm(q["r"] - pr["l"], axis=1))
    return {"l": "r", "r": "l"} if swap < direct else {"l": "l", "r": "r"}


def video_leg_lengths(pose, cam, trials, delay):
    """Per-frame back-projected thigh and shank lengths (mm) of both legs over all passes."""
    th, sh = [], []
    for t in trials:
        k0 = int(np.ceil((t.t0 - delay) * FPS))
        for k in range(k0, k0 + len(t.t) // 2 - 1):
            tt = k / FPS + delay
            if not np.isfinite(t.at("l_hip", tt)).all() or k + 1 >= pose.n_frames:
                continue
            lab = match_labels(pose, cam, t, k, tt)
            ch = mp_chain_lab(pose, cam, t, k, tt, 0.0, lab)
            for s in "lr":
                c = ch[s]
                th.append(np.linalg.norm((c["hip"] - c["knee"])[1:]))
                sh.append(np.linalg.norm((c["knee"] - c["ankle"])[1:]))
    return np.array(th), np.array(sh)


def leading_reach_series(pose, trial, delay, fwd_img):
    """Pipeline-style forward reach of the leading ankle from the mid-hip, image px, per video frame."""
    k0 = int(np.floor((trial.t0 - delay) * FPS)) - 5
    frames = np.arange(max(0, k0), min(pose.n_frames, k0 + len(trial.t) // 2 + 10))
    hip = (pose.xy[frames, LM["l_hip"]] + pose.xy[frames, LM["r_hip"]]) / 2
    legs = []
    for s in "lr":
        a, kn, h = (pose.xy[frames, LM[f"{s}_{j}"]] for j in ("ankle", "knee", "hip"))
        thigh, shank = np.linalg.norm(h - kn, axis=1), np.linalg.norm(kn - a, axis=1)
        legs.append((fwd_img * (a[:, 0] - hip[:, 0]), thigh + shank))
    return frames, legs


def detect_contacts(pose, trial, delay, fwd_img, leg_px):
    """side.py's rule (peak forward reach + 30 ms) on one pass; capture times in seconds."""
    frames, legs = leading_reach_series(pose, trial, delay, fwd_img)
    ok = [np.isfinite(f) & (L > 0.6 * leg_px) & (L < 1.4 * leg_px) for f, L in legs]
    fwd = np.stack([np.where(o, f / leg_px, -np.inf) for (f, _L), o in zip(legs, ok)])
    anyok = np.isfinite(fwd).any(axis=0)
    f = np.where(anyok, fwd.max(axis=0), np.nan)
    good = np.isfinite(f)
    if good.sum() < 8:
        return []
    idx = np.arange(len(f))
    ff = np.interp(idx, idx[good], f[good])
    peaks, _ = find_peaks(ff, distance=10, prominence=0.15)
    out = []
    for p in peaks:
        if p < 1 or p + 1 >= len(f) or not (good[p - 1] and good[p] and good[p + 1]):
            continue
        tc = _contact_time(f, int(p), 0.0, "peak_delay", FPS, 0.0, PEAK_TO_CONTACT_S)
        out.append((frames[0] + tc) / FPS + delay)
    return out


def evaluate_video(pose, trials, label, cam, delay, delay0, cal_err):
    tilt = R.floor_tilt(trials)
    th, sh = video_leg_lengths(pose, cam, trials, delay)
    ok = np.isfinite(th) & np.isfinite(sh)
    mt, ms = np.median(th[ok]), np.median(sh[ok])
    valid = ok & (th > 0.6 * mt) & (th < 1.4 * mt) & (sh > 0.6 * ms) & (sh < 1.4 * ms)
    mp_leg = float(np.median((th + sh)[valid]))
    mp_thigh, mp_shank = float(np.median(th[valid])), float(np.median(sh[valid]))
    mocap_leg = float(np.median([t.leg_mm for t in trials]))

    def seg(t, a, b):
        return float(np.nanmedian(np.linalg.norm((t.joints[a] - t.joints[b])[:, 1:], axis=1)))
    mocap_thigh = float(np.median([np.mean([seg(t, f"{s}_hip", f"{s}_knee") for s in "lr"]) for t in trials]))
    mocap_shank = float(np.median([np.mean([seg(t, f"{s}_knee", f"{s}_ankle") for s in "lr"]) for t in trials]))
    info = {"video": label, "delay_s": delay, "delay_coarse_s": delay0, "tilt_deg": float(np.degrees(tilt)),
            "camera": {"f": cam.f, "aspect": cam.aspect, "k1": cam.k1, "cx": cam.cx, "cy": cam.cy,
                       "centre": cam.centre.tolist(), "rotvec_deg": np.degrees(cam.rotvec).tolist()},
            "cal_err_px": cal_err, "mp_leg_mm": mp_leg, "mocap_leg_mm": mocap_leg,
            "leg_ratio": mp_leg / mocap_leg, "thigh_ratio": mp_thigh / mocap_thigh,
            "shank_ratio": mp_shank / mocap_shank, "valid_leg_frac": float(valid.mean()),
            "mm_per_px": float(np.median(np.abs(np.diff([cam.to_plane(np.array([[300.0 + d, 200.0]]), np.array([300.0]))[0][1] for d in (0, 1)]))))}
    landings, timing = [], []
    mp_leg_px = float(np.nanmedian(np.concatenate([
        np.linalg.norm(pose.pt(f"{s}_hip") - pose.pt(f"{s}_knee"), axis=1)
        + np.linalg.norm(pose.pt(f"{s}_knee") - pose.pt(f"{s}_ankle"), axis=1) for s in "lr"])))
    for t in trials:
        fwd_img = -t.direction                     # +Y appears moving image-left
        fp = [c for c in t.contacts if c["clean"]]
        det = detect_contacts(pose, t, delay, fwd_img, mp_leg_px)
        # The same rule on mocap joints projected into this camera at 50 Hz:
        # separates the method's own error from MediaPipe's.
        k0 = int(np.ceil((t.t0 - delay) * FPS))
        frames = np.arange(max(0, k0), min(pose.n_frames, k0 + len(t.t) // 2))
        mpose = R.to_pose(t, frames, camera=cam, delay_s=delay, width=pose.width, height=pose.height)
        full = PoseSeq(np.full_like(pose.xy, np.nan), pose.z, np.zeros_like(pose.vis), FPS, pose.width, pose.height)
        full.xy[frames] = mpose.xy
        det_mocap = detect_contacts(full, t, delay, fwd_img, float(np.nanmedian(
            [np.linalg.norm(mpose.pt(f"{s}_hip") - mpose.pt(f"{s}_knee"), axis=1)
             + np.linalg.norm(mpose.pt(f"{s}_knee") - mpose.pt(f"{s}_ankle"), axis=1) for s in "lr"])))
        for c in fp:
            near = [d for d in det if abs(d - c["t"]) < 0.1]
            nm = [d for d in det_mocap if abs(d - c["t"]) < 0.1]
            timing.append({"video": label, "trial": t.index, "fp_t": c["t"],
                           "dt_ms": (min(near, key=lambda d: abs(d - c["t"])) - c["t"]) * 1e3 if near else np.nan,
                           "dt_mocap_ms": (min(nm, key=lambda d: abs(d - c["t"])) - c["t"]) * 1e3 if nm else np.nan})
        for c in t.contacts:
            tc, side = c["t"], c["side"][0]
            row = {"video": label, "subject": t.subject, "speed": t.speed, "trial": t.index, "t": tc,
                   "side": c["side"], "clean": c["clean"], "near_side": t.near_side[0] == side,
                   "speed_ms": t.speed_ms, "tracked": False}
            truth = R.truth_landing(t, tc, side, tilt=tilt)
            row.update({f"truth_{k}": v for k, v in truth.items()})
            # Same reach with the CGM (Vicon) hip centre instead of Harrington, for context.
            hm_cgm = R.level((t.at("l_hip_cgm", tc) + t.at("r_hip_cgm", tc)) / 2, tilt)
            row["truth_reach_ic_cgm_hip"] = float(t.direction * (R.level(t.at(f"{side}_ankle", tc), tilt)[1] - hm_cgm[1]) / t.leg_mm)
            chains = []
            for dt in (0.0, 0.03):
                tt = tc + dt
                k = (tt - delay) * FPS
                lab = match_labels(pose, cam, t, k, tt)
                ch = mp_chain_lab(pose, cam, t, k, tt, tilt, lab)
                mc = {s: R.mocap_chain(t, s, tt, tilt) for s in "lr"}
                chains.append((ch, mc, k, lab))
            (ch_ic, mc_ic, k_ic, lab_ic), (ch_lr, _mc_lr, _k, _l) = chains
            if not all(np.isfinite(ch_ic[s][j]).all() and np.isfinite(ch_lr[s][j]).all() for s in "lr" for j in ("hip", "knee", "ankle")):
                landings.append(row)
                continue
            row["tracked"] = True
            ic = dict(ch_ic[side], hip_mid=(ch_ic["l"]["hip"] + ch_ic["r"]["hip"]) / 2)
            lr = dict(ch_lr[side], hip_mid=(ch_lr["l"]["hip"] + ch_lr["r"]["hip"]) / 2)
            m = R.sagittal_measures(ic, lr, t.direction, mp_leg)
            m_mocapleg = R.sagittal_measures(ic, lr, t.direction, t.leg_mm)
            row.update({f"mp_{k}": v for k, v in m.items()})
            row["mp_reach_ic_mocapleg"] = m_mocapleg["reach_ic"]
            # Swap one point at a time into the mocap chain: the reach error due to
            # MediaPipe's mid-hip alone (vs the Harrington mid-hip), and to its ankle alone.
            mc = mc_ic[side]
            row["d_reach_hip_only"] = float(t.direction * (mc["hip_mid"][1] - ic["hip_mid"][1]) / t.leg_mm)
            row["d_reach_ankle_only"] = float(t.direction * (ic["ankle"][1] - mc["ankle"][1]) / t.leg_mm)
            row["d_reach_leg_only"] = float(truth["reach_ic"] * (t.leg_mm / mp_leg - 1.0))
            # Per-joint sagittal offsets (forward, up), mm, MediaPipe minus mocap.
            fw = t.direction
            mc_mid = (mc_ic["l"]["hip_mid"])
            for j, a, b in (("hip_mid", ic["hip_mid"], mc_mid), ("hip", ic["hip"], mc_ic[side]["hip"]),
                            ("knee", ic["knee"], mc_ic[side]["knee"]), ("ankle", ic["ankle"], mc_ic[side]["ankle"])):
                row[f"off_{j}_fwd_mm"] = float(fw * (a[1] - b[1]))
                row[f"off_{j}_up_mm"] = float(a[2] - b[2])
            # Validity as side.py would judge it (segment lengths vs this video's medians).
            def seglen(c, a, b):
                return np.linalg.norm((c[a] - c[b])[1:])
            tr, sr = seglen(ic, "hip", "knee") / mt, seglen(ic, "knee", "ankle") / ms
            row["valid_side_py"] = bool(0.6 < tr < 1.4 and 0.6 < sr < 1.4)
            row["valid_strict"] = bool(0.8 < tr < 1.2 and 0.8 < sr < 1.2)
            # Anatomically plausible chain: MediaPipe thigh/shank within 15% of the
            # runner's own mocap ratio. Fails when the skeleton has shrunk towards
            # the feet (head out of frame), which drops the hips by 10-20 cm.
            mts = seglen(ic, "hip", "knee") / seglen(ic, "knee", "ankle")
            mcs = seglen(mc_ic[side], "hip", "knee") / seglen(mc_ic[side], "knee", "ankle")
            row["thigh_shank_rel"] = float(mts / mcs)
            row["plausible"] = bool(0.85 < mts / mcs < 1.15)
            # Pipeline view: is the MediaPipe leading ankle the landing leg?
            lead = max("lr", key=lambda L: fwd_img * mp_at(pose, f"{L}_ankle", k_ic)[0])
            row["lead_is_landing_leg"] = lab_ic[lead] == side
            landings.append(row)
    return info, landings, timing


def summarise(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if not len(v):
        return "n/a"
    p = np.percentile(v, [50, 10, 90])
    return f"{p[0]:+.3f} ({p[1]:+.3f} to {p[2]:+.3f}), n={len(v)}"


def report(infos, landings, timing):
    print("\n=== per video ===")
    for i in infos:
        print(f"{i['video']:24s} delay {i['delay_s']:+.3f}s tilt {i['tilt_deg']:+.2f}deg aspect {i['camera']['aspect']:.3f} "
              f"f {i['camera']['f']:.0f} k1 {i['camera']['k1']:+.2f} pp ({i['camera']['cx']:.0f},{i['camera']['cy']:.0f}) | cal err px " +
              " ".join(f"{k} {v:.1f}" for k, v in i["cal_err_px"].items()) +
              f" | {i['mm_per_px']:.1f} mm/px | leg ratio {i['leg_ratio']:.3f} thigh {i['thigh_ratio']:.3f} "
              f"shank {i['shank_ratio']:.3f} valid {i['valid_leg_frac']:.2f}")
    L = [r for r in landings]
    print(f"\nvideos usable {sum(i['usable'] for i in infos)}/{len(infos)}: "
          + ", ".join(i["video"] for i in infos if i["usable"]))
    print(f"force-plate contacts {len(L)}, clean {sum(r['clean'] for r in L)}, in usable videos "
          f"{sum(r['usable_video'] for r in L)}, clean+usable+tracked {sum(r['clean'] and r['usable_video'] and r['tracked'] for r in L)}")
    tr = [r for r in L if r["tracked"] and r["usable_video"]]
    timing = [x for x in timing if x["usable_video"]]
    infos = [i for i in infos if i["usable"]]
    sets = {
        "clean, tracked": [r for r in tr if r["clean"]],
        "clean, side.py-valid": [r for r in tr if r["clean"] and r["valid_side_py"]],
        "clean, strict-valid": [r for r in tr if r["clean"] and r["valid_strict"]],
        "clean, plausible chain": [r for r in tr if r["clean"] and r["plausible"]],
    }
    keys = [("reach_ic", "reach_ic", 1), ("reach_lr", "reach_lr", 1), ("tibia_lr_deg", "tibia_lr_deg", 1),
            ("tibia_ic_deg", "tibia_ic_deg", 1), ("knee_flex_ic_deg", "knee_flex_ic_deg", 1)]
    out = {}
    for name, S in sets.items():
        print(f"\n--- {name}: {len(S)} landings, {len({r['subject'] for r in S})} runners ---")
        out[name] = {}
        for k, _, _ in keys:
            d = [r[f"mp_{k}"] - r[f"truth_{k}"] for r in S]
            by = defaultdict(list)
            for r, x in zip(S, d):
                by[r["subject"]].append(x)
            runner = [np.median(v) for v in by.values()]
            print(f"{k:18s} landings {summarise(d)} | runner medians {summarise(runner)}")
            out[name][k] = {"landings": d, "runners": runner}
        d = [r["mp_reach_ic_mocapleg"] - r["truth_reach_ic"] for r in S]
        by = defaultdict(list)
        for r, x in zip(S, d):
            by[r["subject"]].append(x)
        print(f"{'reach_ic (mocap leg)':18s} landings {summarise(d)} | runner medians {summarise([np.median(v) for v in by.values()])}")
        out[name]["reach_ic_mocapleg"] = {"landings": d, "runners": [np.median(v) for v in by.values()]}
        print(f"truth reach CGM hip minus Harrington hip: {summarise([r['truth_reach_ic_cgm_hip'] - r['truth_reach_ic'] for r in S])}")
        for k, lab in (("d_reach_hip_only", "MediaPipe mid-hip vs Harrington"), ("d_reach_ankle_only", "MediaPipe ankle vs AJC"),
                       ("d_reach_leg_only", "MediaPipe leg length")):
            by = defaultdict(list)
            for r in S:
                by[r["subject"]].append(r[k])
            print(f"reach error from {lab:32s} landings {summarise([r[k] for r in S])} | runner medians {summarise([np.median(v) for v in by.values()])}")
            out[name][k] = {"landings": [r[k] for r in S], "runners": [np.median(v) for v in by.values()]}
        for j in ("hip_mid", "hip", "knee", "ankle"):
            print(f"offset {j:8s} fwd mm {summarise([r[f'off_{j}_fwd_mm'] for r in S])} | up mm {summarise([r[f'off_{j}_up_mm'] for r in S])}")
        for sp in ("Comfortable", "Fast"):
            s2 = [r for r in S if r["speed"] == sp]
            print(f"  {sp:11s} reach_ic {summarise([r['mp_reach_ic'] - r['truth_reach_ic'] for r in s2])}"
                  f" tibia_lr {summarise([r['mp_tibia_lr_deg'] - r['truth_tibia_lr_deg'] for r in s2])}")
        for ns in (True, False):
            s2 = [r for r in S if r["near_side"] == ns]
            print(f"  {'near' if ns else 'far ':4s} leg   reach_ic {summarise([r['mp_reach_ic'] - r['truth_reach_ic'] for r in s2])}"
                  f" tibia_lr {summarise([r['mp_tibia_lr_deg'] - r['truth_tibia_lr_deg'] for r in s2])}"
                  f" knee {summarise([r['mp_knee_flex_ic_deg'] - r['truth_knee_flex_ic_deg'] for r in s2])}")
        print(f"  leading MediaPipe ankle is the landing leg: {np.mean([r['lead_is_landing_leg'] for r in S]):.2f}")
        print(f"  truth reach_ic {summarise([r['truth_reach_ic'] for r in S])}, speed {summarise([r['speed_ms'] for r in S])}")
    print("\nleg-length ratio MediaPipe/mocap per video:", summarise([i["leg_ratio"] for i in infos]),
          "thigh", summarise([i["thigh_ratio"] for i in infos]), "shank", summarise([i["shank_ratio"] for i in infos]))
    dt = [x["dt_ms"] for x in timing]
    found = np.isfinite(dt)
    by = defaultdict(list)
    for x in timing:
        if np.isfinite(x["dt_ms"]):
            by[x["video"].split("_")[0]].append(x["dt_ms"])
    print(f"\ncontact timing (peak + 30 ms on the MediaPipe track) vs force plate: found {found.sum()}/{len(dt)}; "
          f"error ms {summarise(dt)}; runner medians {summarise([np.median(v) for v in by.values()])}")
    dm = [x["dt_mocap_ms"] for x in timing]
    print(f"same rule on projected mocap at 50 Hz: found {int(np.isfinite(dm).sum())}/{len(dm)}; error ms {summarise(dm)}")
    both = [(x["dt_ms"], x["dt_mocap_ms"]) for x in timing if np.isfinite(x["dt_ms"]) and np.isfinite(x["dt_mocap_ms"])]
    print(f"MediaPipe minus mocap detection, same contacts: {summarise([a - b for a, b in both])}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data/riglet2024")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--out", type=Path, default=CACHE / "riglet_results.json")
    ap.add_argument("--aspect", action="store_true", help="fit a vertical pixel scale (default: square pixels)")
    ap.add_argument("--k1", action="store_true", help="fit one radial distortion term")
    ap.add_argument("--centred", action="store_true", help="principal point fixed at the image centre")
    ap.add_argument("--plate-weight", type=int, default=PLATE_WEIGHT,
                    help="copies of each force-plate corner in the camera fit (0: check only)")
    args = ap.parse_args()
    globals()["PLATE_WEIGHT"] = args.plate_weight
    CAM_OPTS.update(fit_aspect=args.aspect, fit_k1=args.k1, fit_pp=not args.centred)
    groups = defaultdict(list)
    for p in R.trials(args.root):
        m = re.search(r"([A-Z]{2}\d{3})/Session(\d)/Overground_Run/Run_(\w+)/", p.as_posix())
        if args.subjects and m.group(1) not in args.subjects:
            continue
        groups[(m.group(1), int(m.group(2)), m.group(3))].append(p)
    sessions = defaultdict(list)
    for (sub, ses, speed), paths in sorted(groups.items()):
        sessions[(sub, ses)].append((speed, paths))
    infos, landings, timing = [], [], []
    for (sub, ses), conds in sorted(sessions.items()):
        videos = []
        for speed, paths in conds:
            trials = [R.load_trial(p) for p in paths]
            if not trials[0].video.exists():
                continue
            key = f"{sub}_S{ses}_{speed}"
            pose = load_pose(trials[0].video, key)
            videos.append((pose, trials, estimate_delay(pose, trials), key))
        if not videos:
            continue
        for pose, trials, d0, key in videos:
            # One camera per video: pooling a session's two videos lets a badly
            # tracked one (motion blur at the fast speed) pull the other off.
            cam, (d,), (err,) = calibrate([(pose, trials, d0)])
            info, L, T = evaluate_video(pose, trials, key, cam, d, d0, err)
            info["throughput_fps"] = pose.throughput_fps
            info["usable"] = err["ankle"] <= MAX_CAL_ERR_PX and err["knee"] <= MAX_CAL_ERR_PX
            for row in L:
                row["usable_video"] = info["usable"]
            for row in T:
                row["usable_video"] = info["usable"]
            infos.append(info)
            landings += L
            timing += T
            print(f"{key}: {len(trials)} passes, {len(L)} plate contacts, delay {d:+.3f} s (coarse {d0:+.3f}), "
                  f"f {cam.f:.0f} pp ({cam.cx:.0f},{cam.cy:.0f}), cal err px "
                  + " ".join(f"{k} {v:.1f}" for k, v in err.items()) + ("" if info["usable"] else "  -> NOT USABLE"), flush=True)
    summary = report(infos, landings, timing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"videos": infos, "landings": landings, "timing": timing, "summary": summary}, fh, default=float, indent=1)


if __name__ == "__main__":
    main()
