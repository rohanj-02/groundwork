"""Check `side.analyze_side` against force-plate truth on Krumm et al. 2026, and
test the two constants in side.py that were derived from Fukuchi 2017 alone.

Mocap joint centres are projected to the sagittal plane, cut into 10 s clips
(like a video), resampled to video frame rates, optionally jittered, and fed
through the same code that handles MediaPipe output.

(a) PEAK_TO_CONTACT_S: timing bias of peak + delay against force-plate contact,
    and the best-fit delay (run with delay 0).
(b) STANCE_SPEED_RATIO: raw stance-foot speed / true belt speed for side.py's
    estimate and for alternative landmarks and stance windows that a video
    could use; why it differs from 1 (stance velocity profiles, lab frame).
(c) Overstride measurements at force-plate contact vs the Fukuchi reference;
    writes the per-trial table data/cache/krumm_trials.pkl for pooling.

    python scripts/validate_krumm.py [--fps 250 50 30] [--noise-mm 0 10] [--fukuchi] [--lateral]
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from gaitcoach import krumm, reference
from gaitcoach.pose import PoseSeq
from gaitcoach.side import PEAK_TO_CONTACT_S, SideAnalysis, analyze_side

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data/krumm2026"
TABLE = REPO / "data/cache/krumm_trials.pkl"
LATERAL_CACHE = REPO / "data/cache/krumm_fukuchi_lateral.pkl"
CLIP_S = 10.0
MEASURES = ["reach_ic", "reach_lr", "tibia_ic_deg", "tibia_lr_deg", "knee_flex_ic_deg",
            "foot_incl_ic_deg", "contact_time_s", "cadence_spm"]
# Stance windows for the video-feasible speed estimators, as fractions of the
# step period after the detected contact (stance is ~0.65-0.75 of a step at 2.5-3.3 m/s).
WINDOWS = {"early": (0.0, 0.4), "mid": (0.25, 0.55), "late": (0.3, 0.6)}
ESTIMATORS = [("ankle_rel_hip", "early"), ("ankle", "early"), ("ankle", "mid"), ("heel", "early"),
              ("heel", "mid"), ("toe", "mid"), ("toe", "late"), ("footmid", "mid")]


def load_trials(verbose=True) -> list[krumm.Trial]:
    out = []
    for p in krumm.trial_files(ROOT):
        try:
            out.append(krumm.load_trial(p))
        except Exception as e:      # partial exports without pelvis markers
            if verbose:
                print(f"  skip {p.name}: {e}")
    return out


def clip_windows(trial: krumm.Trial, clip_s: float = CLIP_S) -> list[tuple[float, float]]:
    t_end = trial.duration_s - 0.5
    starts = np.arange(trial.t_steady_s, t_end - clip_s, clip_s)
    return [(float(s), float(s + clip_s)) for s in starts]


# ---------------------------------------------------------------- speed estimators

def _lead_label(pose: PoseSeq, hip: np.ndarray, frame: int, d: int) -> str:
    fw = [d * (pose.pt(f"{s}_ankle")[frame, 0] - hip[frame, 0]) for s in "lr"]
    return "lr"[int(np.nanargmax(fw))]


def speed_estimates(pose: PoseSeq, a: SideAnalysis) -> dict[str, float]:
    """Raw backward speeds (leg lengths/s) of stance-foot landmarks, from keypoints only.

    Uses the contacts side.py found (peak + delay) and the step period; the
    stance leg is the one leading at the reach peak. "_rel_hip" is relative to
    the mid-hip (what side.py measures); the others are in image coordinates,
    which equal lab coordinates for a fixed camera. "zero_rot" regresses heel
    and toe speed on the foot's angular velocity over 10-55% of the step
    period after contact and takes the intercept (speed with the foot not rolling).
    """
    if len(a.steps) < 4:
        return {}
    fps, L = pose.fps, a.leg_px
    d = 1 if a.facing == "right" else -1
    hip = (pose.pt("l_hip") + pose.pt("r_hip")) / 2
    tc = np.array([s.t_contact for s in a.steps]) * fps
    dk = np.diff(np.array([s.index for s in a.steps]))
    T = float(np.median(np.diff(tc) / np.maximum(dk, 1)))
    legs = [_lead_label(pose, hip, s.frame_peak, d) for s in a.steps]
    n = pose.n_frames

    def slope(x, a0, a1):
        i = np.arange(int(np.ceil(a0)), int(np.floor(a1)) + 1)
        i = i[(i >= 0) & (i < n)]
        if len(i) < 2 or not np.isfinite(x[i]).all():
            return np.nan
        return -d * np.polyfit(i, x[i], 1)[0] * fps / L

    out = {}
    for name, w in ESTIMATORS:
        vals = []
        for t, s in zip(tc, legs):
            if name == "ankle_rel_hip":
                x = pose.pt(f"{s}_ankle")[:, 0] - hip[:, 0]
            elif name == "footmid":
                x = (pose.pt(f"{s}_heel")[:, 0] + pose.pt(f"{s}_toe")[:, 0]) / 2
            else:
                x = pose.pt(f"{s}_{name}")[:, 0]
            vals.append(slope(x, t + WINDOWS[w][0] * T, t + WINDOWS[w][1] * T))
        out[f"{name}_{w}"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan

    # Label-free variants: a 2D pose model swaps left/right when the legs cross
    # (around mid-stance), so the leg that led at the peak is not reliably the
    # planted one later. Instead take, frame by frame, the lowest toe (largest
    # image y) or the lowest of all four foot points: the foot on the belt.
    toes = np.stack([pose.pt("l_toe"), pose.pt("r_toe")])
    feet = np.stack([pose.pt("l_toe"), pose.pt("r_toe"), pose.pt("l_heel"), pose.pt("r_heel")])
    with np.errstate(invalid="ignore"):
        low_toe = np.take_along_axis(toes[:, :, 0], np.nanargmax(np.where(np.isfinite(toes[:, :, 1]), toes[:, :, 1], -np.inf), axis=0)[None], 0)[0]
        low_pt = np.take_along_axis(feet[:, :, 0], np.nanargmax(np.where(np.isfinite(feet[:, :, 1]), feet[:, :, 1], -np.inf), axis=0)[None], 0)[0]
    for name, x in (("lowtoe", low_toe), ("lowpoint", low_pt)):
        for w in ("mid", "late"):
            vals = [slope(x, t + WINDOWS[w][0] * T, t + WINDOWS[w][1] * T) for t in tc]
            out[f"{name}_{w}"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan

    om_all, vh_all, vt_all = [], [], []
    for t, s in zip(tc, legs):
        i = np.arange(int(np.ceil(t + 0.1 * T)), int(np.floor(t + 0.55 * T)) + 1)
        i = i[(i >= 1) & (i < n - 1)]
        if len(i) < 2:
            continue
        he, to = pose.pt(f"{s}_heel"), pose.pt(f"{s}_toe")
        ang = np.arctan2(-(to[:, 1] - he[:, 1]), d * (to[:, 0] - he[:, 0]))
        om_all.append((ang[i + 1] - ang[i - 1]) * fps / 2)
        vh_all.append(-d * (he[i + 1, 0] - he[i - 1, 0]) * fps / 2 / L)
        vt_all.append(-d * (to[i + 1, 0] - to[i - 1, 0]) * fps / 2 / L)
    if om_all:
        om, vh, vt = (np.concatenate(x) for x in (om_all, vh_all, vt_all))
        k = len(om)
        A = np.zeros((2 * k, 3))
        A[:k, 0] = 1
        A[k:, 1] = 1
        A[:, 2] = np.r_[om, om]
        y = np.r_[vh, vt]
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        if ok.sum() > 10:
            coef = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
            out["zero_rot"] = float(0.5 * (coef[0] + coef[1]))
    out["side_py"] = a.stance_foot_speed
    return out


# ---------------------------------------------------------------- evaluation

def evaluate_trial(trial, fps, noise, delay, true_ll, clips=None, seed=1, speeds=True):
    """Run side.py over every clip of a trial. Returns per-trial aggregates."""
    dts, rerr, found, n_truth = [], [], 0, 0
    est: dict[str, list] = {}
    truth = krumm.truth_landings(trial)
    tt = np.array([x["t"] for x in truth])
    rr = np.array([x["reach_ic"] for x in truth])
    for k, (t0, t1) in enumerate(clips or clip_windows(trial)):
        pose = krumm.to_pose(trial, fps, noise_px=noise, seed=seed + k, t0_s=t0, t1_s=t1)
        a = analyze_side(pose, delay_s=delay)
        inside = (tt > t0 + 0.3) & (tt < t1 - 0.3)
        n_truth += int(inside.sum())
        for s in a.steps:
            t_abs = s.t_contact + t0
            i = int(np.argmin(np.abs(tt - t_abs)))
            if abs(tt[i] - t_abs) < 0.1 and inside[i]:
                dts.append(t_abs - tt[i])
                rerr.append(s.reach_ic - rr[i])
                found += 1
        if speeds and a.steps:
            for key, v in speed_estimates(pose, a).items():
                est.setdefault(key, []).append(v / true_ll)
    dts = np.array(dts)
    return {
        "subject": trial.subject, "speed_ms": trial.speed_ms, "speed_ll": true_ll,
        "bias_ms": float(np.mean(dts) * 1e3) if len(dts) else np.nan,
        "sd_ms": float(np.std(dts) * 1e3) if len(dts) else np.nan,
        "reach_err": float(np.median(rerr)) if rerr else np.nan,
        "found": found / max(n_truth, 1),
        "ratio": {k: float(np.nanmedian(v)) for k, v in est.items()},
        "ratio_clip_iqr": {k: float(np.subtract(*np.nanpercentile(v, [75, 25]))) for k, v in est.items()},
    }


def q(x, p=(50, 10, 90)):
    x = np.asarray(x, dtype=float)
    return np.nanpercentile(x, p) if np.isfinite(x).any() else np.full(len(p), np.nan)


def fmt(x, f="{:+.1f}"):
    m, lo, hi = q(x)
    return f"{f.format(m)} ({f.format(lo)},{f.format(hi)})"


# ---------------------------------------------------------------- stance profiles (why)

GRID = np.linspace(0, 1, 11)


def stance_profiles(trial, hz):
    """Backward speed / belt speed through force-plate stance (lab frame), median over steps."""
    j = trial.joints
    hip = (j["r_hip"] + j["l_hip"]) / 2

    def vel(x):
        return -np.gradient(x[:, 0], 1 / hz) / 1000.0
    vh = vel(hip)
    prof = {k: [] for k in ("ankle_rel_hip", "ankle", "hip", "heel", "toe")}
    early = {k: [] for k in prof}
    for t, s, dur in zip(trial.contacts_s, trial.contact_side, trial.contact_time_s):
        if not np.isfinite(dur) or not 0.12 < dur < 0.5:
            continue
        idx = (t + GRID * dur) * hz
        i0 = np.floor(idx).astype(int)
        if i0[-1] + 2 >= len(hip):
            continue
        w = idx - i0
        S = s[0]
        va, vhe, vt = vel(j[f"{S}_ankle"]), vel(j[f"{S}_heel"]), vel(j[f"{S}_toe"])
        series = {"ankle_rel_hip": va - vh, "ankle": va, "hip": vh, "heel": vhe, "toe": vt}
        # In-front-of-hip part of stance: contact until the ankle passes under the hip.
        a0 = int(np.ceil(t * hz))
        rel = j[f"{S}_ankle"][a0:a0 + int(dur * hz), 0] - hip[a0:a0 + int(dur * hz), 0]
        under = np.flatnonzero(rel <= 0)
        a1 = a0 + (under[0] if len(under) else len(rel))
        for k, v in series.items():
            prof[k].append((1 - w) * v[i0] + w * v[i0 + 1])
            if a1 - a0 >= 3:
                early[k].append(np.nanmean(v[a0:a1]))
    sp = trial.speed_ms
    return ({k: np.nanmedian(np.array(v), axis=0) / sp for k, v in prof.items()},
            {k: float(np.nanmedian(v)) / sp for k, v in early.items()})


# ---------------------------------------------------------------- Fukuchi helpers

def fukuchi_trials():
    sys_path = str(REPO / "scripts")
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from validate_side import load_all
    return load_all()


def fukuchi_lateral_offsets():
    """Fukuchi measurements with lateral-only knee/ankle markers minus the standard
    (medial-lateral midpoint) joint centres: the convention offset vs Krumm/Plug-in Gait."""
    if LATERAL_CACHE.exists():
        return pickle.load(open(LATERAL_CACHE, "rb"))
    from gaitcoach import fukuchi as fk
    root = REPO / "data/fukuchi2017"
    rows = []
    cl = ("Top.Lateral", "Bottom.Lateral", "Top.Medial", "Bottom.Medial")
    for tr in fukuchi_trials():
        sp = {v: k for k, v in fk.SPEEDS.items()}[tr.speed_ms]
        static = {k: v.mean(axis=0) for k, v in fk._markers(root / f"{tr.subject}static.txt").items()}
        run = fk._markers(root / f"{tr.subject}run{sp}markers.txt")
        lat = fk.Trial(tr.subject, tr.speed_ms, dict(tr.joints), tr.leg_mm, tr.contacts_s, tr.contact_side,
                       tr.contact_time_s, tr.static_foot_deg)
        for S, s in (("R", "r"), ("L", "l")):
            th0 = np.stack([static[f"{S}.Thigh.{c}"] for c in cl])
            sh0 = np.stack([static[f"{S}.Shank.{c}"] for c in cl])
            th = np.stack([run[f"{S}.Thigh.{c}"] for c in cl], axis=1)
            sh = np.stack([run[f"{S}.Shank.{c}"] for c in cl], axis=1)
            lat.joints[f"{s}_knee"] = fk._rigid_carry(th0, static[f"{S}.Knee"], th)
            lat.joints[f"{s}_ankle"] = fk._rigid_carry(sh0, static[f"{S}.Ankle"], sh)

        def seg(J, a, b):
            return np.linalg.norm((J[a] - J[b])[:, :2], axis=1)
        lat.leg_mm = float(np.nanmedian(np.concatenate(
            [seg(lat.joints, f"{s}_hip", f"{s}_knee") + seg(lat.joints, f"{s}_knee", f"{s}_ankle") for s in "rl"])))
        a, b = fk.truth_landings(tr), fk.truth_landings(lat)
        row = {"subject": tr.subject, "speed_ms": tr.speed_ms, "leg_ratio": lat.leg_mm / tr.leg_mm}
        for m in MEASURES[:-2]:
            row[m] = float(np.nanmedian([y[m] for y in b]) - np.nanmedian([x[m] for x in a]))
        rows.append(row)
    pickle.dump(rows, open(LATERAL_CACHE, "wb"))
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, nargs="*", default=[250.0, 50.0, 30.0])
    ap.add_argument("--noise-mm", type=float, nargs="*", default=[0.0, 10.0])
    ap.add_argument("--fukuchi", action="store_true", help="also run the speed estimators on Fukuchi 2017")
    ap.add_argument("--lateral", action="store_true", help="estimate the lateral-marker convention offset on Fukuchi")
    ap.add_argument("--pose", type=Path, nargs="*", default=[],
                    help="cached PoseSeq .npz files (e.g. data/cache/s003.npz): print the speed estimators and exit")
    args = ap.parse_args()

    if args.pose:
        for path in args.pose:
            p = PoseSeq.load(path)
            a = analyze_side(p)
            e = speed_estimates(p, a)
            print(f"{path.name}: {len(a.steps)} steps, cadence {a.cadence_spm:.0f}, leg {a.leg_px:.0f} px")
            for k, v in e.items():
                print(f"  {k:18s} {v:5.2f} LL/s")
        return

    trials = load_trials()
    true_ll = {id(t): t.speed_ms * 1000.0 / t.leg_mm for t in trials}
    print(f"\n{len(trials)} Krumm trials ({sum(t.speed_ms < 3 for t in trials)} at 2.5 m/s, "
          f"{sum(t.speed_ms > 3 for t in trials)} at 3.33 m/s), {CLIP_S:.0f} s clips, steady part only")

    # --- belt speed and contact definition
    print("\n== Treadmill and force plates")
    for sp in (2.5, 12 / 3.6):
        r = [t.belt_speed_ms / t.speed_ms for t in trials if np.isclose(t.speed_ms, sp)]
        print(f"  belt speed measured / nominal at {sp:.2f} m/s: {fmt(r, '{:.3f}')}  (n={len(r)})")
    print(f"  ramp-up excluded: {fmt([t.t_steady_s for t in trials], '{:.0f}')} s")
    d20 = [np.median([t.contacts_20n_s[np.argmin(np.abs(t.contacts_20n_s - c))] - c for c in t.contacts_s]) * 1e3
           for t in trials]
    print(f"  contact at 20 N minus 50 N: {fmt(d20)} ms")
    bx = [t.side_mismatch / len(t.contacts_s) for t in trials]
    print(f"  landings loading the other foot's belt first: {fmt(np.array(bx) * 100, '{:.0f}')} % "
          "(contacts therefore taken from the summed force)")

    # --- (a) contact timing
    print("\n== (a) Contact timing: peak + delay vs force plate (50 N)")
    print("fps noise | bias ms, delay 30 ms (med, 10-90% of trials) | within sd | best-fit delay ms "
          "| best delay 2.5 / 3.33 m/s | reach err LL | found")
    res = {}
    for noise in args.noise_mm:
        for fps in args.fps:
            r30 = [evaluate_trial(t, fps, noise, PEAK_TO_CONTACT_S, true_ll[id(t)]) for t in trials]
            r0 = [evaluate_trial(t, fps, noise, 0.0, true_ll[id(t)], speeds=False) for t in trials]
            res[(fps, noise)] = r30
            best = np.array([-x["bias_ms"] for x in r0])
            spd = np.array([x["speed_ms"] for x in r0])
            print(f"{fps:3.0f} {noise:4.0f}  | {fmt([x['bias_ms'] for x in r30])} | "
                  f"{np.nanmedian([x['sd_ms'] for x in r30]):4.1f} | {fmt(best)} | "
                  f"{np.nanmedian(best[spd < 3]):+.1f} / {np.nanmedian(best[spd > 3]):+.1f} | "
                  f"{fmt([x['reach_err'] for x in r30], '{:+.3f}')} | {np.nanmedian([x['found'] for x in r30]):.2f}")

    # --- (b) stance speed ratio
    print("\n== (b) Stance speed ratio = raw backward speed / true belt speed (median over clips per trial;"
          " med, 10-90% across trials)")
    keys = (["side_py"] + [f"{n}_{w}" for n, w in ESTIMATORS] + ["zero_rot"]
            + [f"{n}_{w}" for n in ("lowtoe", "lowpoint") for w in ("mid", "late")])
    hdr = "estimator".ljust(18) + "".join(f"{f'{fps:.0f}fps {noise:.0f}mm':>24s}" for (fps, noise) in res)
    print(hdr)
    for k in keys:
        line = k.ljust(18)
        for r in res.values():
            line += f"{fmt([x['ratio'].get(k, np.nan) for x in r], '{:.2f}'):>24s}"
        print(line)
    base = res[(args.fps[0], args.noise_mm[0])]
    print("\n  clip-to-clip IQR of the ratio within a trial (10 s clips, first column setting):")
    for k in ("side_py", "toe_late", "toe_mid", "footmid_mid", "zero_rot", "lowtoe_late", "lowtoe_mid"):
        print(f"    {k:14s} {np.nanmedian([x['ratio_clip_iqr'].get(k, np.nan) for x in base]):.3f}")

    print("\n  per trial (first column setting): subject speed | side_py toe_late zero_rot | foot angle at IC, contact time")
    tab = []
    for t, x in zip(trials, base):
        L = krumm.truth_landings(t)
        fa = np.nanmedian([y["foot_incl_ic_deg"] for y in L])
        tab.append((x["ratio"].get("side_py"), fa, t.speed_ms, x["ratio"].get("toe_late"), x["ratio"].get("zero_rot")))
        print(f"    {t.subject} {t.speed_ms:.2f} | {x['ratio'].get('side_py', np.nan):.2f} "
              f"{x['ratio'].get('toe_late', np.nan):.2f} {x['ratio'].get('zero_rot', np.nan):.2f} | "
              f"{fa:5.1f} deg  {np.nanmedian(t.contact_time_s):.3f} s")
    tab = np.array(tab, dtype=float)
    for sp in (2.5, 12 / 3.6):
        m = np.isclose(tab[:, 2], sp)
        print(f"  side_py ratio at {sp:.2f} m/s: {fmt(tab[m, 0], '{:.2f}')}   toe_late: {fmt(tab[m, 3], '{:.2f}')}")
    ok = np.isfinite(tab[:, :2]).all(axis=1)
    r = np.corrcoef(tab[ok, 0], tab[ok, 1])[0, 1]
    sl = np.polyfit(tab[ok, 1], tab[ok, 0], 1)
    print(f"  side_py ratio vs foot angle at contact: r = {r:+.2f}, ratio = {sl[1]:.2f} {sl[0]:+.4f} * angle_deg")

    # --- why: stance profiles from force-plate stance, lab frame
    print("\n== Why: backward speed / belt speed through force-plate stance (lab frame, median of trials)")
    P, E = zip(*[stance_profiles(t, krumm.MARKER_HZ) for t in trials])
    print("  % stance       " + " ".join(f"{g * 100:5.0f}" for g in GRID))
    for k in P[0]:
        print(f"  {k:14s} " + " ".join(f"{v:5.2f}" for v in np.nanmedian([p[k] for p in P], axis=0)))
    print("  mean over the in-front-of-hip part of stance (contact -> ankle under hip):")
    for k in E[0]:
        print(f"    {k:14s} {fmt([e[k] for e in E], '{:.2f}')}")
    fk_rows = None
    if args.fukuchi:
        from gaitcoach import fukuchi as fk
        ftr = fukuchi_trials()
        FP, FE = zip(*[stance_profiles(t, fk.MARKER_HZ) for t in ftr])
        print(f"  Fukuchi 2017 ({len(ftr)} trials), same analysis:")
        for k in FP[0]:
            print(f"  {k:14s} " + " ".join(f"{v:5.2f}" for v in np.nanmedian([p[k] for p in FP], axis=0)))
        for k in FE[0]:
            print(f"    {k:14s} {fmt([e[k] for e in FE], '{:.2f}')}")
        print("\n  Fukuchi: video-feasible estimators (ratio, med 10-90% of trials)")
        fk_rows = {}
        for noise in args.noise_mm:
            for fps in [f for f in args.fps if 150 % f == 0 or f == 250] or [150.0]:
                fps_f = 150.0 if fps == 250 else fps
                rows = []
                for t in ftr:
                    a = analyze_side(fk.to_pose(t, fps_f, noise_px=noise, seed=1))
                    e = speed_estimates(fk.to_pose(t, fps_f, noise_px=noise, seed=1), a) if a.steps else {}
                    rows.append({k: v / t.speed_ll for k, v in e.items()})
                fk_rows[(fps_f, noise)] = rows
                print(f"    {fps_f:.0f} fps {noise:.0f} mm: " + "  ".join(
                    f"{k} {fmt([r.get(k, np.nan) for r in rows], '{:.2f}')}"
                    for k in ("side_py", "toe_late", "zero_rot", "lowtoe_late", "lowtoe_mid", "lowpoint_late")))
        fa = np.array([np.nanmedian([y["foot_incl_ic_deg"] for y in fk.truth_landings(t)]) for t in ftr])
        sr = np.array([r.get("side_py", np.nan) for r in fk_rows[next(iter(fk_rows))]])
        ok = np.isfinite(fa) & np.isfinite(sr)
        sl = np.polyfit(fa[ok], sr[ok], 1)
        print(f"  Fukuchi side_py ratio vs foot angle at contact: r = {np.corrcoef(fa[ok], sr[ok])[0, 1]:+.2f}, "
              f"ratio = {sl[1]:.2f} {sl[0]:+.4f} * angle_deg")

    # --- (c) reference comparison and pooling table
    print("\n== (c) Measurements at force-plate contact vs the Fukuchi 2017 reference")
    rows = []
    for t in trials:
        L = krumm.truth_landings(t)
        row = {"dataset": "krumm2026", "subject": f"krumm-{t.subject}", "condition": t.condition,
               "speed_ms": t.speed_ms, "speed_ll": t.speed_ll, "leg_mm": t.leg_mm, "n_steps": len(L),
               "belt_speed_ms": t.belt_speed_ms, "height_mm": t.height_mm}
        for m in MEASURES[:-1]:
            row[m] = float(np.nanmedian([x[m] for x in L]))
        row["cadence_spm"] = float(60.0 / np.median(np.diff(t.contacts_s)))
        rows.append(row)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(rows, open(TABLE, "wb"))
    ref = reference.load()
    lo, hi = ref["speed_ll_range"]
    sl = np.array([r["speed_ll"] for r in rows])
    print(f"  Krumm speeds {sl.min():.2f}-{sl.max():.2f} LL/s; Fukuchi reference range {lo:.2f}-{hi:.2f} LL/s")
    offs = None
    if args.lateral:
        offs = fukuchi_lateral_offsets()
        print(f"  Lateral-marker convention offset (Fukuchi, lateral-only minus midpoint; {len(offs)} trials):")
        for m in ["reach_ic", "tibia_ic_deg", "tibia_lr_deg", "knee_flex_ic_deg"]:
            print(f"    {m:18s} {fmt([o[m] for o in offs], '{:+.3f}')}")
        print(f"    leg length ratio   {fmt([o['leg_ratio'] for o in offs], '{:.3f}')}")
    print("  measure            | Krumm median by speed (2.5 / 3.33) | Fukuchi line at same speed | "
          "resid / Fukuchi sd | median pct | <5th / >95th")
    for m in MEASURES:
        mm = ref["measures"][m]
        y = np.array([r[m] for r in rows])
        line = mm["intercept"] + mm["slope"] * np.clip(sl, lo, hi)
        res_ = y - line
        pct = np.array([reference.percentile(m, v, float(np.clip(s, lo, hi))) for v, s in zip(y, sl)])
        p5, p95 = mm["residual_percentiles"]["5"], mm["residual_percentiles"]["95"]
        f = "{:.3f}" if abs(np.nanmedian(y)) < 5 else "{:.1f}"
        s25, s33 = np.isclose([r["speed_ms"] for r in rows], 2.5), np.isclose([r["speed_ms"] for r in rows], 12 / 3.6)
        print(f"  {m:18s} | {f.format(np.median(y[s25]))} / {f.format(np.median(y[s33]))} | "
              f"{f.format(np.median(line[s25]))} / {f.format(np.median(line[s33]))} | "
              f"{np.median(res_) / mm['residual_sd']:+.2f} | {np.median(pct):3.0f} | "
              f"{np.mean(res_ < p5) * 100:3.0f}% / {np.mean(res_ > p95) * 100:3.0f}%")
        if offs and m in offs[0]:
            corr = np.median([o[m] for o in offs])
            res_c = res_ - corr
            print(f"  {'  minus convention':18s} |   offset {corr:+.3f} -> resid / sd {np.median(res_c) / mm['residual_sd']:+.2f}, "
                  f"<5th / >95th {np.mean(res_c < p5) * 100:.0f}% / {np.mean(res_c > p95) * 100:.0f}%")
    print(f"\nwrote {TABLE} ({len(rows)} trials)")


if __name__ == "__main__":
    main()
