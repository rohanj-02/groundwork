"""Reference ranges from the Running Injury Clinic dataset (Ferber et al. 2024).

The 22.7 GB archive is never downloaded whole. Its central directory is read with
HTTP range requests, and only the selected session files are fetched, inflated
(Deflate64) and reduced to their running part (`ric.compact`, ~1 MB each).

    python -I scripts/build_reference_ric.py index      # zip directory + selection.csv
    python -I scripts/build_reference_ric.py fetch      # selected sessions -> data/ric2024/trials/*.npz
    python -I scripts/build_reference_ric.py measure    # analyze_side on each -> data/cache/ric_measures.json
    python -I scripts/build_reference_ric.py build      # -> src/gaitcoach/data/reference_ric2024.json
    python -I scripts/build_reference_ric.py report     # comparison tables for docs/validation/ric.md

Selection: every healthy runner (earliest healthy session per subject) and a seeded
random sample of injured runners (earliest injured session, subjects never seen
healthy). Initial contact comes from `side.analyze_side` (peak reach + 30 ms); there
are no force plates.

Downloaded files are data only: they are parsed as JSON, never executed.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from gaitcoach import ric  # noqa: E402

DATA = REPO / "data/ric2024"
TRIALS = DATA / "trials"
META = DATA / "run_data_meta.csv"
INDEX = DATA / "zip_index.json"
SELECTION = DATA / "selection.csv"
MEASURES_CACHE = REPO / "data/cache/ric_measures.json"
OUT = REPO / "src/gaitcoach/data/reference_ric2024.json"

ZIP_URL = "https://ndownloader.figshare.com/files/42651352"    # ric_data.zip
ZIP_SIZE = 22749955646
N_INJURED = 300
SEED = 2024


# ---------------------------------------------------------------- remote zip

def _get_range(start: int, n: int, chunk: int = 8 << 20, tries: int = 10) -> bytes:
    """Bytes [start, start+n) of the archive. ndownloader redirects to a signed S3 URL
    that expires in seconds, so every chunk is requested afresh; partial reads resume."""
    out = bytearray()
    fails = 0
    while len(out) < n:
        b = start + len(out)
        e = min(start + n, b + chunk) - 1
        req = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={b}-{e}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"HTTP {r.status} for a range request")
                while True:
                    blk = r.read(1 << 16)
                    if not blk:
                        break
                    out += blk
        except Exception as ex:   # network hiccup: keep what arrived, retry the rest
            fails += 1
            if fails > tries:
                raise IOError(f"range {b}-{e} failed: {ex}") from ex
            time.sleep(min(30, 2 * fails))
    return bytes(out[:n])


class RangeFile(io.RawIOBase):
    """Seekable read-only view of the remote archive (enough for zipfile's directory)."""

    def __init__(self):
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else ZIP_SIZE + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), ZIP_SIZE - self.pos)
        if n <= 0:
            return 0
        data = _get_range(self.pos, n)
        b[:n] = data
        self.pos += n
        return n


def fetch_member(entry: dict) -> bytes:
    """Download and inflate one archive member; CRC-checked."""
    h = _get_range(entry["offset"], 30)
    sig, _v, _f, meth, _t, _d, _crc, _cs, _us, nl, el = struct.unpack("<IHHHHHIIIHH", h)
    if sig != 0x04034B50:
        raise IOError("bad local header")
    data = _get_range(entry["offset"] + 30 + nl + el, entry["csize"])
    if meth == 9:
        import inflate64
        raw = inflate64.Inflater().inflate(data)
    elif meth == 8:
        raw = zlib.decompress(data, -15)
    elif meth == 0:
        raw = data
    else:
        raise IOError(f"compression method {meth}")
    if len(raw) != entry["size"] or zlib.crc32(raw) != entry["crc"]:
        raise IOError("size/CRC mismatch")
    return raw


# ---------------------------------------------------------------- stages

def npz_path(row: dict) -> Path:
    return TRIALS / f"{row['sub_id']}_{Path(row['filename']).stem}.npz"


def cmd_index(_args):
    if not INDEX.exists():
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(), buffer_size=1 << 20))
        idx = {i.filename: {"offset": i.header_offset, "csize": i.compress_size, "size": i.file_size,
                            "crc": i.CRC, "method": i.compress_type}
               for i in z.infolist() if not i.is_dir()}
        INDEX.write_text(json.dumps(idx))
    idx = json.loads(INDEX.read_text())
    rows = ric.read_meta(META)
    missing = [r for r in rows if ric.member_name(r) not in idx]
    print(f"{len(idx)} archive members; {len(rows)} running sessions in metadata, {len(missing)} not in archive")

    def first(status):
        best = {}
        for r in rows:
            if r["status"] == status and ric.member_name(r) in idx:
                if r["sub_id"] not in best or r["datestring"] < best[r["sub_id"]]["datestring"]:
                    best[r["sub_id"]] = r
        return best

    healthy = first("healthy")
    injured = {k: v for k, v in first("injured").items() if k not in healthy}
    rng = random.Random(SEED)
    inj_keys = sorted(injured)
    rng.shuffle(inj_keys)
    sel = [dict(r, group="healthy") for r in healthy.values()]
    sel += [dict(injured[k], group="injured") for k in inj_keys[:N_INJURED]]
    gb = sum(idx[ric.member_name(r)]["csize"] for r in sel) / 1e9
    print(f"selected {len(healthy)} healthy and {min(N_INJURED, len(injured))} of {len(injured)} injured runners; "
          f"{gb:.2f} GB compressed to fetch")
    with open(SELECTION, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0].keys()))
        w.writeheader()
        w.writerows(sel)
    print("wrote", SELECTION)


def read_selection() -> list[dict]:
    with open(SELECTION, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("speed_ms", "age", "height_cm", "weight_kg"):
            r[k] = float(r[k])
    return rows


def _fetch_one(args):
    row, entry = args
    dst = npz_path(row)
    if dst.exists():
        return row["sub_id"], 0, "cached"
    t = time.time()
    try:
        raw = json.loads(fetch_member(entry))
        if not raw.get("running"):
            return row["sub_id"], entry["csize"], "no running data"
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **ric.compact(raw))
        os.replace(tmp, dst)
    except Exception as ex:
        return row["sub_id"], 0, f"error: {ex}"
    return row["sub_id"], entry["csize"], f"ok {time.time() - t:.0f}s"


def cmd_fetch(args):
    TRIALS.mkdir(parents=True, exist_ok=True)
    idx = json.loads(INDEX.read_text())
    sel = read_selection()
    if args.limit:
        sel = sel[:args.limit]
    order = sorted(sel, key=lambda r: r["group"] != "healthy")      # healthy first
    jobs = [(r, idx[ric.member_name(r)]) for r in order]
    t0, total, done = time.time(), 0, 0
    log = open(DATA / "fetch_log.txt", "a")
    with Pool(args.workers) as pool:
        for sub, nbytes, msg in pool.imap_unordered(_fetch_one, jobs):
            done += 1
            total += nbytes
            log.write(f"{sub} {msg}\n")
            log.flush()
            if done % 10 == 0 or msg.startswith(("error", "no")):
                el = time.time() - t0
                print(f"{done}/{len(jobs)} {total / 1e9:.2f} GB {total / 1e6 / max(el, 1):.1f} MB/s "
                      f"{el / 60:.1f} min | {sub} {msg}", flush=True)
    print(f"done: {total / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- measuring

MEASURES = ["reach_ic", "reach_lr", "tibia_ic_deg", "tibia_lr_deg", "knee_flex_ic_deg",
            "foot_incl_ic_deg", "contact_time_s", "cadence_spm"]
STEP_ATTRS = ["reach_ic", "reach_lr", "tibia_lr_deg", "knee_flex_ic_deg", "foot_incl_ic_deg"]


def _foot_angle(joints: dict, s: str) -> np.ndarray:
    d = joints[f"{s}_toe"] - joints[f"{s}_heel"]
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def _interp_t(x: np.ndarray, f: float) -> float:
    i = int(np.floor(f))
    if i < 0 or i + 1 >= len(x):
        return float("nan")
    w = f - i
    return float((1 - w) * x[i] + w * x[i + 1])


def measure_trial(trial, analysis) -> dict:
    """Runner medians of the overstride measures at `analyze_side` contacts, plus checks."""
    from gaitcoach.ric import landing_angles
    a = analysis
    row = {"n_steps": len(a.steps), "problems": "; ".join(a.problems), "cadence_spm": a.cadence_spm,
           "contact_scatter_ms": a.contact_scatter_ms, "stance_foot_speed_ll": a.stance_foot_speed}
    if not a.steps:
        return row
    for k in STEP_ATTRS:
        row[k] = float(np.nanmedian([getattr(s, k) for s in a.steps]))
    j = trial.joints
    tib, legs = [], []
    for s in a.steps:
        f = s.t_contact * trial.hz
        leg = "r" if _interp_t(j["r_ankle"][:, 0], f) > _interp_t(j["l_ankle"][:, 0], f) else "l"
        legs.append(leg)
        tib.append(landing_angles(trial, s.t_contact, leg)["tibia_deg"])
    row["tibia_ic_deg"] = float(np.nanmedian(tib))
    # Dataset's own event-based values (PCA touchdown, Osis et al. 2014) for comparison.
    dv = trial.dv
    if dv and "left" in dv:
        row["dv_cadence_spm"] = float(2 * np.mean([dv[x]["STRIDE_RATE"] for x in ("left", "right")]))
        row["contact_time_s"] = float(np.mean([dv[x]["STANCE_TIME"] for x in ("left", "right")]))
        row["dv_foot_ang_hs"] = float(np.mean([dv[x]["FOOT_ANG_at_HS"] for x in ("left", "right")]))
        # Timing offset implied by foot angle: shift (ms) from our contact at which our
        # foot angle equals the dataset's angle at its touchdown, median over steps.
        fa = {x: _foot_angle(j, x) for x in "lr"}
        target = {"l": dv["left"]["FOOT_ANG_at_HS"], "r": dv["right"]["FOOT_ANG_at_HS"]}
        grid = np.arange(-60, 61, 1.0)
        g = np.array([np.nanmedian([_interp_t(fa[lg], (s.t_contact + d / 1000) * trial.hz) - target[lg]
                                    for s, lg in zip(a.steps, legs)]) for d in grid])
        row["foot_ang_ic_deg"] = float(g[60] + np.mean(list(target.values())))
        cross = np.flatnonzero((g[:-1] > 0) & (g[1:] <= 0))
        if len(cross) and row["dv_foot_ang_hs"] > 8:
            i = cross[np.argmin(np.abs(grid[cross]))]
            row["td_offset_ms"] = float(grid[i] + g[i] / (g[i] - g[i + 1]))
    return row


def _measure_one(args):
    path, meta = args
    import warnings
    from gaitcoach.side import analyze_side
    warnings.simplefilter("ignore")
    try:
        t = ric.load_trial(path, meta)
        a = analyze_side(ric.to_pose(t))
        row = {k: meta[k] for k in ("sub_id", "filename", "group", "status", "sex", "age", "height_cm",
                                    "weight_kg", "level", "inj_joint", "inj_spec")}
        row.update(speed_ms=t.speed_ms, belt_speed_ms=t.belt_speed_ms, leg_mm=t.leg_mm, hz=t.hz,
                   n_frames=len(t.joints["r_hip"]), heading_deg=t.heading_deg, **t.qc)
        row.update(measure_trial(t, a))
        return row
    except Exception as ex:
        return {"sub_id": meta["sub_id"], "filename": meta["filename"], "group": meta["group"],
                "problems": f"error: {ex}"}


def cmd_measure(args):
    sel = [r for r in read_selection() if npz_path(r).exists()]
    print(f"{len(sel)} fetched sessions")
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(_measure_one, [(npz_path(r), r) for r in sel], chunksize=4))
    MEASURES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    MEASURES_CACHE.write_text(json.dumps(rows, indent=0))
    bad = [r for r in rows if r.get("problems")]
    print(f"measured {len(rows)} in {time.time() - t0:.0f} s; {len(bad)} with problems -> {MEASURES_CACHE}")
    for r in bad[:20]:
        print("  ", r["sub_id"], r["problems"])


# ---------------------------------------------------------------- Fukuchi cross-checks

FUK_CACHE = REPO / "data/cache/ric_fukuchi_check.json"


def _fukuchi_one(args):
    """One Fukuchi trial: speed estimators and the measures under both hip-centre methods
    and both contact methods (force plate vs analyze_side)."""
    import dataclasses
    import warnings
    from gaitcoach import fukuchi as fk
    from gaitcoach.side import analyze_side
    from scipy.signal import find_peaks
    warnings.simplefilter("ignore")
    root, trial = args
    static = {k: v.mean(axis=0) for k, v in fk._markers(root / f"{trial.subject}static.txt").items()}
    sp = {v: k for k, v in fk.SPEEDS.items()}[trial.speed_ms]
    run = fk._markers(root / f"{trial.subject}run{sp}markers.txt")
    out = {"subject": trial.subject, "speed_ms": trial.speed_ms}
    # Speed: RIC's speed_r algorithm (peak backward velocity of a heel marker, one peak per
    # >= 0.5 s, median) and ric._belt (flat-foot heel-cluster velocity).
    hz = fk.MARKER_HZ
    pk = []
    for S in "LR":
        x = run[f"{S}.Heel.Bottom"][:, 0]
        p, _ = find_peaks(-np.diff(x), distance=int(round(0.5 * hz)), height=0)
        pk.append(hz * np.median(-np.diff(x)[p]) / 1000.0)
    out["ric_speed_algo"] = float(pk[0])            # RIC uses the left heel
    heel = [np.mean([run[f"{S}.Heel.{c}"] for c in ("Top", "Bottom", "Lateral")], axis=0) for S in "LR"]
    feet = [np.column_stack([h[:, 2], h[:, 1], -h[:, 0]]) for h in heel]   # to RIC file axes (Z back)
    out["belt_algo"] = ric._belt(feet, hz)[1]
    # Hip centres: Harrington (as fukuchi.py) vs RIC's trochanter rule carried on the pelvis markers.
    pel = ("R.ASIS", "L.ASIS", "R.PSIS", "L.PSIS", "R.Iliac.Crest", "L.Iliac.Crest")
    P0 = np.stack([static[m] for m in pel])
    P = np.stack([run[m] for m in pel], axis=1)
    gl, gr = static["L.GTR"], static["R.GTR"]
    j = dict(trial.joints)
    j["l_hip"] = ric._carry(P0, gl + (gr - gl) / 4, P)
    j["r_hip"] = ric._carry(P0, gr + (gl - gr) / 4, P)
    # Static offset of the trochanter-rule hip from Harrington (sagittal, mm; + = forward/up).
    hr, hl = fk._hip_centres({k: v[None, :] for k, v in static.items()})
    out["hip_offset_fwd_mm"] = float(np.mean([(gr + (gl - gr) / 4)[0] - hr[0, 0], (gl + (gr - gl) / 4)[0] - hl[0, 0]]))
    out["hip_offset_up_mm"] = float(np.mean([(gr + (gl - gr) / 4)[1] - hr[0, 1], (gl + (gr - gl) / 4)[1] - hl[0, 1]]))

    def seg(jj, a, b):
        return np.linalg.norm((jj[a] - jj[b])[:, :2], axis=1)
    leg = float(np.nanmedian(np.concatenate([seg(j, f"{s}_hip", f"{s}_knee") + seg(j, f"{s}_knee", f"{s}_ankle")
                                             for s in "rl"])))
    t_gt = dataclasses.replace(trial, joints=j, leg_mm=leg)
    out["leg_harrington_mm"], out["leg_gt_mm"] = trial.leg_mm, leg
    for tag, tr in (("harr", trial), ("gt", t_gt)):
        L = fk.truth_landings(tr)
        for m in ("reach_ic", "reach_lr", "tibia_ic_deg", "tibia_lr_deg", "knee_flex_ic_deg"):
            out[f"{tag}_fp_{m}"] = float(np.nanmedian([x[m] for x in L]))
        a = analyze_side(fk.to_pose(tr))
        for m in STEP_ATTRS:
            out[f"{tag}_as_{m}"] = float(np.nanmedian([getattr(s, m) for s in a.steps])) if a.steps else np.nan
        out[f"{tag}_as_cadence_spm"] = a.cadence_spm
    out["fp_cadence_spm"] = float(60.0 / np.median(np.diff(trial.contacts_s)))
    out["speed_ll_harr"] = trial.speed_ll
    out["speed_ll_gt"] = trial.speed_ms * 1000.0 / leg
    return out


def cmd_fukuchi(args):
    from validate_side import ROOT, load_all
    trials = load_all()
    with Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(_fukuchi_one, [(ROOT, t) for t in trials]))
    FUK_CACHE.write_text(json.dumps(rows, indent=0))
    print(f"{len(rows)} Fukuchi trials -> {FUK_CACHE}")


# ---------------------------------------------------------------- reference

PCTS = [5, 10, 25, 50, 75, 90, 95]
# RIC's speed_r is the median peak backward velocity of a heel marker. Replaying that
# algorithm on Fukuchi (known belt speed) reads 1.020x the belt (10-90%: 1.00-1.045).
SPEED_BIAS = 1.02
QC = {"min_steps": 20, "max_cadence_diff_spm": 3.0, "max_hip_carry_mm": 60.0, "max_knee_carry_mm": 40.0,
      "leg_ratio": (0.95, 1.10), "max_heading_deg": 10.0, "speed_ms": (1.8, 6.0)}
# Measures that depend on where the hip centre is; the rest are unaffected.
HIP_DEPENDENT = ("reach_ic", "reach_lr", "knee_flex_ic_deg")


def qc_reason(r: dict) -> str:
    if r.get("problems"):
        return "analysis: " + r["problems"].split(";")[0]
    if r.get("n_steps", 0) < QC["min_steps"]:
        return "fewer than 20 steps"
    if abs(r["cadence_spm"] - r.get("dv_cadence_spm", r["cadence_spm"])) > QC["max_cadence_diff_spm"]:
        return "cadence disagrees with the dataset's events by > 3 spm"
    if not (QC["speed_ms"][0] <= r["speed_ms"] / SPEED_BIAS <= QC["speed_ms"][1]):
        return "speed outside 1.8-6 m/s"
    if max(r["l_hip_carry_mm"], r["r_hip_carry_mm"]) > QC["max_hip_carry_mm"]:
        return "hip centre: pelvis and thigh clusters disagree > 60 mm"
    if max(r["l_knee_carry_mm"], r["r_knee_carry_mm"]) > QC["max_knee_carry_mm"]:
        return "knee centre: thigh and shank clusters disagree > 40 mm"
    lr = r["leg_mm"] / r["static_leg_mm"]
    if not (QC["leg_ratio"][0] <= lr <= QC["leg_ratio"][1]):
        return "running leg length differs from standing"
    if abs(r["heading_deg"]) > QC["max_heading_deg"] or r["right_is_right_mm"] <= 0 or r["toe_ahead_mm"] <= 0:
        return "axes or left/right labels inconsistent"
    return ""


def hip_adjustment() -> dict:
    """Median change from Harrington to the trochanter rule on Fukuchi, with contacts from
    analyze_side (as for RIC): measure offsets and the leg-length ratio."""
    f = json.loads(FUK_CACHE.read_text())
    adj = {m: float(np.median([r[f"gt_as_{m}"] - r[f"harr_as_{m}"] for r in f])) for m in HIP_DEPENDENT}
    adj["leg_ratio"] = float(np.median([r["leg_gt_mm"] / r["leg_harrington_mm"] for r in f]))
    return adj


def load_rows(group: str | None = "healthy", harmonise: bool = False) -> tuple[list[dict], list[dict]]:
    """Measured RIC runners passing QC (and those excluded), with speed_ll and, if asked,
    hip-dependent measures shifted to a Harrington-equivalent hip centre."""
    rows = json.loads(MEASURES_CACHE.read_text())
    adj = hip_adjustment() if harmonise else None
    keep, drop = [], []
    for r in rows:
        if group and r.get("group") != group:
            continue
        why = qc_reason(r) if "leg_mm" in r else r.get("problems", "not measured")
        if why:
            drop.append(dict(r, excluded=why))
            continue
        r = dict(r)
        r["speed_belt_ms"] = r["speed_ms"] / SPEED_BIAS
        leg = r["leg_mm"] / (adj["leg_ratio"] if adj else 1.0)
        r["speed_ll"] = r["speed_belt_ms"] * 1000.0 / leg
        if adj:
            for m in HIP_DEPENDENT:
                r[m] = r[m] - adj[m]
        keep.append(r)
    return keep, drop


def fit(rows: list[dict], m: str) -> dict:
    x = np.array([r["speed_ll"] for r in rows])
    y = np.array([r.get(m, np.nan) for r in rows], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    resid = y[ok] - (slope * x[ok] + intercept)
    return {"slope": float(slope), "intercept": float(intercept),
            "residual_percentiles": {str(p): float(np.percentile(resid, p)) for p in PCTS},
            "residual_sd": float(resid.std()), "n": int(ok.sum())}


def cmd_build(_args):
    healthy, dropped = load_rows("healthy", harmonise=True)
    raw, _ = load_rows("healthy", harmonise=False)
    adj = hip_adjustment()
    x = np.array([r["speed_ll"] for r in healthy])
    sp = np.array([r["speed_belt_ms"] for r in healthy])
    n_f = sum(r["sex"] == "female" for r in healthy)
    ref = {
        "source": "Ferber R, Brett A, Fukuchi RK, Hettinga B, Osis ST. A biomechanical dataset of 1,798 healthy "
                  "and injured subjects during treadmill walking and running. Sci Data 2024;11:1232. "
                  "doi:10.1038/s41597-024-04011-7. Data: Running Injury Clinic Kinematic Dataset, Figshare+ "
                  "doi:10.25452/figshare.plus.24255795, CC BY 4.0.",
        "population": f"{len(healthy)} healthy runners ({n_f} women) on a treadmill at their self-selected speed, "
                      f"{np.percentile(sp, 5):.1f}-{np.percentile(sp, 95):.1f} m/s (5th-95th percentile); "
                      "one session per runner",
        "method": "Sagittal joint centres from segment marker clusters (hip: trochanter marker moved 25% of the "
                  "inter-trochanter distance medially, the dataset's definition, carried on the pelvis cluster); "
                  "initial contact from kinematics (gaitcoach side.analyze_side: peak forward reach + 30 ms; "
                  "no force plates); loading response 30 ms later; one median per runner; hip-dependent measures "
                  f"(reach, knee flexion) shifted to a Harrington-equivalent hip centre by the median offset "
                  f"measured on Fukuchi 2017 (reach_ic {-adj['reach_ic']:+.3f} LL, knee {-adj['knee_flex_ic_deg']:+.1f} deg); "
                  "speed is the dataset's heel-marker speed / 1.02 (bias measured on Fukuchi); linear fit against "
                  "speed in leg lengths per second; residual percentiles across runners. contact_time_s is the "
                  "dataset's own kinematic stance time (PCA events, Osis et al. 2014).",
        "speed_ll_range": [float(np.percentile(x, 1)), float(np.percentile(x, 99))],
        "n_trials": len(healthy),
        "measures": {},
        "hip_centre_adjustment": {k: float(v) for k, v in adj.items()},
        "measures_trochanter_hip": {},
        "qc_excluded": len(dropped),
    }
    print(f"{len(healthy)} healthy runners kept, {len(dropped)} excluded; speed {sp.min():.2f}-{sp.max():.2f} m/s, "
          f"{x.min():.2f}-{x.max():.2f} LL/s")
    for m in MEASURES:
        ref["measures"][m] = {k: v for k, v in fit(healthy, m).items() if k != "n"}
        ref["measures_trochanter_hip"][m] = {k: v for k, v in fit(raw, m).items() if k != "n"}
        f = ref["measures"][m]
        print(f"{m:18s} = {f['intercept']:+.3f} {f['slope']:+.3f}*v  resid sd {f['residual_sd']:.3f}  "
              f"p5/50/95 resid {f['residual_percentiles']['5']:+.3f} {f['residual_percentiles']['50']:+.3f} "
              f"{f['residual_percentiles']['95']:+.3f}")
    OUT.write_text(json.dumps(ref, indent=1))
    print("wrote", OUT)


# ---------------------------------------------------------------- report

def _q(v, p=(5, 25, 50, 75, 95)):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return np.percentile(v, p) if len(v) else np.full(len(p), np.nan)


def _boot_ci(a, b=None, n=2000, seed=0):
    """95% bootstrap CI of median(a) - median(b) (or of median(a))."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    out = []
    for _ in range(n):
        x = np.median(rng.choice(a, len(a)))
        if b is not None:
            x -= np.median(rng.choice(b, len(b)))
        out.append(x)
    return np.percentile(out, [2.5, 97.5])


def _ols(X, y):
    X = np.column_stack([np.ones(len(y))] + list(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, se


def cmd_report(_args):
    from gaitcoach import reference
    from gaitcoach.pose import PoseSeq
    from gaitcoach.side import analyze_side
    fmt = {"reach_ic": "{:.3f}", "reach_lr": "{:.3f}", "cadence_spm": "{:.0f}", "contact_time_s": "{:.3f}"}
    f_ = lambda m, v: (fmt.get(m, "{:.1f}")).format(v)
    allrows = json.loads(MEASURES_CACHE.read_text())
    H, Hd = load_rows("healthy", harmonise=True)
    Hraw, _ = load_rows("healthy", harmonise=False)
    I, Id = load_rows("injured", harmonise=True)
    fk = json.loads(FUK_CACHE.read_text())
    adj = hip_adjustment()
    print("## Counts")
    for g in ("healthy", "injured"):
        rr = [r for r in allrows if r.get("group") == g]
        kept = H if g == "healthy" else I
        dd = Hd if g == "healthy" else Id
        reasons = {}
        for r in dd:
            reasons[r["excluded"]] = reasons.get(r["excluded"], 0) + 1
        print(f"- {g}: {len(rr)} measured, {len(kept)} kept; excluded: {reasons}")
        sx = [r["sex"] for r in kept]
        print(f"  women {sx.count('female')}, men {sx.count('male')}; age {_q([r['age'] for r in kept], (5, 50, 95))}; "
              f"height {_q([r['height_cm'] for r in kept], (5, 50, 95))}; belt speed m/s "
              f"{_q([r['speed_belt_ms'] for r in kept], (1, 5, 25, 50, 75, 95, 99)).round(2)}; "
              f"n >= 3.25 m/s {sum(r['speed_belt_ms'] >= 3.25 for r in kept)}, >= 4.0: {sum(r['speed_belt_ms'] >= 4.0 for r in kept)}")
    every = [r for r in allrows if "leg_mm" in r and not r.get("problems")]
    print("\n## Checks against the dataset's own event-based variables (all measured sessions)")
    d = np.array([r["cadence_spm"] - r["dv_cadence_spm"] for r in every if "dv_cadence_spm" in r])
    print(f"- cadence ours - dataset: median {np.median(d):+.2f}, |diff| 90th pct {np.percentile(np.abs(d), 90):.2f}, "
          f"max {np.abs(d).max():.1f} spm (n {len(d)})")
    d = np.array([r["foot_incl_ic_deg"] - r["dv_foot_ang_hs"] for r in every if "dv_foot_ang_hs" in r])
    print(f"- foot angle at our contact - dataset's at its touchdown: {_q(d, (10, 25, 50, 75, 90)).round(1)} deg")
    td = [(r["td_offset_ms"], r["speed_ms"] / SPEED_BIAS) for r in every if np.isfinite(r.get("td_offset_ms", np.nan))]
    t, v = np.array(td).T
    print(f"- implied touchdown offset (dataset minus ours, ms; rearfoot strikers n {len(t)}): {_q(t, (10, 25, 50, 75, 90)).round(1)}")
    for lo, hi in ((0, 2.4), (2.4, 2.9), (2.9, 9)):
        m = (v >= lo) & (v < hi)
        print(f"    speed {lo}-{hi} m/s: n {m.sum()}, median {np.median(t[m]):+.1f}, IQR {_q(t[m], (25, 75)).round(1)}")
    rs = np.array([r["speed_ms"] / r["belt_speed_ms"] for r in every])
    print(f"- metadata speed / flat-foot belt estimate: {_q(rs, (5, 25, 50, 75, 95)).round(3)}")
    lh = np.array([r["leg_mm"] / (10 * r["height_cm"]) for r in H if np.isfinite(r["height_cm"])])
    print(f"- leg/height (running sagittal leg, trochanter hip): {_q(lh, (10, 50, 90)).round(3)}; "
          f"Harrington-equivalent {_q(lh / adj['leg_ratio'], (10, 50, 90)).round(3)} (verdict.LEG_TO_HEIGHT = 0.49)")
    print(f"- hip adjustment (Fukuchi, trochanter minus Harrington, analyze_side contacts): "
          f"{ {k: round(v, 4) for k, v in adj.items()} }")
    print(f"- Fukuchi hip offset in standing (trochanter rule minus Harrington): forward "
          f"{_q([r['hip_offset_fwd_mm'] for r in fk], (10, 50, 90)).round(1)} mm, up "
          f"{_q([r['hip_offset_up_mm'] for r in fk], (10, 50, 90)).round(1)} mm")
    ra = np.array([r["ric_speed_algo"] / r["speed_ms"] for r in fk])
    print(f"- RIC speed algorithm on Fukuchi / belt speed: {_q(ra, (10, 50, 90)).round(3)}; flat-foot estimator "
          f"{_q([r['belt_algo'] / r['speed_ms'] for r in fk], (10, 50, 90)).round(3)}")
    for m in HIP_DEPENDENT + ("tibia_lr_deg",):
        dh = [r[f"gt_fp_{m}"] - r[f"harr_fp_{m}"] for r in fk]
        dc = [r[f"harr_as_{m}"] - r[f"harr_fp_{m}"] for r in fk]
        print(f"  Fukuchi {m}: hip method {np.median(dh):+.3f} {_q(dh, (10, 90)).round(3)}, contact method "
              f"{np.median(dc):+.3f} {_q(dc, (10, 90)).round(3)}")

    print("\n## Fit (healthy, harmonised) and linearity")
    print("| measure | intercept | slope per LL/s | resid SD | quadratic term (SE) | median residual by speed quintile |")
    print("|---|---|---|---|---|---|")
    x = np.array([r["speed_ll"] for r in H])
    edges = np.percentile(x, [0, 20, 40, 60, 80, 100])
    for m in MEASURES:
        y = np.array([r.get(m, np.nan) for r in H], float)
        ok = np.isfinite(y)
        fm = fit(H, m)
        res = y - (fm["intercept"] + fm["slope"] * x)
        beta, se = _ols([x[ok] - x[ok].mean(), (x[ok] - x[ok].mean()) ** 2], y[ok])
        bins = []
        for i in range(5):
            b = ok & (x >= edges[i]) & (x <= edges[i + 1])
            bins.append(f_(m, np.median(res[b])))
        print(f"| {m} | {f_(m, fm['intercept'])} | {fm['slope']:+.4f} | {f_(m, fm['residual_sd'])} | "
              f"{beta[2]:+.4f} ({se[2]:.4f}) | {' / '.join(bins)} |")
    print(f"speed quintile edges (LL/s): {edges.round(2)}")

    print("\n## Sex, height and age (residuals from the healthy fit)")
    print("| measure | women median | men median | men - women (95% CI) | per +10 cm height (SE) | per +10 y age (SE) |")
    print("|---|---|---|---|---|---|")
    for m in MEASURES:
        fm = fit(H, m)
        rr = [r for r in H if np.isfinite(r.get(m, np.nan))]
        res = np.array([r[m] - (fm["intercept"] + fm["slope"] * r["speed_ll"]) for r in rr])
        sex = np.array([r["sex"] for r in rr])
        w, mm = res[sex == "female"], res[sex == "male"]
        ci = _boot_ci(mm, w)
        hgt = np.array([r["height_cm"] for r in rr])
        age = np.array([r["age"] for r in rr])
        okh = np.isfinite(hgt)
        bh, seh = _ols([hgt[okh] / 10], res[okh])
        oka = np.isfinite(age)
        ba, sea = _ols([age[oka] / 10], res[oka])
        print(f"| {m} | {f_(m, np.median(w))} | {f_(m, np.median(mm))} | {f_(m, np.median(mm) - np.median(w))} "
              f"({f_(m, ci[0])}, {f_(m, ci[1])}) | {bh[1]:+.4f} ({seh[1]:.4f}) | {ba[1]:+.4f} ({sea[1]:.4f}) |")
    # height effect within sex
    for m in ("reach_ic", "tibia_lr_deg"):
        fm = fit(H, m)
        for s in ("female", "male"):
            rr = [r for r in H if r["sex"] == s and np.isfinite(r["height_cm"])]
            res = np.array([r[m] - (fm["intercept"] + fm["slope"] * r["speed_ll"]) for r in rr])
            bh, seh = _ols([np.array([r["height_cm"] for r in rr]) / 10], res)
            print(f"  within {s}: {m} per +10 cm {bh[1]:+.4f} ({seh[1]:.4f})")

    print("\n## RIC vs Fukuchi by speed (percentiles 5/25/50/75/95 of runner medians)")
    fk_sp = np.array([r["speed_ms"] for r in fk])
    for m, fkey in (("reach_ic", "reach_ic"), ("reach_lr", "reach_lr"), ("tibia_ic_deg", "tibia_ic_deg"),
                    ("tibia_lr_deg", "tibia_lr_deg"), ("knee_flex_ic_deg", "knee_flex_ic_deg"),
                    ("cadence_spm", "cadence_spm")):
        print(f"\n**{m}**\n\n| speed | source | n | p5 | p25 | p50 | p75 | p95 |\n|---|---|---|---|---|---|---|---|")
        for v in (2.5, 3.5, 4.5):
            sel = fk_sp == v
            srcs = []
            if m == "cadence_spm":
                srcs.append(("Fukuchi (force plate)", [r["fp_cadence_spm"] for r in np.array(fk)[sel]]))
            else:
                srcs.append(("Fukuchi current (Harrington, force plate)", [r[f"harr_fp_{fkey}"] for r in np.array(fk)[sel]]))
                if f"gt_as_{fkey}" in fk[0]:
                    srcs.append(("Fukuchi, RIC methods (trochanter hip, analyze_side)",
                                 [r[f"gt_as_{fkey}"] for r in np.array(fk)[sel]]))
            w = 0.25 if v < 4 else 0.5
            for lab, rows in (("RIC healthy, trochanter hip", Hraw), ("RIC healthy, harmonised", H)):
                if m in ("tibia_ic_deg", "tibia_lr_deg", "cadence_spm") and "harmonised" in lab:
                    continue
                vals = [r.get(m, np.nan) for r in rows if abs(r["speed_belt_ms"] - v) <= w]
                srcs.append((f"{lab} ({v - w:.2f}-{v + w:.2f} m/s)", vals))
            for lab, vals in srcs:
                qq = _q(vals)
                print(f"| {v} | {lab} | {np.isfinite(np.asarray(vals, float)).sum()} | " + " | ".join(f_(m, z) for z in qq) + " |")
    # Model-based comparison at the same speed in leg lengths per second.
    print("\n**Model values at the same speed in LL/s (fit line + residual percentile 5/25/50/75/95)**\n")
    ref_r = json.loads(OUT.read_text())
    print("| measure | LL/s | Fukuchi | RIC (harmonised) | RIC (trochanter hip) |\n|---|---|---|---|---|")
    for m in ("reach_ic", "tibia_lr_deg", "knee_flex_ic_deg", "cadence_spm"):
        for vll in (3.0, 4.0, 5.0):
            cols = []
            for name, block in (("fukuchi2017", "measures"), ("ric2024", "measures"), ("ric2024", "measures_trochanter_hip")):
                mm = (reference.load(name) if block == "measures" else ref_r)[block][m]
                cols.append("/".join(f_(m, mm["intercept"] + mm["slope"] * vll + mm["residual_percentiles"][str(p)])
                                     for p in (5, 25, 50, 75, 95)))
            print(f"| {m} | {vll} | " + " | ".join(cols) + " |")

    print("\n## Injured vs healthy (residuals from the healthy harmonised fit)")
    print("| measure | healthy p5/p25/p50/p75/p95 | injured p5/p25/p50/p75/p95 | injured - healthy median (95% CI) | injured above healthy p90 |")
    print("|---|---|---|---|---|")
    for m in MEASURES:
        fm = fit(H, m)
        rh = np.array([r[m] - (fm["intercept"] + fm["slope"] * r["speed_ll"]) for r in H if np.isfinite(r.get(m, np.nan))])
        ri = np.array([r[m] - (fm["intercept"] + fm["slope"] * r["speed_ll"]) for r in I if np.isfinite(r.get(m, np.nan))])
        ci = _boot_ci(ri, rh)
        print(f"| {m} | {'/'.join(f_(m, z) for z in _q(rh))} | {'/'.join(f_(m, z) for z in _q(ri))} | "
              f"{f_(m, np.median(ri) - np.median(rh))} ({f_(m, ci[0])}, {f_(m, ci[1])}) | "
              f"{np.mean(ri > np.percentile(rh, 90)) * 100:.0f}% |")
    print(f"injured runners: n {len(I)}; speed {_q([r['speed_belt_ms'] for r in I], (5, 50, 95)).round(2)}")

    print("\n## s003 (Arellano 2015, 3.0 m/s, height 172 cm)")
    pose = PoseSeq.load(REPO / "data/cache/s003.npz")
    a = analyze_side(pose)
    reach = float(np.median([s.reach_ic for s in a.steps]))
    tib = float(np.median([s.tibia_lr_deg for s in a.steps]))
    vll = 3.0 / (0.49 * 1.72)
    print(f"measured now: reach_ic {reach:.3f}, tibia_lr {tib:.1f} deg, cadence {a.cadence_spm:.0f}; speed {vll:.3f} LL/s")

    def pct_block(mm, value, v):
        resid = value - (mm["intercept"] + mm["slope"] * v)
        ps = sorted((float(k), z) for k, z in mm["residual_percentiles"].items())
        return float(np.interp(resid, [z for _, z in ps], [p for p, _ in ps]))

    def pct_exact(rows, m, value, v):
        """Unclipped percentile from the runner residuals themselves."""
        fm = fit(rows, m)
        res = np.array([r[m] - (fm["intercept"] + fm["slope"] * r["speed_ll"]) for r in rows if np.isfinite(r.get(m, np.nan))])
        return 100.0 * np.mean(res < value - (fm["intercept"] + fm["slope"] * v))

    for m, val in (("reach_ic", 0.34), ("tibia_lr_deg", tib), ("cadence_spm", a.cadence_spm)):
        pf = reference.percentile(m, val, reference.clamp_speed(vll)[0], name="fukuchi2017")
        pr = reference.percentile(m, val, reference.clamp_speed(vll, "ric2024")[0], name="ric2024")
        pt = pct_block(ref_r["measures_trochanter_hip"][m], val, vll)
        print(f"- {m} = {f_(m, val)}: fukuchi2017 {pf:.0f}th; ric2024 (harmonised) {pr:.0f}th "
              f"(unclipped {pct_exact(H, m, val, vll):.1f}); ric2024 trochanter hip {pt:.0f}th "
              f"(unclipped {pct_exact(Hraw, m, val, vll):.1f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    f = sub.add_parser("fetch")
    f.add_argument("--workers", type=int, default=12)
    f.add_argument("--limit", type=int, default=0)
    for name in ("measure", "fukuchi"):
        m = sub.add_parser(name)
        m.add_argument("--workers", type=int, default=8)
    sub.add_parser("build")
    sub.add_parser("report")
    args = ap.parse_args()
    {"index": cmd_index, "fetch": cmd_fetch, "measure": cmd_measure, "fukuchi": cmd_fukuchi,
     "build": cmd_build, "report": lambda a: cmd_report(a)}[args.cmd](args)


if __name__ == "__main__":
    main()
