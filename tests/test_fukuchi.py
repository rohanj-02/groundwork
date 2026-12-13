"""fukuchi.py: geometry helpers on synthetic markers, and the loader on real trials (data tier)."""
from __future__ import annotations

import numpy as np
import pytest

from gaitcoach import fukuchi
from gaitcoach.fukuchi import Trial, _hip_centres, _markers, _rigid_carry, load_trial, subjects, to_pose, truth_landings
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import LM
from gaitcoach.side import analyze_side
from gaitcoach.verdict import LEG_TO_HEIGHT

from conftest import FUKUCHI, need

JOINTS = [f"{s}_{j}" for s in "lr" for j in ("hip", "knee", "ankle", "heel", "toe")]


def _rot(axis_angle):
    a = np.asarray(axis_angle, float)
    th = np.linalg.norm(a)
    if th == 0:
        return np.eye(3)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def test_rigid_carry_recovers_a_point_fixed_to_a_moving_cluster():
    rng = np.random.default_rng(0)
    cluster0 = rng.normal(0, 50, (4, 3))
    point0 = np.array([10.0, -200.0, 30.0])
    T = 20
    Rs = [_rot(rng.normal(0, 0.6, 3)) for _ in range(T)]
    ts = rng.normal(0, 500, (T, 3))
    moving = np.stack([cluster0 @ R.T + t for R, t in zip(Rs, ts)])
    got = _rigid_carry(cluster0, point0, moving)
    want = np.stack([R @ point0 + t for R, t in zip(Rs, ts)])
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_hip_centres_are_mirror_images_below_and_behind_the_asis():
    # pelvis facing +X, up +Y, right +Z (lab axes of the dataset)
    m = {"R.ASIS": np.array([[100.0, 1000.0, 120.0]]), "L.ASIS": np.array([[100.0, 1000.0, -120.0]]),
         "R.PSIS": np.array([[-60.0, 1010.0, 45.0]]), "L.PSIS": np.array([[-60.0, 1010.0, -45.0]])}
    right, left = _hip_centres(m)
    assert right[0, 2] > 0 > left[0, 2]
    assert right[0, 2] == pytest.approx(-left[0, 2])
    assert right[0, 0] == pytest.approx(left[0, 0]) and right[0, 1] == pytest.approx(left[0, 1])
    assert right[0, 1] < 1000.0 and right[0, 0] < 100.0
    assert abs(right[0, 2]) < 120.0                       # inside the ASIS


def test_markers_reader_fills_short_gaps(tmp_path):
    p = tmp_path / "m.txt"
    rows = ["Time\tR.HeelX\tR.HeelY\tR.HeelZ\tL.HeelX\tL.HeelY\tL.HeelZ"]
    for i in range(5):
        ax = "" if i in (1, 2) else f"{10.0 * i}"
        rows.append(f"{i}\t{ax}\t1\t2\t{i}\t{i}\t{i}")
    p.write_text("\n".join(rows) + "\n")
    m = _markers(p)
    assert set(m) == {"R.Heel", "L.Heel"}             # trailing axis letter stripped
    a = m["R.Heel"]
    np.testing.assert_allclose(a[:, 0], [0, 10, 20, 30, 40])
    assert a.shape == (5, 3)


def test_subjects_lists_static_files(tmp_path):
    for name in ("RBDS002static.txt", "RBDS001static.txt", "RBDS001runT25markers.txt", "README.txt"):
        (tmp_path / name).write_text("")
    assert subjects(tmp_path) == ["RBDS001", "RBDS002"]


def _fake_trial(T=300):
    t = np.arange(T) / fukuchi.MARKER_HZ
    joints = {}
    for s, ph in (("l", 0.0), ("r", np.pi)):
        x = 250.0 * np.cos(2 * np.pi * 1.4 * t + ph)
        joints[f"{s}_hip"] = np.stack([np.zeros(T), np.full(T, 950.0), np.zeros(T)], axis=1)
        joints[f"{s}_knee"] = np.stack([0.5 * x + 50, np.full(T, 520.0), np.zeros(T)], axis=1)
        joints[f"{s}_ankle"] = np.stack([x, np.full(T, 90.0), np.zeros(T)], axis=1)
        joints[f"{s}_heel"] = np.stack([x - 40, np.full(T, 40.0), np.zeros(T)], axis=1)
        joints[f"{s}_toe"] = np.stack([x + 140, np.full(T, 30.0), np.zeros(T)], axis=1)
    return Trial("RBDS999", 3.5, joints, 880.0, np.array([0.1, 0.45]), ["left", "right"],
                 np.array([0.25, 0.25]), {"l": 0.0, "r": 0.0})


@pytest.mark.parametrize("fps", [150.0, 75.0, 50.0, 30.0, 25.0])
def test_to_pose_projects_the_sagittal_plane(fps):
    tr = _fake_trial()
    p = to_pose(tr, fps)
    step = int(round(150 / fps))
    assert p.fps == fps and p.n_frames == len(tr.joints["l_hip"][::step])
    np.testing.assert_allclose(p.pt("l_ankle")[:, 0], tr.joints["l_ankle"][::step, 0])
    np.testing.assert_allclose(p.pt("l_ankle")[:, 1], 2000.0 - tr.joints["l_ankle"][::step, 1])
    assert np.isnan(p.pt("nose")).all() and p.vis[:, LM["l_knee"]].min() == 1.0
    assert p.source == "RBDS999-3.5"


@pytest.mark.parametrize("fps", [60.0, 100.0, 40.0])
def test_to_pose_rejects_rates_that_do_not_divide_150(fps):
    with pytest.raises(ValueError):
        to_pose(_fake_trial(), fps)


def test_to_pose_noise_is_seeded():
    a, b = to_pose(_fake_trial(), 50.0, noise_px=5.0, seed=3), to_pose(_fake_trial(), 50.0, noise_px=5.0, seed=3)
    c = to_pose(_fake_trial(), 50.0)
    np.testing.assert_array_equal(a.xy, b.xy)
    assert np.nanstd(a.pt("l_ankle") - c.pt("l_ankle")) == pytest.approx(5.0, rel=0.3)


def test_speed_in_leg_lengths():
    assert _fake_trial().speed_ll == pytest.approx(3.5 * 1000 / 880.0)


# ---------------------------------------------------------------- real trials

@pytest.fixture(scope="module")
def trial():
    need(FUKUCHI / "RBDS001static.txt")
    need(FUKUCHI / "RBDS001runT35markers.txt")
    return load_trial(FUKUCHI, "RBDS001", "T35")


@pytest.mark.data
def test_real_trial_loads_with_plausible_anatomy_and_contacts(trial):
    assert trial.subject == "RBDS001" and trial.speed_ms == 3.5
    assert set(JOINTS) <= set(trial.joints)
    n = len(trial.joints["r_hip"])
    assert all(v.shape == (n, 3) and np.isfinite(v).all() for v in trial.joints.values())
    assert 700 < trial.leg_mm < 1050
    lo, hi = __import__("gaitcoach.reference", fromlist=["load"]).load()["speed_ll_range"]
    assert lo <= trial.speed_ll <= hi
    c = trial.contacts_s
    assert len(c) > 40 and np.all(np.diff(c) > 0.15)
    cad = 60.0 / np.median(np.diff(c))
    assert 150 < cad < 200
    alt = np.mean([a != b for a, b in zip(trial.contact_side, trial.contact_side[1:])])
    assert alt > 0.95
    dur = trial.contact_time_s[np.isfinite(trial.contact_time_s)]
    assert 0.15 < np.median(dur) < 0.35
    # right hip is on the runner's right (+Z), knees below hips
    assert np.median(trial.joints["r_hip"][:, 2] - trial.joints["l_hip"][:, 2]) > 0
    assert np.median(trial.joints["l_knee"][:, 1]) < np.median(trial.joints["l_hip"][:, 1])


@pytest.mark.data
def test_real_trial_truth_landings_are_plausible(trial):
    tl = truth_landings(trial)
    assert len(tl) >= len(trial.contacts_s) - 2
    reach = np.median([x["reach_ic"] for x in tl])
    assert 0.12 < reach < 0.35
    assert -10 < np.median([x["tibia_lr_deg"] for x in tl]) < 10
    assert 0 < np.median([x["knee_flex_ic_deg"] for x in tl]) < 30
    assert all(np.isfinite(x["reach_ic"]) for x in tl)


@pytest.mark.data
@pytest.mark.parametrize("fps", [150.0, 75.0, 50.0, 30.0])
def test_side_analysis_agrees_with_force_plates(trial, fps):
    a = analyze_side(to_pose(trial, fps))
    assert a.problems == []
    fp_cadence = 60.0 / np.median(np.diff(trial.contacts_s))
    assert abs(a.cadence_spm - fp_cadence) < 1.5
    tt = trial.contacts_s
    nearest = [int(np.argmin(np.abs(tt - s.t_contact))) for s in a.steps]
    err = np.array([s.t_contact - tt[i] for s, i in zip(a.steps, nearest)])
    assert abs(np.median(err)) < 0.010                       # PROGRESS: bias about -1 ms
    assert np.mean(np.abs(err) < 0.5 / fps + 0.02) > 0.9
    assert len(a.steps) >= 0.9 * len(tt)
    assert a.sides_resolved
    assert np.mean([s.side == trial.contact_side[i] for s, i in zip(a.steps, nearest)]) > 0.95
    truth = np.median([x["reach_ic"] for x in truth_landings(trial)])
    assert abs(np.median([s.reach_ic for s in a.steps]) - truth) < 0.03
    # the documented 0.70 stance-speed ratio (10-90% of runners: 0.60-0.80; wider at 30 fps)
    assert 0.55 < a.stance_foot_speed / trial.speed_ll < 0.9


@pytest.mark.data
def test_reference_runner_is_judged_and_not_flagged_likely(trial):
    height_cm = trial.leg_mm / LEG_TO_HEIGHT / 10.0
    pose = to_pose(trial, 50.0)
    # to_pose exports legs only; the view classifier needs a torso, so put shoulders above the hips
    hip = (pose.pt("l_hip") + pose.pt("r_hip")) / 2
    for s in ("l_shoulder", "r_shoulder"):
        pose.xy[:, LM[s]] = hip + [0.0, -0.6 * trial.leg_mm]
    f, _ = build_findings(pose, speed_ms=trial.speed_ms, height_cm=height_cm)
    assert f["quality"]["ok"], f["quality"]["reasons"]
    assert f["verdict"]["level"] in ("not_detected", "possible")
    reach = {s["id"]: s for s in f["verdict"]["signs"]}["reach_ic"]
    assert 10 < reach["percentile"] < 90


@pytest.mark.data
def test_stride_close_to_force_plate_on_one_trial(trial):
    """Speed entered: stride length is off only by the step-rate error. Across all 95 trials at 50 fps the
    10-90% error is -0.5 to +0.5% (scripts/validate_stride.py, docs/validation/stride.md); 1% leaves room."""
    from gaitcoach.side import analyze_side
    from gaitcoach.verdict import resolve_speed, stride_length

    dt = np.diff(trial.contacts_s)
    dt = dt[(dt > 0.5 * np.median(dt)) & (dt < 1.5 * np.median(dt))]
    truth_m = trial.speed_ms * 2 * float(np.median(dt))
    a = analyze_side(to_pose(trial, 50.0))
    st = stride_length(a.cadence_spm, resolve_speed(a, trial.speed_ms, None))
    assert st["stride_m"] == pytest.approx(truth_m, rel=0.01)
