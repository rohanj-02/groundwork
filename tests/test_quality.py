"""quality.py: view classification, and every refusal reason / warning firing exactly when it should.

Boundary tests call `gate` with a hand-built SideAnalysis so each condition is isolated;
end-to-end tests check that realistic synthetic clips trip the intended reason.
"""
import dataclasses

import numpy as np
import pytest

from gaitcoach import quality
from gaitcoach.pose import LM
from gaitcoach.side import SideAnalysis, Step, analyze_side
from synth import empty_pose, make_runner


def _side(n_steps=20, leg_px=200.0, valid=1.0, cadence=170.0, resolved=True, problems=()):
    steps = [Step(index=i, side="left" if i % 2 else "right", t_contact=0.35 * i, frame_peak=10 * i,
                  reach_ic=0.25, reach_lr=0.2, tibia_lr_deg=0.0, knee_flex_ic_deg=10.0, foot_incl_ic_deg=5.0)
             for i in range(n_steps)]
    return SideAnalysis(facing="right", near_side="right", leg_px=leg_px, valid_leg_frac=valid, belt_speed=4.0,
                        cadence_spm=cadence, contact_scatter_ms=5.0, sides_resolved=resolved, stance_foot_speed=2.8,
                        steps=steps, problems=list(problems))


@pytest.fixture
def good_pose():
    return make_runner(gait="treadmill", fps=60.0)[0]


def _has(texts, needle):
    return any(needle in t for t in texts)


# ---------------------------------------------------------------- view

def test_classify_side_view(good_pose):
    assert quality.classify_view(good_pose) == "side"
    assert quality.classify_view(make_runner(facing="left")[0]) == "side"


def test_classify_front_back_view():
    assert quality.classify_view(make_runner(view="front")[0]) == "front_back"


def test_classify_unknown_when_nothing_tracked():
    assert quality.classify_view(empty_pose()) == "unknown"
    assert quality.classify_view(empty_pose(n=0)) == "unknown"


@pytest.mark.parametrize("half_gap,expected", [(5.0, "side"), (10.0, "side"), (13.0, "front_back"), (40.0, "front_back")])
def test_view_threshold_is_hip_width_over_torso(half_gap, expected):
    """Threshold: median |l_hip - r_hip| / torso < 0.2 is a side view (torso is 120 px here)."""
    p = make_runner(seconds=2.0)[0]
    hip = p.xy[:, [LM["l_hip"], LM["r_hip"]], 0].mean(axis=1)
    p.xy[:, LM["l_hip"], 0] = hip + half_gap
    p.xy[:, LM["r_hip"], 0] = hip - half_gap
    assert quality.classify_view(p) == expected


def test_view_uses_the_median_so_a_few_bad_frames_do_not_flip_it(good_pose):
    good_pose.xy[:20, LM["l_hip"], 0] += 80
    assert quality.classify_view(good_pose) == "side"


def test_tracked_fraction(good_pose):
    assert quality.tracked_fraction(good_pose) == 1.0
    assert quality.tracked_fraction(empty_pose()) == 0.0
    assert quality.tracked_fraction(empty_pose(n=0)) == 0.0
    good_pose.xy[:150] = np.nan
    assert quality.tracked_fraction(good_pose) == pytest.approx(0.75)


# ---------------------------------------------------------------- the gate, one condition at a time

def test_clean_clip_passes_with_no_reasons(good_pose):
    g = quality.gate(good_pose, "side", _side())
    assert g["ok"] and g["reasons"] == [] and g["warnings"] == []
    m = g["metrics"]
    assert m["view"] == "side" and m["fps"] == 60.0 and m["frames"] == good_pose.n_frames
    assert m["duration_s"] == pytest.approx(good_pose.n_frames / 60.0)
    assert {"leg_px", "valid_leg_frames", "steps", "cadence_spm", "tracked_frames"} <= set(m)


def test_gate_without_side_analysis_has_no_side_metrics(good_pose):
    g = quality.gate(good_pose, "front_back", None)
    assert not g["ok"] and len(g["reasons"]) == 1 and "side view" in g["reasons"][0]
    assert "leg_px" not in g["metrics"]


@pytest.mark.parametrize("tracked,refused", [(0.79, True), (0.80, False), (1.0, False)])
def test_tracked_fraction_boundary(good_pose, tracked, refused):
    n = good_pose.n_frames
    good_pose.xy[: int(round((1 - tracked) * n))] = np.nan
    g = quality.gate(good_pose, "side", _side())
    assert _has(g["reasons"], "only tracked in") == refused
    assert g["ok"] == (not refused)


@pytest.mark.parametrize("fps,reason,warning", [(15.0, True, False), (23.9, True, False), (24.0, False, True),
                                                (49.9, False, True), (50.0, False, False), (240.0, False, False)])
def test_frame_rate_boundaries(good_pose, fps, reason, warning):
    good_pose.fps = fps
    g = quality.gate(good_pose, "side", _side())
    assert _has(g["reasons"], "at least 24 is needed") == reason
    assert _has(g["warnings"], "frames per second") == warning
    assert g["ok"] == (not reason)


@pytest.mark.parametrize("view", ["front_back", "unknown"])
def test_non_side_view_refused(good_pose, view):
    g = quality.gate(good_pose, view, None)
    assert _has(g["reasons"], "does not look like a side view")


@pytest.mark.parametrize("leg_px,refused", [(99.0, True), (100.0, False), (float("nan"), False)])
def test_small_runner_boundary(good_pose, leg_px, refused):
    g = quality.gate(good_pose, "side", _side(leg_px=leg_px))
    assert _has(g["reasons"], "small in the frame") == refused


@pytest.mark.parametrize("valid,refused", [(0.69, True), (0.70, False)])
def test_valid_leg_fraction_boundary(good_pose, valid, refused):
    g = quality.gate(good_pose, "side", _side(valid=valid))
    assert _has(g["reasons"], "legs could only be measured") == refused


@pytest.mark.parametrize("n,refused", [(4, True), (7, True), (8, False), (30, False)])
def test_minimum_landings_boundary(good_pose, n, refused):
    g = quality.gate(good_pose, "side", _side(n_steps=n))
    assert _has(g["reasons"], "landings were measured") == refused


def test_landing_count_reason_is_not_duplicated_when_side_reported_a_problem(good_pose):
    s = _side(n_steps=0, cadence=float("nan"), resolved=False, problems=["only 3 steps found; at least 4 are needed"])
    g = quality.gate(good_pose, "side", s)
    assert g["reasons"] == ["Only 3 steps found; at least 4 are needed."]
    assert g["warnings"] == []                         # no "left/right" warning without steps


@pytest.mark.parametrize("cad,refused", [(110.0, True), (119.9, True), (120.0, False), (230.0, False),
                                         (230.1, True), (float("nan"), False)])
def test_cadence_range_boundary(good_pose, cad, refused):
    g = quality.gate(good_pose, "side", _side(cadence=cad))
    assert _has(g["reasons"], "outside the range for running") == refused
    if refused:
        assert _has(g["reasons"], "slow-motion")


def test_unresolved_sides_is_a_warning_not_a_refusal(good_pose):
    g = quality.gate(good_pose, "side", _side(resolved=False))
    assert g["ok"] and _has(g["warnings"], "could not be told apart")


def test_side_problems_become_sentences(good_pose):
    s = _side(n_steps=0, problems=["legs were not tracked well enough to measure anything", "second problem"])
    g = quality.gate(good_pose, "side", s)
    assert "Legs were not tracked well enough to measure anything." in g["reasons"]
    assert "Second problem." in g["reasons"]


def test_reasons_and_warnings_are_strings_and_ok_matches_reasons(good_pose):
    for s in (_side(), _side(leg_px=50, valid=0.2, cadence=50, n_steps=3)):
        for view in ("side", "front_back"):
            g = quality.gate(good_pose, view, s)
            assert all(isinstance(r, str) and r.endswith(".") for r in g["reasons"] + g["warnings"])
            assert g["ok"] == (g["reasons"] == [])


# ---------------------------------------------------------------- realistic clips through analyze_side

def _gate(pose):
    view = quality.classify_view(pose)
    side = analyze_side(pose) if view == "side" else None
    return quality.gate(pose, view, side)


@pytest.mark.parametrize("kw,needle", [
    (dict(drop_frac=0.3, gap_len=2), "only tracked in"),
    (dict(fps=20.0), "clip is 20 frames per second"),
    (dict(view="front"), "does not look like a side view"),
    (dict(leg_px=80.0), "small in the frame"),
    (dict(seconds=2.5), "landings were measured"),
    (dict(seconds=1.5), "steps found"),
    (dict(fps=240.0, stored_fps=30.0), "slow-motion"),
    (dict(cadence=110.0), "outside the range for running"),
    (dict(occlude_far="all"), "outside the range for running"),     # one visible leg halves the step rate
    (dict(fps=12.0), "too few frames per stance"),
])
def test_realistic_failures_are_refused_with_the_right_reason(kw, needle):
    g = _gate(make_runner(gait="treadmill", **kw)[0])
    assert not g["ok"]
    assert _has([r.lower() for r in g["reasons"]], needle.lower()), g["reasons"]


@pytest.mark.parametrize("fps,stored", [(30.0, 60.0), (60.0, 120.0)])
def test_frame_rate_overstated_twofold_is_refused(fps, stored):
    g = _gate(make_runner(gait="treadmill", fps=fps, stored_fps=stored)[0])
    assert not g["ok"], g["metrics"]


def test_heel_and_toe_missing_makes_legs_unmeasurable_but_body_tracked():
    pose = make_runner(gait="treadmill")[0]
    for s in "lr":
        for part in ("heel", "toe"):
            pose.xy[::3, LM[f"{s}_{part}"]] = np.nan          # every third frame
            pose.xy[1::3, LM[f"{s}_{part}"]] = np.nan         # and the next: 2/3 of frames
    g = _gate(pose)
    assert g["metrics"]["tracked_frames"] == 1.0
    assert not g["ok"]
    assert _has(g["reasons"], "legs could only be measured in 33%")
    # Current behaviour: side.py also reports "too few frames per stance ... higher frame rate",
    # which is misleading for a 60 fps clip whose feet are hidden; the legs reason is the true one.


@pytest.mark.parametrize("kw", [{}, dict(facing="left"), dict(fps=30.0), dict(fps=240.0), dict(drop_frac=0.1),
                                dict(swap_every=7, noise=1.5), dict(occlude_far="crossing"), dict(seconds=3.0)])
def test_realistic_good_clips_pass(kw):
    g = _gate(make_runner(gait="treadmill", **kw)[0])
    assert g["ok"], g["reasons"]


def test_30fps_clip_passes_with_a_warning():
    g = _gate(make_runner(gait="treadmill", fps=30.0)[0])
    assert g["ok"] and _has(g["warnings"], "30 frames per second")


def test_gate_does_not_modify_the_side_analysis(good_pose):
    s = _side()
    before = dataclasses.asdict(s)
    quality.gate(good_pose, "side", s)
    assert dataclasses.asdict(s) == before
