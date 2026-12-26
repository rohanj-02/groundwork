"""side.py: steps, contacts and landing measures recovered from synthetic runners with a known answer.

Most tests use the "treadmill" synthetic gait (tests/synth.py), which has an exact
initial-contact instant, reach at contact and belt speed.
"""
import dataclasses

import numpy as np
import pytest

from gaitcoach.pose import LM
from gaitcoach.side import PEAK_TO_CONTACT_S, STANCE_SPEED_RATIO, SideAnalysis, Step, analyze_side
from synth import empty_pose, make_runner

FPS_RANGE = [25.0, 30.0, 50.0, 60.0, 120.0, 240.0]


def _med(a: SideAnalysis, attr: str) -> float:
    return float(np.median([getattr(s, attr) for s in a.steps]))


def _contact_errors(a: SideAnalysis, truth) -> np.ndarray:
    allc = np.concatenate(list(truth.contacts.values()))
    return np.array([s.t_contact - allc[np.argmin(np.abs(allc - s.t_contact))] for s in a.steps])


# ---------------------------------------------------------------- recovery across frame rates

@pytest.mark.parametrize("fps", FPS_RANGE)
def test_treadmill_runner_recovered_across_frame_rates(fps):
    pose, truth = make_runner(gait="treadmill", fps=fps)
    a = analyze_side(pose)
    assert a.problems == []
    assert a.facing == "right" and a.near_side == "right"
    assert abs(a.cadence_spm - truth.cadence_spm) < 0.5
    assert len(a.steps) >= 25                              # 10 s at 170 spm is ~28 landings
    assert abs(_med(a, "reach_ic") - truth.reach_ic) < 0.015
    err = _contact_errors(a, truth)
    frame = 1.0 / fps
    assert abs(np.median(err)) < 0.3 * frame               # sub-frame contact timing
    assert np.max(np.abs(err)) < 0.5 * frame + 0.003
    # the synthetic planted ankle moves at exactly belt speed (no 0.70 roll-off as in mocap)
    assert a.stance_foot_speed == pytest.approx(truth.belt_ll_s, rel=0.12)
    # belt speed comes from the lowest toe, which reads belt speed directly
    assert a.toe_speed == pytest.approx(truth.belt_ll_s, rel=0.02)
    assert a.belt_speed == a.toe_speed
    assert a.contact_scatter_ms < 0.25 * frame * 1000 + 1.0
    assert a.leg_px == pytest.approx(truth.leg_px, rel=0.02)
    assert a.valid_leg_frac == 1.0


@pytest.mark.parametrize("fps", FPS_RANGE)
def test_cosine_runner_cadence_across_frame_rates(fps):
    a = analyze_side(make_runner(fps=fps)[0])
    assert a.problems == []
    assert abs(a.cadence_spm - 170.0) < 0.5
    assert 0.2 < _med(a, "reach_ic") < 0.30


@pytest.mark.parametrize("cadence", [140.0, 165.0, 185.0, 210.0])
def test_cadence_recovered_over_running_range(cadence):
    pose, truth = make_runner(gait="treadmill", cadence=cadence, fps=60.0)
    a = analyze_side(pose)
    assert a.problems == []
    assert abs(a.cadence_spm - cadence) < 0.5
    expected_steps = cadence / 60.0 * 10.0
    assert len(a.steps) >= expected_steps - 3


@pytest.mark.parametrize("reach", [0.15, 0.25, 0.35, 0.45])
def test_reach_at_contact_tracks_truth(reach):
    pose, truth = make_runner(gait="treadmill", reach_ic=reach, fps=60.0)
    a = analyze_side(pose)
    assert a.problems == []
    assert abs(_med(a, "reach_ic") - reach) < 0.015
    # loading response is 30 ms later, the foot has moved back with the belt
    assert _med(a, "reach_lr") < _med(a, "reach_ic")


def test_tibia_angle_follows_shin_lean():
    vals = [_med(analyze_side(make_runner(gait="treadmill", tibia_offset_deg=o)[0]), "tibia_lr_deg")
            for o in (-10, 0, 10, 20)]
    assert vals == sorted(vals)
    assert all(np.diff(vals) > 5)             # ~1 degree per degree of lean
    assert vals[0] < 0 < vals[-1]             # sign convention: + = ankle ahead of knee


def test_contact_delay_constant_is_applied_exactly():
    p, _ = make_runner(gait="treadmill", fps=120.0)
    a0, a1 = analyze_side(p, delay_s=0.0), analyze_side(p)
    d = [s1.t_contact - s0.t_contact for s0, s1 in zip(a0.steps, a1.steps)]
    assert np.allclose(d, PEAK_TO_CONTACT_S)


def test_velocity_contact_method_also_runs():
    a = analyze_side(make_runner(gait="treadmill")[0], contact_method="velocity")
    assert a.problems == [] and abs(a.cadence_spm - 170.0) < 0.5


def test_steps_are_well_formed():
    a = analyze_side(make_runner(gait="treadmill")[0])
    idx = [s.index for s in a.steps]
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    assert np.all(np.diff([s.t_contact for s in a.steps]) > 0)
    for s in a.steps:
        assert isinstance(s, Step)
        assert s.side in ("left", "right", "unknown")
        for f in dataclasses.fields(Step):
            v = getattr(s, f.name)
            if isinstance(v, float):
                assert np.isfinite(v), f.name


# ---------------------------------------------------------------- invariances

def test_facing_left_is_a_mirror_image():
    r = analyze_side(make_runner(gait="treadmill", facing="right")[0])
    l = analyze_side(make_runner(gait="treadmill", facing="left")[0])
    assert l.facing == "left" and l.near_side == "left"
    assert l.cadence_spm == pytest.approx(r.cadence_spm, abs=1e-6)
    assert l.stance_foot_speed == pytest.approx(r.stance_foot_speed, rel=1e-9)
    assert l.belt_speed > 0 and r.belt_speed > 0
    for attr in ("reach_ic", "reach_lr", "tibia_lr_deg", "knee_flex_ic_deg", "foot_incl_ic_deg", "t_contact"):
        assert [getattr(s, attr) for s in l.steps] == pytest.approx([getattr(s, attr) for s in r.steps], abs=1e-9), attr
    assert [s.side for s in l.steps] == [s.side for s in r.steps]


@pytest.mark.parametrize("leg_px", [110.0, 400.0, 1000.0])
def test_results_do_not_depend_on_runner_size_in_pixels(leg_px):
    ref = analyze_side(make_runner(gait="treadmill", leg_px=200.0)[0])
    a = analyze_side(make_runner(gait="treadmill", leg_px=leg_px)[0])
    assert a.leg_px == pytest.approx(leg_px, rel=0.02)
    assert a.cadence_spm == pytest.approx(ref.cadence_spm, abs=0.01)
    assert _med(a, "reach_ic") == pytest.approx(_med(ref, "reach_ic"), abs=1e-6)
    assert a.stance_foot_speed == pytest.approx(ref.stance_foot_speed, rel=1e-6)


@pytest.mark.parametrize("belt", [2.5, 3.5, 4.5])
@pytest.mark.parametrize("facing", ["right", "left"])
def test_belt_speed_is_positive_and_scales_with_truth(belt, facing):
    a = analyze_side(make_runner(gait="treadmill", belt=belt, facing=facing)[0])
    assert a.stance_foot_speed > 0 and a.belt_speed > 0
    assert a.stance_foot_speed == pytest.approx(belt, rel=0.12)
    assert a.toe_speed == pytest.approx(belt, rel=0.02) and a.belt_speed == a.toe_speed


@pytest.mark.parametrize("kw", [dict(swap_every=7, noise=1.5), dict(drop_frac=0.1), dict(fps=30.0), dict(fps=240.0)])
def test_toe_speed_survives_label_swaps_gaps_and_frame_rate(kw):
    pose, truth = make_runner(gait="treadmill", **kw)
    assert analyze_side(pose).toe_speed == pytest.approx(truth.belt_ll_s, rel=0.03)


def test_belt_speed_falls_back_to_the_hip_estimate_without_toes():
    pose, truth = make_runner(gait="treadmill")
    pose.xy[:, LM["l_toe"]] = np.nan
    pose.xy[:, LM["r_toe"]] = np.nan
    a = analyze_side(pose)
    assert np.isnan(a.toe_speed)
    if a.steps:      # heel/toe are part of the leg validity mask, so this may also refuse
        assert a.belt_speed == pytest.approx(a.stance_foot_speed / STANCE_SPEED_RATIO)


def test_stance_slope_is_positive_by_construction():
    """Stance samples are chosen as strictly decreasing reach, so the fitted speed is always > 0.

    Current behaviour: the "planted foot does not move backward" problem in analyze_side can
    therefore never be raised. Noted in the test report; not a failure.
    """
    for seed in range(5):
        a = analyze_side(make_runner(gait="treadmill", noise=4.0, seed=seed, swap_every=5)[0])
        assert a.stance_foot_speed > 0
        assert not any("does not move backward" in p for p in a.problems)


# ---------------------------------------------------------------- left / right

@pytest.mark.parametrize("kw", [{}, {"facing": "left"}, {"swap_every": 5}, {"swap_every": 7, "noise": 1.5},
                                {"fps": 30.0}, {"fps": 240.0}, {"occlude_far": "crossing"}])
def test_side_assignment_alternates_and_matches_truth(kw):
    pose, truth = make_runner(gait="treadmill", **kw)
    a = analyze_side(pose)
    assert a.sides_resolved
    for s in a.steps:
        assert s.side == truth.leg_at(s.t_contact), (s.index, s.t_contact)
    # consecutive step numbers alternate legs
    for s0, s1 in zip(a.steps, a.steps[1:]):
        if s1.index - s0.index == 1:
            assert s0.side != s1.side
        if s1.index - s0.index == 2:
            assert s0.side == s1.side


@pytest.mark.parametrize("swap_every", [2, 3, 4, 5, 7, 11])
def test_sides_are_right_or_unknown_never_wrong(swap_every):
    """However often the model swaps labels, a landing is attributed to the right leg or to neither."""
    pose, truth = make_runner(gait="treadmill", swap_every=swap_every, seed=swap_every)
    a = analyze_side(pose)
    sides = {s.side for s in a.steps}
    if a.sides_resolved:
        assert all(s.side == truth.leg_at(s.t_contact) for s in a.steps)
    else:
        assert sides == {"unknown"}


def test_missed_landing_leaves_a_gap_not_a_side_shift():
    pose, truth = make_runner(gait="treadmill", gaps=[(3.0, 3.25)])
    a = analyze_side(pose)
    idx = [s.index for s in a.steps]
    assert any(b - a_ == 2 for a_, b in zip(idx, idx[1:])), "the hidden landing should leave a gap in numbering"
    assert all(s.side == truth.leg_at(s.t_contact) for s in a.steps)


def test_labels_without_side_information_are_not_split_by_leg():
    a = analyze_side(make_runner(gait="treadmill", swap_blocks=True)[0])
    assert a.problems == []
    assert not a.sides_resolved
    assert {s.side for s in a.steps} == {"unknown"}
    assert abs(a.cadence_spm - 170.0) < 0.5


def test_label_swaps_do_not_change_steps_or_reach():
    clean = analyze_side(make_runner(gait="treadmill")[0])
    swapped = analyze_side(make_runner(gait="treadmill", swap_every=2)[0])
    assert len(swapped.steps) == len(clean.steps)
    assert swapped.cadence_spm == pytest.approx(clean.cadence_spm, abs=0.1)
    assert _med(swapped, "reach_ic") == pytest.approx(_med(clean, "reach_ic"), abs=0.005)


# ---------------------------------------------------------------- degraded input

@pytest.mark.parametrize("drop_frac,gap_len", [(0.05, 1), (0.10, 1), (0.10, 3), (0.15, 5)])
def test_dropped_frames(drop_frac, gap_len):
    pose, truth = make_runner(gait="treadmill", drop_frac=drop_frac, gap_len=gap_len, seed=3)
    a = analyze_side(pose)
    assert a.problems == []
    assert abs(a.cadence_spm - truth.cadence_spm) < 0.5
    assert abs(_med(a, "reach_ic") - truth.reach_ic) < 0.015
    assert len(a.steps) >= 12
    assert a.valid_leg_frac == pytest.approx(1 - drop_frac, abs=0.03)


@pytest.mark.parametrize("noise", [1.0, 3.0])
def test_keypoint_jitter(noise):
    pose, truth = make_runner(gait="treadmill", noise=noise, seed=1)
    a = analyze_side(pose)
    assert a.problems == []
    assert abs(a.cadence_spm - truth.cadence_spm) < 1.0
    assert abs(_med(a, "reach_ic") - truth.reach_ic) < 0.02


@pytest.mark.parametrize("frac", [0.03, 0.05])
def test_bystander_frames_do_not_derail_the_runner(frac):
    """A few frames where the tracker latched onto a standing bystander. (At 15% of frames the
    median reach is pulled ~0.06 leg lengths low; pose.extract is meant to drop such frames.)"""
    pose, truth = make_runner(gait="treadmill", bystander_frac=frac, seed=2)
    a = analyze_side(pose)
    assert a.problems == []
    assert abs(a.cadence_spm - truth.cadence_spm) < 1.0
    assert abs(_med(a, "reach_ic") - truth.reach_ic) < 0.02
    assert np.median(np.abs(_contact_errors(a, truth))) < 0.01


def test_far_leg_hidden_while_crossing():
    pose, truth = make_runner(gait="treadmill", occlude_far="crossing")
    a = analyze_side(pose)
    assert a.problems == [] and a.sides_resolved
    assert abs(a.cadence_spm - truth.cadence_spm) < 0.5
    assert all(s.side == truth.leg_at(s.t_contact) for s in a.steps)


def test_far_leg_never_seen_halves_the_step_rate():
    """Current behaviour: with only one leg visible every other landing is missing, so the
    measured step rate is half the true one and legs cannot be told apart. The quality gate
    catches this at normal cadences (see test_quality / test_invariants)."""
    a = analyze_side(make_runner(gait="treadmill", occlude_far="all")[0])
    assert a.cadence_spm == pytest.approx(85.0, abs=0.5)
    assert not a.sides_resolved


def test_slow_motion_file_scales_timing_by_the_fps_ratio():
    pose, truth = make_runner(gait="treadmill", fps=240.0, stored_fps=30.0)
    a = analyze_side(pose)
    assert a.cadence_spm == pytest.approx(170.0 * 30.0 / 240.0, rel=0.01)
    pose.fps = 240.0                                    # what --capture-fps does
    b = analyze_side(pose)
    assert b.cadence_spm == pytest.approx(170.0, abs=0.5)


# ---------------------------------------------------------------- problems instead of numbers

def test_nobody_tracked():
    a = analyze_side(empty_pose())
    assert a.problems == ["legs were not tracked well enough to measure anything"]
    assert a.steps == [] and np.isnan(a.cadence_spm) and not a.sides_resolved


@pytest.mark.parametrize("seconds", [0.8, 1.5])
def test_too_few_steps(seconds):
    a = analyze_side(make_runner(gait="treadmill", seconds=seconds)[0])
    assert len(a.problems) == 1 and "steps found; at least 4 are needed" in a.problems[0]
    assert a.steps == [] and np.isnan(a.cadence_spm)


@pytest.mark.parametrize("fps", [10.0, 15.0])
def test_too_few_frames_per_stance(fps):
    a = analyze_side(make_runner(gait="treadmill", fps=fps)[0])
    assert a.problems == ["too few frames per stance to measure belt speed; a higher frame rate is needed"]
    assert a.steps == []


def test_too_few_usable_landings():
    pose, _ = make_runner(gait="treadmill")
    peaks = [s.frame_peak for s in analyze_side(pose).steps]
    damaged, _ = make_runner(gait="treadmill")
    damaged.xy[[p - 1 for p in peaks[3:]]] = np.nan         # the frame before each peak is needed
    a = analyze_side(damaged)
    assert a.problems == ["only 3 usable landings; at least 4 are needed"]
    assert a.steps == []


def test_problem_strings_are_lowercase_sentences_without_full_stop():
    """quality.gate capitalises them and adds the full stop."""
    for pose in (empty_pose(), make_runner(seconds=1.0)[0], make_runner(gait="treadmill", fps=10.0)[0]):
        for p in analyze_side(pose).problems:
            assert p[0].islower() and not p.endswith(".")
