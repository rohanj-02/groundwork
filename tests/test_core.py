import numpy as np
import pytest

from gaitcoach import feedback as fb
from gaitcoach import quality, reference
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import LM, N_LANDMARKS, PoseSeq
from gaitcoach.side import PEAK_TO_CONTACT_S, analyze_side
from gaitcoach.verdict import _level, load_rule


def synthetic_side(fps=60.0, seconds=10.0, cadence=170.0, reach_peak=0.30, swap_every=0, noise=0.0, seed=0):
    """Side-view runner facing image-right with a known step rate and peak reach.

    Each ankle's forward offset from the hip follows a smooth cycle that peaks
    at reach_peak leg lengths; legs are half a stride apart.
    """
    n = int(fps * seconds)
    t = np.arange(n) / fps
    stride = 120.0 / cadence
    thigh = shank = 100.0
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    hip = np.array([400.0, 300.0])
    rng = np.random.default_rng(seed)
    for s, phase in (("l", 0.0), ("r", 0.5)):
        ph = 2 * np.pi * (t / stride + phase)
        ax = hip[0] + 200.0 * (reach_peak * np.cos(ph) - 0.05)
        ay = hip[1] + 185.0 - 25.0 * np.clip(np.sin(ph), 0, None)       # lifts during swing
        # knee from two-circle intersection, bending forward
        dx, dy = ax - hip[0], ay - hip[1]
        d = np.hypot(dx, dy)
        a = d / 2
        hgt = np.sqrt(np.clip(thigh ** 2 - a ** 2, 0, None))
        kx = hip[0] + dx / 2 + hgt * dy / d
        ky = hip[1] + dy / 2 - hgt * dx / d
        for name, x, y in (("hip", np.full(n, hip[0] + (2 if s == "l" else -2)), np.full(n, hip[1])),
                           ("knee", kx, ky), ("ankle", ax, ay), ("heel", ax - 8, ay + 12), ("toe", ax + 30, ay + 14)):
            xy[:, LM[f"{s}_{name}"], 0] = x
            xy[:, LM[f"{s}_{name}"], 1] = y
    xy[:, LM["l_shoulder"]] = hip + [3, -120]
    xy[:, LM["r_shoulder"]] = hip + [-3, -120]
    if noise:
        xy += rng.normal(0, noise, xy.shape)
    if swap_every:
        pairs = [(LM[f"l_{k}"], LM[f"r_{k}"]) for k in ("knee", "ankle", "heel", "toe")]
        for i in range(0, n, swap_every):
            for a_, b_ in pairs:
                xy[i, [a_, b_]] = xy[i, [b_, a_]]
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=np.ones((n, N_LANDMARKS)), fps=fps,
                   width=800, height=600, source="synthetic.mp4")


@pytest.mark.parametrize("fps", [30.0, 60.0, 120.0])
def test_cadence_and_reach_recovered(fps):
    a = analyze_side(synthetic_side(fps=fps, cadence=170.0, reach_peak=0.30))
    assert not a.problems
    assert a.facing == "right"
    assert abs(a.cadence_spm - 170.0) < 1.0
    assert a.sides_resolved
    # contact is read 30 ms after the peak, so reach is a little below the peak value
    med = np.median([s.reach_ic for s in a.steps])
    assert 0.2 < med < 0.30
    sides = [s.side for s in a.steps]
    assert all(x != y for x, y in zip(sides, sides[1:]))


def test_label_swaps_and_noise_do_not_break_steps():
    clean = analyze_side(synthetic_side())
    messy = analyze_side(synthetic_side(swap_every=7, noise=1.5))
    assert abs(messy.cadence_spm - clean.cadence_spm) < 1.0
    assert abs(len(messy.steps) - len(clean.steps)) <= 2
    assert abs(np.median([s.reach_ic for s in messy.steps]) - np.median([s.reach_ic for s in clean.steps])) < 0.02


def test_contact_delay_constant_is_applied():
    p = synthetic_side(fps=120.0)
    a0 = analyze_side(p, delay_s=0.0)
    a1 = analyze_side(p)
    d = np.median([s1.t_contact - s0.t_contact for s0, s1 in zip(a0.steps, a1.steps)])
    assert abs(d - PEAK_TO_CONTACT_S) < 1e-6


def test_reference_percentile_is_monotonic_and_speed_aware():
    ps = [reference.percentile("reach_ic", v, 3.5) for v in (0.15, 0.22, 0.30)]
    assert ps == sorted(ps) and ps[0] < 25 and ps[-1] > 75
    assert reference.percentile("reach_ic", 0.27, 3.0) > reference.percentile("reach_ic", 0.27, 5.0)
    assert abs(reference.percentile("reach_ic", reference.expected("reach_ic", 4.0, 50), 4.0) - 50) < 1e-6


def test_level_logic():
    assert _level([95, 92], 75, 90) == "likely"
    assert _level([95, 40], 75, 90) == "possible"
    assert _level([80, 78], 75, 90) == "possible"
    assert _level([80, 40], 75, 90) == "not_detected"


def test_quality_gate_refuses_front_view_and_short_clip():
    p = synthetic_side(seconds=10)
    assert quality.classify_view(p) == "side"
    wide = synthetic_side()
    wide.xy[:, LM["l_hip"], 0] += 40
    wide.xy[:, LM["r_hip"], 0] -= 40
    assert quality.classify_view(wide) == "front_back"
    f, _ = build_findings(wide)
    assert f["verdict"]["level"] == "inconclusive" and f["quality"]["reasons"]
    f, _ = build_findings(synthetic_side(seconds=2.0))
    assert f["verdict"]["level"] == "inconclusive"


def test_findings_and_template_agree():
    f, _ = build_findings(synthetic_side(reach_peak=0.45), speed_ms=3.0, height_cm=175)
    assert f["verdict"]["level"] in ("likely", "possible")
    assert f["feedback"]["source"] == "template"
    assert fb.validate({"summary": f["feedback"]["summary"], "cue_ids": [c["id"] for c in f["feedback"]["cues"]]},
                       f, load_rule("overstride")) == []


def test_validator_rejects_invented_content():
    rule = load_rule("overstride")
    f, _ = build_findings(synthetic_side(reach_peak=0.45), speed_ms=3.0, height_cm=175)
    bad = [
        {"summary": "Your reach is 0.77 leg lengths.", "cue_ids": []},                      # number not measured
        {"summary": "You are overstriding.", "cue_ids": ["barefoot_drills"]},               # unknown cue
        {"summary": "This will cause a stress fracture.", "cue_ids": []},                   # diagnostic term
        {"summary": "There is no sign of overstriding here.", "cue_ids": []},               # contradicts verdict
        {"summary": "You are overstriding.", "cue_ids": ["keep_going"]},                    # cue for a different verdict
        {"summary": "", "cue_ids": []},
    ]
    for reply in bad:
        assert fb.validate(reply, f, rule), reply
    assert fb.validate({"summary": "Your foot is landing a long way ahead of your hips.", "cue_ids": ["cadence_up"]}, f, rule) == []
