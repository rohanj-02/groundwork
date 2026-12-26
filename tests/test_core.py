"""The original core tests: a synthetic side-view runner through the whole engine.

The runner generator now lives in tests/synth.py.
"""
import numpy as np
import pytest

from gaitcoach import feedback as fb
from gaitcoach import quality, reference
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import LM
from gaitcoach.side import PEAK_TO_CONTACT_S, analyze_side
from gaitcoach.verdict import _level, load_rule
from synth import synthetic_side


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
    f, _ = build_findings(synthetic_side(reach_peak=0.45, cadence=150.0), speed_ms=3.0, height_cm=175)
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
