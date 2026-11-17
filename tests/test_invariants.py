"""Property-style invariants of the whole engine (build_findings) over many synthetic runners.

These assert structure and logic, not wording: the feedback/verdict text is owned
elsewhere and changes. Each property is checked over a grid of runners rather
than with a property-testing library (hypothesis is not installed).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np
import pytest

from gaitcoach import feedback as fb
from gaitcoach.pipeline import build_findings
from synth import empty_pose, make_runner

SEVERITY = {"not_detected": 0, "possible": 1, "likely": 2}
LEVELS = {"likely", "possible", "not_detected", "inconclusive"}
ENTERED = dict(speed_ms=3.0, height_cm=175.0)

# name -> (runner kwargs or a ready PoseSeq factory, build_findings kwargs, expected gate ok)
SCENARIOS = {
    "clean": (dict(gait="treadmill"), {}, True),
    "clean_entered": (dict(gait="treadmill"), ENTERED, True),
    "overstride_entered": (dict(gait="treadmill", reach_ic=0.42), ENTERED, True),
    "overstride_estimated": (dict(gait="treadmill", reach_ic=0.35), {}, True),
    "short_reach": (dict(gait="treadmill", reach_ic=0.12), {}, True),
    "left_30fps": (dict(gait="treadmill", facing="left", fps=30.0), {}, True),
    "fps240": (dict(gait="treadmill", fps=240.0), ENTERED, True),
    "sides_unresolved": (dict(gait="treadmill", swap_blocks=True), {}, True),
    "jitter_swaps": (dict(gait="treadmill", swap_every=7, noise=2.0), {}, True),
    "cosine_legacy": (dict(reach_peak=0.45), ENTERED, True),
    "speed_off_reference": (dict(gait="treadmill"), dict(speed_ms=7.5, height_cm=150.0), True),
    "speed_only": (dict(gait="treadmill"), dict(speed_ms=3.2), True),
    "height_only": (dict(gait="treadmill"), dict(height_cm=190.0), True),
    "front_view": (dict(view="front"), {}, False),
    "short_clip": (dict(gait="treadmill", seconds=2.5), {}, False),
    "very_short_clip": (dict(gait="treadmill", seconds=1.5), ENTERED, False),
    "dropped_frames": (dict(gait="treadmill", drop_frac=0.3, gap_len=2), {}, False),
    "slow_motion": (dict(gait="treadmill", fps=240.0, stored_fps=30.0), {}, False),
    "tiny_runner": (dict(gait="treadmill", leg_px=80.0), ENTERED, False),
    "fps20": (dict(gait="treadmill", fps=20.0), {}, False),
    "fps12": (dict(gait="treadmill", fps=12.0), {}, False),
    "one_leg_visible": (dict(gait="treadmill", occlude_far="all"), {}, False),
    "nobody": ("empty", {}, False),
    "zero_frames": ("zero", {}, False),
}
OK = [k for k, v in SCENARIOS.items() if v[2]]
REFUSED = [k for k, v in SCENARIOS.items() if not v[2]]


@lru_cache(maxsize=None)
def findings_for(name: str) -> dict:
    spec, kw, _ = SCENARIOS[name]
    pose = empty_pose() if spec == "empty" else empty_pose(n=0) if spec == "zero" else make_runner(**spec)[0]
    return build_findings(pose, **kw)[0]


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text)


def _numeric_values(x, out=None) -> list[float]:
    out = [] if out is None else out
    if isinstance(x, bool) or x is None:
        return out
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _numeric_values(v, out)
    elif isinstance(x, list):
        for v in x:
            _numeric_values(v, out)
    return out


def _grounded(num: str, values: list[float]) -> bool:
    """num is a value from findings (or 100x a fraction) rounded to the precision it is written with."""
    nd = len(num.split(".")[1]) if "." in num else 0
    target = float(num)
    for v in values:
        for cand in (abs(v), abs(v) * 100.0):
            if abs(round(cand, nd) - target) < 10 ** (-nd) / 2 + 1e-9:
                return True
    return False


# ---------------------------------------------------------------- every scenario: structure

@pytest.mark.parametrize("name", list(SCENARIOS))
def test_findings_are_strict_json(name):
    f = findings_for(name)
    s = json.dumps(f, allow_nan=False)
    assert json.loads(s) == f


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_gate_outcome_and_level_agree(name):
    f = findings_for(name)
    assert f["quality"]["ok"] is SCENARIOS[name][2], f["quality"]["reasons"]
    assert f["verdict"]["level"] in LEVELS
    assert (f["verdict"]["level"] == "inconclusive") == (not f["quality"]["ok"])
    assert bool(f["quality"]["reasons"]) == (not f["quality"]["ok"])


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_cues_come_from_the_rule_and_fit_the_level(name, rule):
    f = findings_for(name)
    by_id = {c["id"]: c for c in rule["cues"]}
    ids = [c["id"] for c in f["feedback"]["cues"]]
    assert len(ids) == len(set(ids))
    for c in f["feedback"]["cues"]:
        assert c["id"] in by_id
        assert f["verdict"]["level"] in by_id[c["id"]]["when"]
        assert c["text"] == by_id[c["id"]]["text"]


@pytest.mark.parametrize("name", REFUSED)
def test_refused_clips_only_ever_suggest_refilming(name):
    f = findings_for(name)
    assert {c["id"] for c in f["feedback"]["cues"]} <= {"refilm"}
    assert f["verdict"]["signs"] == [] and f["speed"] is None


@pytest.mark.parametrize("name", OK)
def test_judged_clip_numbers_are_internally_consistent(name):
    f = findings_for(name)
    v, sp, sm = f["verdict"], f["speed"], f["summary"]
    assert v["level"] in SEVERITY
    assert sp["low"] <= sp["ll_per_s"] <= sp["high"]
    assert sm["steps"] == len(f["steps"]) >= 8
    assert v["signs"], "a judged clip has measured signs"
    for s in v["signs"]:
        assert 5.0 <= s["percentile"] <= 95.0
        lo, hi = s["percentile_range"]
        assert lo - 1e-9 <= s["percentile"] <= hi + 1e-9
        assert s["q25"] <= s["median"] <= s["q75"]
        assert s["n"] == len(f["steps"])
        refs = [s["reference"][k] for k in ("10", "25", "50", "75", "90")]
        assert refs == sorted(refs)
        for leg, d in s["by_leg"].items():
            assert leg in ("left", "right") and d["n"] >= 3
    if not sm["sides_resolved"]:
        assert all(s["by_leg"] == {} for s in v["signs"])
    cr = sm["cadence_reference"]
    assert cr["10"] <= cr["50"] <= cr["90"]


@pytest.mark.parametrize("name", OK)
def test_speed_source_matches_what_was_entered(name):
    f = findings_for(name)
    entered = SCENARIOS[name][1].get("speed_ms")
    assert f["speed"]["speed_ms"] == entered
    if entered is None:
        assert "estimated" in f["speed"]["source"]


def test_speed_outside_reference_is_flagged():
    f = findings_for("speed_off_reference")
    assert all(s["speed_outside_reference"] for s in f["verdict"]["signs"])
    assert f["verdict"]["notes"]
    assert not any(s["speed_outside_reference"] for s in findings_for("clean_entered")["verdict"]["signs"])


# ---------------------------------------------------------------- monotonicity

def _sweep(param: str, values, **kw):
    out = []
    for v in values:
        f, _ = build_findings(make_runner(gait="treadmill", **{param: v})[0], **kw)
        assert f["quality"]["ok"], (param, v, f["quality"]["reasons"])
        signs = {s["id"]: s for s in f["verdict"]["signs"]}
        out.append((SEVERITY[f["verdict"]["level"]], signs))
    return out


@pytest.mark.parametrize("speed_kw", [ENTERED, {}], ids=["speed_entered", "speed_estimated"])
def test_more_reach_never_lowers_reach_percentile_or_severity(speed_kw):
    rows = _sweep("reach_ic", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50], **speed_kw)
    sev = [r[0] for r in rows]
    pct = [r[1]["reach_ic"]["percentile"] for r in rows]
    med = [r[1]["reach_ic"]["median"] for r in rows]
    assert med == sorted(med)
    assert all(b >= a - 1e-9 for a, b in zip(pct, pct[1:])), pct
    assert sev == sorted(sev), sev
    assert sev[0] == 0 and sev[-1] >= 1                  # the sweep spans "not detected" to flagged


@pytest.mark.parametrize("speed_kw", [ENTERED, {}], ids=["speed_entered", "speed_estimated"])
def test_more_shin_lean_never_lowers_tibia_percentile_or_severity(speed_kw):
    rows = _sweep("tibia_offset_deg", [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0], **speed_kw)
    sev = [r[0] for r in rows]
    pct = [r[1]["tibia_lr"]["percentile"] for r in rows]
    assert all(b >= a - 1e-9 for a, b in zip(pct, pct[1:])), pct
    assert sev == sorted(sev), sev


def test_faster_entered_speed_never_raises_reach_percentile():
    pose = make_runner(gait="treadmill", reach_ic=0.30)[0]
    pcts = []
    for v in (2.5, 3.0, 3.5, 4.0, 4.5):
        f, _ = build_findings(pose, speed_ms=v, height_cm=175.0)
        pcts.append({s["id"]: s["percentile"] for s in f["verdict"]["signs"]}["reach_ic"])
    assert all(b <= a + 1e-9 for a, b in zip(pcts, pcts[1:])), pcts


def test_taller_runner_at_same_speed_never_lowers_reach_percentile():
    pose = make_runner(gait="treadmill", reach_ic=0.30)[0]
    pcts = []
    for h in (155.0, 170.0, 185.0, 200.0):
        f, _ = build_findings(pose, speed_ms=3.5, height_cm=h)
        pcts.append({s["id"]: s["percentile"] for s in f["verdict"]["signs"]}["reach_ic"])
    assert all(b >= a - 1e-9 for a, b in zip(pcts, pcts[1:])), pcts


# ---------------------------------------------------------------- symmetry

@pytest.mark.parametrize("kw", [dict(facing="left"), dict(leg_px=400.0), dict(swap_every=5)])
def test_verdict_unchanged_by_facing_scale_and_label_swaps(kw):
    base = build_findings(make_runner(gait="treadmill", reach_ic=0.33)[0], **ENTERED)[0]
    other = build_findings(make_runner(gait="treadmill", reach_ic=0.33, **kw)[0], **ENTERED)[0]
    assert other["verdict"]["level"] == base["verdict"]["level"]
    for a, b in zip(base["verdict"]["signs"], other["verdict"]["signs"]):
        assert b["percentile"] == pytest.approx(a["percentile"], abs=1.0)


# ---------------------------------------------------------------- speed uncertainty

def test_likely_is_reachable_when_speed_is_entered():
    f = build_findings(make_runner(gait="treadmill", reach_ic=0.45)[0], **ENTERED)[0]
    assert f["verdict"]["level"] == "likely"


def test_uncertain_speed_tempers_a_borderline_verdict():
    """At the boundary the speed range decides the answer, so a note is added and "likely" is not claimed."""
    f = findings_for("overstride_estimated")
    assert f["verdict"]["level"] != "likely"


# Regression guard. The original verdict.judge only demoted "likely" when the two ends of the speed
# range disagreed, so extreme clips with a video-estimated speed were called "likely" (present when this
# suite was written on 16 Nov 2026; fixed in verdict.py by the concurrent advice work).
@pytest.mark.parametrize("kw", [dict(gait="treadmill", reach_ic=0.40), dict(gait="treadmill", reach_ic=0.50),
                                dict(gait="treadmill", reach_ic=0.45, facing="left", fps=30.0),
                                dict(reach_peak=0.55)])
def test_never_likely_when_speed_is_estimated_from_video(kw):
    f = build_findings(make_runner(**kw)[0])[0]
    assert f["speed"]["speed_ms"] is None
    assert f["verdict"]["level"] != "likely"


# ---------------------------------------------------------------- the template summary is grounded

def _without_feedback(f):
    return {k: v for k, v in f.items() if k != "feedback"}


@pytest.mark.parametrize("name", OK)
def test_every_number_in_a_judged_template_summary_is_in_the_findings(name):
    f = findings_for(name)
    assert f["feedback"]["source"] == "template"
    values = _numeric_values(_without_feedback(f))
    nums = _numbers(f["feedback"]["summary"])
    assert nums, "a judged summary states its measurements"
    for n in nums:
        assert _grounded(n, values), f"{n} in {f['feedback']['summary']!r}"


@pytest.mark.parametrize("name", OK)
def test_judged_template_passes_the_validator(name, rule):
    f = findings_for(name)
    reply = {"summary": f["feedback"]["summary"], "cue_ids": [c["id"] for c in f["feedback"]["cues"]]}
    assert fb.validate(reply, f, rule) == []


@pytest.mark.parametrize("name", ["front_view", "slow_motion", "tiny_runner"])
def test_refusal_template_without_threshold_numbers_passes_the_validator(name, rule):
    f = findings_for(name)
    reply = {"summary": f["feedback"]["summary"], "cue_ids": [c["id"] for c in f["feedback"]["cues"]]}
    assert fb.validate(reply, f, rule) == []


@pytest.mark.parametrize("name", ["dropped_frames", "short_clip", "very_short_clip", "fps20", "nobody"])
def test_refusal_template_passes_the_validator(name, rule):
    f = findings_for(name)
    reply = {"summary": f["feedback"]["summary"], "cue_ids": [c["id"] for c in f["feedback"]["cues"]]}
    assert fb.validate(reply, f, rule) == []


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_findings_are_deterministic(name):
    spec, kw, _ = SCENARIOS[name]
    if isinstance(spec, str):
        pytest.skip("empty poses are trivially deterministic")
    a = build_findings(make_runner(**spec)[0], **kw)[0]
    assert json.dumps(a, sort_keys=True) == json.dumps(findings_for(name), sort_keys=True)
