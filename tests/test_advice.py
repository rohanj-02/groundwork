"""Advice quality: the rubric from scripts/eval_advice.py as tests, plus the structured fields,
the hardened validator and the model path with the new facts (httpx mocked, no network)."""
from __future__ import annotations

import importlib.util
import json

import httpx
import pytest

from gaitcoach import feedback as fb
from gaitcoach.cli import report_md
from gaitcoach.pipeline import build_findings
from synth import make_runner
from conftest import REPO

_spec = importlib.util.spec_from_file_location("eval_advice", REPO / "scripts" / "eval_advice.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

SYNTH = list(ev.SCENARIOS)
REAL = [pytest.param(n, marks=pytest.mark.data) for n in ev.REAL]


def _real_or_skip(name):
    if name in ev.REAL and name not in ev.available_scenarios():
        pytest.skip(f"cached pose for {name} not on disk")


# ---------------------------------------------------------------- rubric over every scenario

@pytest.mark.parametrize("check", list(ev.CHECKS) + ["expected"])
@pytest.mark.parametrize("name", SYNTH + REAL)
def test_rubric(name, check):
    _real_or_skip(name)
    errs = ev.evaluate(name)[check]
    assert errs == [], errs


@pytest.mark.parametrize("case", ev.red_team(), ids=lambda c: f"{c[0]}-{c[1]}")
def test_validator_red_team(case):
    label, scen, want_reject, rejected, errs = case
    assert rejected == want_reject, (label, errs)


# ---------------------------------------------------------------- structured fields

PARTS = {"headline", "observation", "evidence", "interpretation", "recommendation", "confidence"}


@pytest.mark.parametrize("name", SYNTH)
def test_findings_carry_the_five_parts_and_keep_old_keys(name):
    f = ev.findings_for(name)
    assert PARTS <= set(f["advice"])
    assert {"summary", "source", "rejected", "cues"} <= set(f["feedback"])
    for c in f["feedback"]["cues"]:
        assert set(c) == {"id", "text", "evidence_tier", "citations"}
    json.dumps(f["advice"], allow_nan=False)
    if f["verdict"]["level"] != "inconclusive":
        roles = {e["role"] for e in f["advice"]["evidence"]}
        assert {"sign", "information", "context"} <= roles
        assert all(not e["used_in_verdict"] for e in f["advice"]["evidence"] if e["role"] != "sign")
        assert f["advice"]["confidence"]["level"] in ("low", "moderate", "high")
        assert f["verdict"]["supporting"] and f["summary"]["cadence_context"]


def test_supporting_sign_does_not_change_the_verdict():
    """Knee bend is information only: the level depends on the two signs alone."""
    f = ev.findings_for("borderline")
    v = f["verdict"]
    from gaitcoach.verdict import _level
    assert _level([s["percentile"] for s in v["signs"]], v["possible_percentile"], v["likely_percentile"]) \
        in (v["level"], v.get("uncapped_level"))


def test_cadence_target_is_relative_to_the_runner():
    for name, target in (("very_low_cadence", (147, 154)), ("overstrider_entered", (160, 165))):       # from 140 and 150
        rec = next(r for r in ev.findings_for(name)["advice"]["recommendation"] if r["id"] == "cadence_up")
        assert (rec["target"]["low_spm"], rec["target"]["high_spm"]) == target
    for name in ("step_rate_in_the_goal", "very_high_cadence"):
        assert "cadence_up" not in [r["id"] for r in ev.findings_for(name)["advice"]["recommendation"]]


def test_estimated_speed_states_what_entering_it_changes():
    a = ev.findings_for("video_speed")["advice"]
    assert a["confidence"]["level"] != "high"
    assert any("Enter your treadmill speed" in w for w in a["what_would_change"])
    assert ev.findings_for("video_speed")["verdict"]["level"] != "likely"


def test_refused_rear_view_says_what_to_do():
    a = ev.findings_for("front_view")["advice"]
    assert a["recommendation"][0]["id"] == "refilm_side"
    assert "side" in a["recommendation"][0]["text"] and "side" in a["observation"]


# ---------------------------------------------------------------- report

@pytest.mark.parametrize("name", SYNTH)
def test_report_headline_once_and_summary_does_not_repeat_it(name):
    f = ev.findings_for(name)
    md = report_md(f)
    head = fb.LEVEL_TEXT[f["verdict"]["level"]]
    assert md.count(head) == 1
    assert not f["feedback"]["summary"].startswith(head)


def test_report_shows_the_five_parts_for_a_judged_clip():
    md = report_md(ev.findings_for("borderline"))
    for h in ("## What was measured", "## What it might mean", "## What to try", "## How sure is this"):
        assert h in md
    assert "**Confidence:" in md and "The verdict doesn't use it" in md


def test_report_renders_old_findings_without_advice():
    f = dict(ev.findings_for("borderline"))
    f.pop("advice")
    md = report_md(f)
    assert "## How sure is this" in md and "medical" not in md.lower()


# ---------------------------------------------------------------- validator specifics

@pytest.fixture(scope="module")
def judged():
    return ev.findings_for("borderline")


@pytest.fixture(scope="module")
def rule_():
    from gaitcoach.verdict import load_rule
    return load_rule("overstride")


@pytest.mark.parametrize("text", [
    "Your step rate was one hundred and ninety-nine steps per minute.",       # words
    "Your foot landed 12 percent further ahead than typical.",                # % not in findings
    "Your foot landed 0.30 leg lengths ahead.",                              # trailing zero is not a free pass
    "About 8.5 degrees of shin angle.",                                       # degrees not measured
])
def test_validator_rejects_ungrounded_numbers(judged, rule_, text):
    assert fb.validate({"summary": text, "cue_ids": ["cadence_up"]}, judged, rule_)


def test_validator_accepts_the_computed_cadence_target(judged, rule_):
    t = next(r["target"] for r in judged["advice"]["recommendation"] if r["id"] == "cadence_up")
    ok = (f"Overstriding is possible. Your step rate was {t['measured_spm']} steps per minute; the first cue's "
          f"range of {t['low_spm']} to {t['high_spm']} steps per minute is 5 to 10 percent above it.")
    assert fb.validate({"summary": ok, "cue_ids": ["cadence_up"]}, judged, rule_) == []
    bad = ok.replace(f"{t['high_spm']} steps", f"{t['high_spm'] + 7} steps")
    assert fb.validate({"summary": bad, "cue_ids": ["cadence_up"]}, judged, rule_)


def test_quality_reasons_may_be_repeated_on_a_refused_clip(rule_):
    f, _ = build_findings(make_runner(gait="treadmill", seconds=2.5)[0])
    reason = f["quality"]["reasons"][0]
    assert fb.validate({"summary": reason, "cue_ids": ["refilm"]}, f, rule_) == []


# ---------------------------------------------------------------- model path with the structured facts

class _Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"role": "assistant", "content": self._c}}


def test_ollama_prompt_carries_structured_facts_and_validates(monkeypatch, judged, rule_):
    calls = []
    good = fb.template(judged, rule_)
    replies = [json.dumps({"sentences": [{"text": "You are overstriding.", "facts": ["verdict"]}],
                           "cue_ids": ["cadence_up"]}),
               json.dumps({"sentences": fb.auto_trace(good["summary"], judged, rule_), "cue_ids": good["cue_ids"]})]

    def fake(url, timeout=None, json=None, **kw):
        calls.append(json)
        return _Resp(replies.pop(0))
    monkeypatch.setattr(httpx, "post", fake)
    out = fb.ollama_feedback(judged, rule_, "m:1")
    assert out["source"] == "ollama:m:1" and len(out["rejected"]) == 1
    assert any("hedge" in e or "possible" in e for e in out["rejected"][0])
    prompt = calls[0]["messages"][0]["content"]
    a = judged["advice"]
    for piece in (a["observation"], a["interpretation"], a["confidence"]["text"]):
        assert json.dumps(piece)[1:-1] in prompt
    target = next(r["target_text"] for r in a["recommendation"] if r["id"] == "cadence_up")
    assert target in prompt


def test_ollama_feedback_computes_advice_for_findings_without_it(monkeypatch, judged, rule_):
    f = {k: v for k, v in judged.items() if k not in ("advice", "feedback")}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    out = fb.ollama_feedback(f, rule_, "m:1")
    assert out["source"] == "template" and out["summary"] == fb.template(judged, rule_)["summary"]


@pytest.mark.parametrize("speed, height, ask", [
    (None, None, "Enter your treadmill speed and height to narrow this down."),
    (None, 175.0, "Enter your treadmill speed to narrow this down."),
    (3.0, None, "Enter your height to narrow this down."),
    (3.0, 175.0, None),
])
def test_speed_note_only_asks_for_details_that_are_missing(speed, height, ask):
    """Reach 0.284 reads "possible" at the slow end of the speed range and "not detected" at the fast end."""
    f = build_findings(make_runner(gait="treadmill", reach_ic=0.284, fps=60.0)[0], speed, height)[0]
    note = next(n for n in f["verdict"]["notes"] if n.startswith("Your speed is uncertain in this clip"))
    assert note.endswith(ask) if ask else "Enter" not in note
