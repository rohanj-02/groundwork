"""feedback.trace: every sentence of a model's reply cites facts, and its numbers and topics come from those facts.

A reply is a list of sentences, each with the ids of the facts it states (feedback.fact_table). The checks here are
on top of feedback.validate, which still runs on the joined text.
"""
from __future__ import annotations

import pytest

from gaitcoach import feedback as fb
from gaitcoach.pipeline import build_findings
from synth import make_runner
from test_invariants import SCENARIOS, findings_for

ENTERED = dict(speed_ms=3.0, height_cm=175.0)


@pytest.fixture(scope="module")
def possible():
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.35)[0], **ENTERED)
    assert f["verdict"]["level"] == "possible"
    return f


def _reply(*sentences, cue_ids=None, f=None, rule=None):
    cues = cue_ids if cue_ids is not None else fb.available_cue_ids(f, rule)[:1]
    return {"sentences": [{"text": t, "facts": facts} for t, facts in sentences], "cue_ids": cues}


# ---------------------------------------------------------------- the fact table

def test_fact_table_ids_and_values(possible, rule):
    facts = fb.fact_table(possible, rule)
    assert {"verdict", "reach", "shin", "knee", "step_rate", "speed", "stride", "confidence"} <= set(facts)
    assert all(set(v) >= {"about", "values"} for v in facts.values())
    reach = {e["id"]: e for e in possible["advice"]["evidence"]}["reach_ic"]
    assert any(abs(x - reach["value"]) < 0.01 for x in facts["reach"]["values"]["ll"])
    assert reach["percentile"] in facts["reach"]["values"]["percentile"]
    st = possible["summary"]["stride"]["stride_m"]
    assert facts["stride"]["values"]["m"] and abs(facts["stride"]["values"]["m"][0] - st) < 1e-9
    assert "0.36 leg lengths" in facts["reach"]["about"]


def test_refused_clip_has_only_the_reasons_and_the_verdict(rule):
    f = findings_for("front_view")
    facts = fb.fact_table(f, rule)
    assert "verdict" in facts and any(k.startswith("refused.") for k in facts)
    assert not {"reach", "shin", "step_rate", "stride"} & set(facts)


# ---------------------------------------------------------------- what passes

@pytest.mark.parametrize("name", [k for k, v in SCENARIOS.items() if v[0] not in ("empty", "zero")])
def test_the_templates_own_sentences_trace(name, rule):
    """Engine-written text, traced by fb.auto_trace, must pass: the checker may not reject the truth."""
    f = findings_for(name)
    t = fb.template(f, rule)
    reply = {"sentences": fb.auto_trace(t["summary"], f, rule), "cue_ids": t["cue_ids"]}
    assert fb.trace(reply, f, rule) == []


def test_a_faithful_hand_written_reply_traces(possible, rule):
    reply = _reply(
        ("Your foot landed further ahead of your hips than most reference runners, at 0.36 leg lengths "
         "(above the 95th percentile).", ["reach"]),
        ("Your shin angle just after landing was around the 25th percentile, so it does not stand out.", ["shin"]),
        ("With only one of the two signs standing out, overstriding is possible rather than likely.", ["verdict"]),
        ("Confidence in this result is high for a single clip.", ["confidence"]),
        f=possible, rule=rule)
    assert fb.trace(reply, possible, rule) == []


def test_stride_and_step_rate_can_be_quoted_when_cited(possible, rule):
    st = possible["summary"]["stride"]["stride_m"]
    reply = _reply(
        ("Your foot landed further ahead of your hips than most reference runners, so overstriding is possible.",
         ["reach", "verdict"]),
        (f"Your stride was {st:.2f} m at 170 steps per minute.", ["stride", "step_rate"]),
        ("Confidence in this result is high for a single clip.", ["confidence"]),
        f=possible, rule=rule)
    assert fb.trace(reply, possible, rule) == []


# ---------------------------------------------------------------- what is rejected

BASE = [("Overstriding is possible in this clip.", ["verdict"]),
        ("Confidence in this result is high for a single clip.", ["confidence"])]

REJECTS = {
    "invented_number": ([("Your foot landed 0.41 leg lengths ahead of your hips.", ["reach"])], None, "number"),
    # 95 is the reach percentile; the global validator accepts it, tracing does not
    "borrowed_number": ([("Your shin angle just after landing was around the 95th percentile.", ["shin"])], None,
                        "number"),
    "wrong_unit": ([("Your foot landed 0.36 degrees ahead of your hips.", ["reach"])], None, "number"),
    "uncited_topic": ([("Your foot landed far ahead at 170 steps per minute.", ["reach"])], None, "step rate"),
    "no_facts": ([("Your foot landed further ahead than most.", [])], None, "cites no facts"),
    "unknown_fact": ([("Your heart rate was steady.", ["heart_rate"])], None, "unknown fact"),
    "filler_without_topic": ([("That is worth knowing about.", ["reach"])], None, "does not state"),
    "wrong_direction": ([("Your shin angle stands out, higher than most reference runners.", ["shin"])], None,
                        "stands out"),
    "overstated_verdict": ([("You are definitely overstriding.", ["verdict"])], None, "certainty"),
    "invented_cue": ([], ["barefoot_drills"], "unknown cue"),
    "cue_not_for_clip": ([], ["refilm"], "does not apply"),
}


@pytest.mark.parametrize("case", list(REJECTS))
def test_trace_rejects(case, possible, rule):
    extra, cues, why = REJECTS[case]
    reply = _reply(*(BASE + extra), cue_ids=cues, f=possible, rule=rule)
    errs = fb.trace(reply, possible, rule)
    assert any(why in e for e in errs), errs


@pytest.mark.parametrize("reply, why", [
    ({"summary": "Overstriding is possible.", "cue_ids": ["cadence_up"]}, "no sentences"),
    ({"sentences": "Overstriding is possible.", "cue_ids": []}, "no sentences"),
    ({"sentences": [{"text": "", "facts": ["verdict"]}], "cue_ids": []}, "empty"),
    ({"sentences": [{"text": "Overstriding is possible.", "facts": "verdict"}], "cue_ids": []}, "list"),
    ("not an object", "not a JSON object"),
])
def test_malformed_replies_are_rejected(reply, why, possible, rule):
    assert any(why in e for e in fb.trace(reply, possible, rule))


def test_a_sentence_with_two_claims_needs_both_facts(possible, rule):
    reply = _reply(*BASE, ("Your foot landed far ahead, and your shin angle was around the 25th percentile.", ["reach"]),
                   f=possible, rule=rule)
    assert any("shin" in e for e in fb.trace(reply, possible, rule))


def test_refused_clip_cannot_gain_a_measurement(rule):
    f = findings_for("front_view")
    reply = {"sentences": [{"text": "Your shin angle looked fine.", "facts": ["refused.1"]}], "cue_ids": ["refilm"]}
    assert any("no fact for" in e for e in fb.trace(reply, f, rule))


def test_template_feedback_carries_its_trace(possible, rule):
    fbk = possible["feedback"]
    assert fbk["source"] == "template"
    assert " ".join(s["text"] for s in fbk["trace"]) == fbk["summary"]
    assert fb.trace({"sentences": fbk["trace"], "cue_ids": [c["id"] for c in fbk["cues"]]}, possible, rule) == []
