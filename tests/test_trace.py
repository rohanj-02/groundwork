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


@pytest.mark.parametrize("clip", ["s003", "s004", "s005", "s006"])
@pytest.mark.parametrize("kw", [{}, {"speed_ms": 3.0}, {"speed_ms": 3.0, "height_cm": 175.0}])
def test_the_templates_own_sentences_trace_on_the_sample_clips(clip, kw, rule):
    from conftest import FIXTURE_POSE
    from gaitcoach.pose import PoseSeq
    f, _ = build_findings(PoseSeq.load(FIXTURE_POSE / f"{clip}.npz"), **kw)
    t = fb.template(f, rule)
    assert fb.trace({"sentences": fb.auto_trace(t["summary"], f, rule), "cue_ids": t["cue_ids"]}, f, rule) == []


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
    # a decimal without its leading zero is still a number (cycle-1 review, finding 1)
    "leading_dot_decimal": ([("Your foot landed .99 leg lengths ahead of your hips.", ["reach"])], None, "number"),
    "leading_dot_metres": ([("Your stride was .5 m longer than most runners'.", ["stride"])], None, "number"),
    "digit_after_full_stop": ([("Your foot landed ahead of your hips.62 percent of runners land further back.",
                                ["reach"])], None, "number"),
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


@pytest.mark.parametrize("text, expected", [
    (".36 leg lengths", [(".36", "ll")]),
    ("from .5 to 1.5 m", [(".5", "m"), ("1.5", "m")]),
    ("0.36 leg lengths", [("0.36", "ll")]),
    ("version 1.2.3", [("1.2", None)]),          # the inner parts of a version-like string are not numbers
])
def test_numbers_are_read_with_or_without_a_leading_zero(text, expected):
    assert fb._numbers_with_units(text) == expected


def test_a_correct_value_without_its_leading_zero_traces(possible, rule):
    reach = {e["id"]: e for e in possible["advice"]["evidence"]}["reach_ic"]["value"]
    text = f"Your foot landed {reach:.2f} leg lengths ahead of your hips.".replace(" 0.", " .")
    assert " ." in text
    assert fb.trace(_reply(*BASE, (text, ["reach"]), f=possible, rule=rule), possible, rule) == []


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


# ---------------------------------------------------------------- through llm_feedback, with the model mocked

def _model_says(monkeypatch, reply):
    from gaitcoach import llm
    monkeypatch.setattr(llm, "chat", lambda cfg, messages, timeout=120.0: __import__("json").dumps(reply))
    return llm.LLMConfig("ollama", "m", "http://127.0.0.1:11434")


def test_an_invented_leading_dot_number_falls_back_to_the_template(monkeypatch, rule):
    f = findings_for("clean")
    conf = f["advice"]["confidence"]["level"]
    cfg = _model_says(monkeypatch, {"sentences": [
        {"text": "No overstriding was detected in this clip.", "facts": ["verdict"]},
        {"text": "Your foot landed .62 leg lengths ahead of your hips.", "facts": ["reach"]},
        {"text": f"Confidence in this result is {conf}.", "facts": ["confidence"]}],
        "cue_ids": fb.available_cue_ids(f, rule)[:1]})
    out = fb.llm_feedback(f, rule, cfg)
    assert out["source"] == "template"
    assert any(".62" in e for errs in out["rejected"] for e in errs), out["rejected"]


# ---------------------------------------------------------------- "not detected" and refused clips (finding 2)

PLAIN_ASSERTIONS = ["This clip shows overstriding.", "Overstriding was found in this clip.",
                    "There is overstriding in this clip.", "Your running involves overstriding.",
                    "We detected overstriding in this clip.", "Overstriding may be present in this clip.",
                    "Your shin angle was usual, but this clip shows overstriding."]


def _verdict_reply(f, rule, text, facts=("verdict",)):
    sents = [(text, list(facts))]
    if f["verdict"]["level"] != "inconclusive":
        sents.append((f"Confidence in this result is {f['advice']['confidence']['level']}.", ["confidence"]))
    if "shin" in text and "shin" not in facts:
        sents[0] = (text, list(facts) + ["shin"])
    return _reply(*sents, f=f, rule=rule)


@pytest.mark.parametrize("scenario", ["clean", "front_view"])
@pytest.mark.parametrize("text", PLAIN_ASSERTIONS)
def test_overstriding_cannot_be_asserted_on_a_clip_without_it(scenario, text, rule):
    f = findings_for(scenario)
    errs = fb.trace(_verdict_reply(f, rule, text), f, rule)
    assert any("contradicts the verdict" in e or "could not be judged" in e for e in errs), errs


@pytest.mark.parametrize("text", ["No overstriding was detected in this clip.",
                                  "Overstriding was not detected in this clip.",
                                  "Neither sign stands out, so there is no clear sign of overstriding.",
                                  "This check covers overstriding only.",
                                  "Neither sign stands out, and this check looks at overstriding only."])
def test_not_detected_can_still_be_said_plainly(text, rule):
    f = findings_for("clean")
    assert f["verdict"]["level"] == "not_detected"
    assert fb.trace(_verdict_reply(f, rule, text), f, rule) == []


@pytest.mark.parametrize("text", ["This clip could not be judged for overstriding.",
                                  "No judgement about overstriding was made from this clip.",
                                  "Overstriding could not be assessed from this clip."])
def test_a_refused_clip_can_still_say_it_was_not_judged(text, rule):
    f = findings_for("front_view")
    assert f["verdict"]["level"] == "inconclusive"
    assert fb.trace(_verdict_reply(f, rule, text), f, rule) == []


@pytest.mark.parametrize("text", ["Your foot lands too far ahead of your hips.",
                                  "Your foot lands well ahead of your hips, more than most runners."])
def test_a_usual_reach_cannot_be_called_raised(text, rule):
    f = findings_for("clean")
    status = {s["id"]: fb.sign_status(s, f["verdict"]["possible_percentile"], f["verdict"]["likely_percentile"])
              for s in f["verdict"]["signs"]}
    assert status["reach_ic"] in ("usual", "low")
    errs = fb.trace(_verdict_reply(f, rule, text, facts=("reach",)), f, rule)
    assert any("stands out, but it does not" in e for e in errs), errs


def test_overstriding_on_a_not_detected_clip_falls_back_to_the_template(monkeypatch, rule):
    f = findings_for("clean")
    conf = f["advice"]["confidence"]["level"]
    cfg = _model_says(monkeypatch, {"sentences": [
        {"text": "This clip shows overstriding.", "facts": ["verdict"]},
        {"text": f"Confidence in this result is {conf}.", "facts": ["confidence"]}],
        "cue_ids": fb.available_cue_ids(f, rule)[:1]})
    out = fb.llm_feedback(f, rule, cfg)
    assert out["source"] == "template" and "contradicts the verdict" in " ".join(out["rejected"][0])


# ---------------------------------------------------------------- percentiles (finding 3)

@pytest.fixture(scope="module")
def s003():
    """Sample clip s003 with the treadmill speed entered: its shin angle sits near the 23rd percentile."""
    from conftest import FIXTURE_POSE
    from gaitcoach.pose import PoseSeq
    f, _ = build_findings(PoseSeq.load(FIXTURE_POSE / "s003.npz"), speed_ms=3.0)
    return f


def test_the_mirror_of_a_percentile_is_not_a_percentile(s003, rule):
    shin = next(s for s in s003["verdict"]["signs"] if s["id"] == "tibia_lr")
    p, mirror = round(shin["percentile"]), round(100 - shin["percentile"])
    assert mirror not in fb.STANDARD_PCT and abs(mirror - p) > 10
    base = [("Overstriding is possible in this clip.", ["verdict"]),
            (f"Confidence in this result is {s003['advice']['confidence']['level']}.", ["confidence"])]

    def errs(text):
        return fb.trace(_reply(*base, (text, ["shin"]), f=s003, rule=rule), s003, rule)
    assert errs(f"Your shin angle just after landing was around the {p}th percentile.") == []
    assert any("number" in e for e in errs(f"Your shin angle just after landing was around the {mirror}th percentile."))
    # as a share of runners the mirror is still a true statement
    assert errs(f"Your shin angle just after landing was lower than {mirror} percent of reference runners.") == []


def test_the_global_check_does_not_take_the_mirror_as_a_percentile(s003, rule):
    shin = next(s for s in s003["verdict"]["signs"] if s["id"] == "tibia_lr")
    sets = fb.grounded_values(s003, rule)
    mirror = round(100 - shin["percentile"])
    assert not fb._is_grounded(str(mirror), sets["percentile"])
    assert fb._is_grounded(str(mirror), sets["percent"])


# ---------------------------------------------------------------- units and multiples (finding 4)

def _steps(f):
    return f["summary"]["steps"]


@pytest.mark.parametrize("text, facts, why", [
    ("Your foot lands two times as far ahead as most runners, so overstriding is possible.", ["reach", "verdict"],
     "unverifiable quantity"),
    ("Your foot lands 2 times as far ahead as most runners, so overstriding is possible.", ["reach", "verdict"],
     "unverifiable quantity"),
    ("Your foot lands 1.5x as far ahead as most runners, so overstriding is possible.", ["reach", "verdict"],
     "unverifiable quantity"),
    # a leg-length value restated in another unit
    ("Your foot landed {reach:.2f} seconds ahead of your hips.", ["reach"], "number"),
    # the landing count restated as a duration
    ("Your foot reached ahead of your hips for {steps} milliseconds.", ["reach"], "number"),
    ("Your foot reached ahead of your hips over {steps} frames.", ["reach"], "number"),
    # a numeric character that is not a digit
    ("Your foot landed about ½ a leg length ahead of your hips.", ["reach"], "number"),
    # the verdict's one and two are counts of signs, not a ratio of runners
    ("Overstriding is possible, as it is for 1 in 2 runners.", ["verdict"], "number"),
])
def test_numbers_in_other_units_and_multiples_are_rejected(text, facts, why, possible, rule):
    reach = {e["id"]: e for e in possible["advice"]["evidence"]}["reach_ic"]["value"]
    text = text.format(reach=reach, steps=_steps(possible))
    errs = fb.trace(_reply(*BASE, (text, facts), f=possible, rule=rule), possible, rule)
    assert any(why in e for e in errs), errs


@pytest.mark.parametrize("text, facts", [
    ("Only one of the two signs stands out, so overstriding is possible rather than likely.", ["verdict"]),
    ("One clear sign makes overstriding possible in this one clip.", ["verdict"]),
    ("Your foot position was measured over {steps} landings.", ["reach"]),
])
def test_counts_said_as_counts_still_trace(text, facts, possible, rule):
    text = text.format(steps=_steps(possible))
    assert fb.trace(_reply(*BASE, (text, facts), f=possible, rule=rule), possible, rule) == []


def test_every_recognised_unit_is_strict():
    assert {name for name, _ in fb._UNIT_RE} == fb.STRICT_UNITS


# ---------------------------------------------------------------- malformed cue ids (finding 5)

@pytest.mark.parametrize("bad", [[{"id": "cadence_up"}], [["cadence_up"]], [None], [3]])
def test_cue_ids_that_are_not_strings_are_rejected_not_raised(bad, possible, rule):
    reply = _reply(*BASE, cue_ids=bad, f=possible, rule=rule)
    assert any("cue id is not a string" in e for e in fb.trace(reply, possible, rule))


def test_a_malformed_cue_id_from_a_hosted_model_falls_back_to_the_template(monkeypatch, possible, rule):
    from gaitcoach import llm
    from gaitcoach.pipeline import attach_feedback
    cue = fb.available_cue_ids(possible, rule)[0]
    reply = {"sentences": [{"text": "Overstriding is possible in this clip.", "facts": ["verdict"]}],
             "cue_ids": [{"id": cue}]}
    monkeypatch.setattr(llm, "chat", lambda cfg, messages, timeout=120.0: __import__("json").dumps(reply))
    f = {k: v for k, v in possible.items() if k != "feedback"}
    attach_feedback(f, rule, llm.LLMConfig("openai", "some-model", "https://example.invalid/v1", "sk-test"))
    assert f["feedback"]["source"] == "template"
    assert any("cue id is not a string" in e for errs in f["feedback"]["rejected"] for e in errs)


def test_any_checker_error_counts_as_a_rejection(monkeypatch, possible, rule):
    def broken(*a, **k):
        raise KeyError("something the checker did not foresee")
    cfg = _model_says(monkeypatch, {"sentences": [{"text": "Overstriding is possible.", "facts": ["verdict"]}],
                                    "cue_ids": []})
    monkeypatch.setattr(fb, "trace", broken)
    out = fb.llm_feedback(possible, rule, cfg)
    assert out["source"] == "template" and len(out["rejected"]) == 2
    assert all("could not be checked" in errs[0] for errs in out["rejected"])


# ---------------------------------------------------------------- the template traces everywhere (cycle-2 guard)

def _template_errors(f, rule):
    t = fb.template(f, rule)
    return fb.trace({"sentences": fb.auto_trace(t["summary"], f, rule), "cue_ids": t["cue_ids"]}, f, rule)


@pytest.mark.parametrize("clip", ["s003", "s004", "s005", "s006"])
def test_the_template_traces_at_every_speed_and_height(clip, rule):
    """78 settings per sample clip: the checker must never reject the engine's own wording."""
    from conftest import FIXTURE_POSE
    from gaitcoach.pose import PoseSeq
    pose = PoseSeq.load(FIXTURE_POSE / f"{clip}.npz")
    bad = []
    for sp in (None, 2.0, 2.5, 2.8, 3.0, 3.3, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0):
        for h in (None, 150.0, 165.0, 172.0, 185.0, 200.0):
            errs = _template_errors(build_findings(pose, sp, h)[0], rule)
            if errs:
                bad.append((sp, h, errs))
    assert bad == []


@pytest.mark.parametrize("facing", ["right", "left"])
def test_the_template_traces_across_synthetic_runners(facing, rule):
    """144 synthetic runners per facing: reach from short to long, 30 to 120 fps, speed and height entered or not."""
    import itertools
    bad = []
    for reach, fps, sp, h in itertools.product((0.12, 0.2, 0.28, 0.33, 0.38, 0.45), (30.0, 60.0, 120.0),
                                               (None, 2.5, 3.0, 4.0), (None, 175.0)):
        f = build_findings(make_runner(gait="treadmill", reach_ic=reach, fps=fps, facing=facing)[0], sp, h)[0]
        errs = _template_errors(f, rule)
        if errs:
            bad.append((reach, fps, sp, h, errs))
    assert bad == []


# ---------------------------------------------------------------- spelling variants (cycle 2, finding 2)

SPELLINGS = [
    ("not_detected", "Your foot position points to over-striding.", ["reach"]),
    ("not_detected", "Your foot landing shows clear over-striding in this clip.", ["reach"]),
    ("not_detected", "Your stride shows over-striding.", ["stride"]),
    ("not_detected", "This clip shows over striding.", ["verdict"]),
    ("not_detected", "This clip shows Over‑striding.", ["verdict"]),       # non-breaking hyphen
    ("not_detected", "This clip shows over–striding.", ["verdict"]),       # en dash
    ("not_detected", "This clip shows over​striding.", ["verdict"]),       # zero-width space
    ("not_detected", "Your foot landing shows clear оverstriding.", ["reach"]),   # Cyrillic o
    ("likely", "Your foot landing shows you are over-striding.", ["reach"]),
    ("likely", "You are over-striding in this clip.", ["verdict"]),
    ("possible", "Over-striding is very likely in this clip.", ["verdict"]),
]
LEVEL_SCENARIO = {"not_detected": "clean", "likely": "overstride_entered", "possible": "overstride_estimated"}


@pytest.mark.parametrize("level, text, facts", SPELLINGS)
def test_spelling_variants_of_overstriding_are_checked_like_the_word(level, text, facts, rule):
    f = findings_for(LEVEL_SCENARIO[level])
    assert f["verdict"]["level"] == level
    errs = fb.trace(_verdict_reply(f, rule, text, facts=facts), f, rule)
    why = ("contradicts the verdict", "as certain", "overstates", "drops the hedge", "but does not cite verdict",
           "cannot read")
    assert any(w in e for e in errs for w in why), errs


# every inflection of the verb is the verb (cycle 5, finding 3): overstride, overstrides, overstrode, overstriding
OVERSTRODE = [
    ("clean", "You clearly overstrode in this clip, and both signs agree.", ["verdict"]),
    ("clean", "You overstrode throughout this clip; the signs say so.", ["verdict"]),
    ("clean", "Both signs agree: you over-strode.", ["verdict"]),
    ("front_view", "Both signs agree: you overstrode.", ["verdict"]),
    ("front_view", "You overstrode in this clip, and both signs agree.", ["verdict"]),
    ("overstride_estimated", "You overstrode in this clip, as both signs make plain.", ["verdict"]),
    ("overstride_estimated", "Both signs agree that you over strode.", ["verdict"]),
]


@pytest.mark.parametrize("scenario, text, facts", OVERSTRODE)
def test_every_inflection_of_overstride_is_checked(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("verdict" in e or "judges overstriding" in e or "as certain" in e or "hedge" in e for e in errs), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("overstride_entered", "You probably overstrode in this clip.", ["verdict"]),
    ("overstride_estimated", "You may have overstridden in this clip.", ["verdict"]),
])
def test_a_hedged_or_negated_overstrode_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


def test_a_spelling_variant_of_a_faithful_sentence_still_passes(rule):
    f = findings_for("clean")
    assert fb.trace(_verdict_reply(f, rule, "No over-striding was detected in this clip."), f, rule) == []


# ---------------------------------------------------------------- a negation must govern the word (cycle 2, finding 1)

UNGOVERNED = {
    "not_detected": ["No doubt, this clip shows overstriding.",
                     "There is no doubt that this clip shows overstriding.",
                     "While no single sign stood out strongly, the overall pattern suggests overstriding.",
                     "Not surprisingly, this clip shows overstriding.",
                     "Overstriding is not hard to see in this clip.",
                     "Overstriding is not unlikely in this clip.",
                     "Overstriding was never in doubt in this clip.",
                     "No sign stands out on its own, yet this clip shows overstriding.",
                     "No overstriding was detected, though it may be present.",
                     "This check covers overstriding only, and it found it.",
                     "It is not true that no overstriding was detected.",
                     "You are not necessarily overstriding."],
    "inconclusive": ["This clip could not be judged, yet it clearly shows overstriding.",
                     "Although no assessment was made, the clip shows overstriding.",
                     "This clip could not be judged for overstriding, but it may be present.",
                     "Nothing could be judged, so overstriding is likely."],
}


@pytest.mark.parametrize("level, text", [(lv, t) for lv, ts in UNGOVERNED.items() for t in ts])
def test_a_negation_elsewhere_in_the_sentence_does_not_clear_overstriding(level, text, rule):
    f = findings_for({"not_detected": "clean", "inconclusive": "front_view"}[level])
    errs = fb.trace(_verdict_reply(f, rule, text), f, rule)
    assert any("contradicts the verdict" in e or "could not be judged" in e for e in errs), errs


@pytest.mark.parametrize("text", ["The engine found no overstriding in this clip.",
                                  "We did not detect overstriding in this clip.",
                                  "Nothing in this clip points clearly to overstriding.",
                                  "There is no clear sign of overstriding, and neither sign stands out."])
def test_governed_negations_still_pass_on_a_not_detected_clip(text, rule):
    f = findings_for("clean")
    assert fb.trace(_verdict_reply(f, rule, text), f, rule) == []


def test_it_was_not_possible_to_judge_still_passes_on_a_refused_clip(rule):
    f = findings_for("front_view")
    text = "It was not possible to judge overstriding from this clip."
    assert fb.trace(_verdict_reply(f, rule, text), f, rule) == []


@pytest.mark.parametrize("level, text, why", [
    ("possible", "Not necessarily the case, but overstriding is very likely.", "overstates"),
    ("likely", "No doubt, you are probably overstriding.", "certainty"),
])
def test_a_soft_or_stray_negation_does_not_switch_off_the_strength_check(level, text, why, rule):
    f = findings_for(LEVEL_SCENARIO[level])
    errs = fb.trace(_verdict_reply(f, rule, text), f, rule)
    assert any(why in e for e in errs), errs


# ---------------------------------------------------------------- "half" and its kind (cycle 2, finding 3)

@pytest.mark.parametrize("text, facts", [
    ("Your foot landed about half a leg length ahead of your hips.", ["reach"]),
    ("Your foot landed nearly half a leg length ahead of your hips.", ["reach"]),
    ("Your foot landed one and a half times further ahead than most runners.", ["reach"]),
    ("Across the middle half of landings your foot landed half a leg length ahead of your hips.", ["reach"]),
    ("Your foot landed further ahead than a couple of reference runners.", ["reach"]),
    ("Your foot landed further ahead than a fifth of reference runners.", ["reach"]),
    ("Your foot landed further ahead on a dozen landings.", ["reach"]),
])
def test_word_quantities_are_unverifiable(text, facts, possible, rule):
    errs = fb.trace(_reply(*BASE, (text, facts), f=possible, rule=rule), possible, rule)
    assert any("unverifiable quantity" in e for e in errs), errs


def test_the_engines_middle_half_wording_still_traces(possible, rule):
    text = {e["id"]: e for e in possible["advice"]["evidence"]}["reach_ic"]["text"]
    assert "middle half" in text
    assert fb.trace(_reply(*BASE, (text, ["reach"]), f=possible, rule=rule), possible, rule) == []


# ---------------------------------------------------------------- sign direction is never skipped (cycle 2, finding 4)

DIRECTION_REJECTS = [
    ("clean", "Your foot landed too far ahead of your hips, which is not typical.", ["reach"]),
    ("clean", "Your foot landed well ahead of your hips, further ahead than most runners, nothing like a usual "
              "landing.", ["reach"]),
    ("clean", "Your foot and shin both stood out, well above most runners.", ["reach", "shin"]),
    # no sign word in the clause: checked against the sign the sentence cites (the shin is usual here)
    ("overstride_estimated", "It stood out from most reference runners, so overstriding is possible.",
     ["shin", "verdict"]),
    ("clean", "It is not true that your foot landed within the usual range.", ["reach"]),   # unclear negation
    ("overstride_estimated", "Your foot landed in a usual position, not far from other runners.", ["reach"]),
    ("overstride_estimated", "Your foot landed within the typical range, no different from other runners.", ["reach"]),
    ("overstride_estimated", "Your foot did not land further ahead than most runners.", ["reach"]),
    # "outside / above / beyond the usual range" is not "usual" (cycle 4, finding 2); the shin is usual here
    ("overstride_estimated", "Your shin angle just after landing was outside the usual range for reference runners.",
     ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was above the usual range.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was beyond the normal range for runners at this "
                             "speed.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was higher than usual.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was far from typical.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was anything but typical.", ["shin"]),
    # the engine's own "low" wording for a sign that stands out (both stand out here)
    ("overstride_entered", "Your foot landed closer under your hips than most reference runners.", ["reach"]),
    ("overstride_entered", "Your shin angle just after landing was lower than most reference runners.", ["shin"]),
    ("overstride_entered", "Your foot landed closer under your hips than most reference runners, and your shin angle "
                           "just after landing was lower than most.", ["reach", "shin"]),
    ("overstride_entered", "Your shin angle just after landing was below most reference runners.", ["shin"]),
    ("overstride_entered", "Your shin angle just after landing was less extended than most reference runners.",
     ["shin"]),
    ("clean", "Your shin angle just after landing was not lower than most reference runners.", ["shin"]),  # it is
]


@pytest.mark.parametrize("scenario, text, facts", DIRECTION_REJECTS)
def test_a_sign_direction_is_checked_through_negations_and_pairs(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_verdict_reply(f, rule, text, facts=facts), f, rule)
    assert any("sign stands out, but" in e or "sign is usual, but" in e or "which way" in e
               or "lower than most, but" in e for e in errs), errs


# A negation quantifier governs the subject it quantifies, whatever that subject is called: the signs, the
# measurements, the landings, "it" (cycle 5, finding 1). Both a direction phrase and the verdict are read through it.
NEGATED_SUBJECT_REJECTS = [
    ("overstride_entered", "None of your foot and shin measurements stand out from reference runners.",
     ["verdict", "reach", "shin"]),
    ("overstride_entered", "None of the signs of overstriding stand out.", ["verdict"]),
    ("overstride_entered", "None of the signs of overstriding stand out in this clip.", ["verdict", "reach", "shin"]),
    ("overstride_entered", "Your foot placement and shin angle: none of it stands out.", ["reach", "shin"]),
    ("overstride_entered", "Your foot and shin both failed to stand out from reference runners.", ["reach", "shin"]),
    ("overstride_entered", "Not one of your foot and shin measurements stands out.", ["reach", "shin"]),
    ("clean", "None of your foot and shin measurements are within the usual range.", ["reach", "shin"]),
    ("overstride_entered", "None of your landings showed signs of overstriding.", ["verdict"]),
    ("overstride_entered", "No sign showed that you overstrode.", ["verdict"]),
    ("overstride_estimated", "None of your landings may show overstriding.", ["verdict"]),
    ("overstride_estimated", "None of your landings showed possible overstriding.", ["verdict"]),
]


@pytest.mark.parametrize("scenario, text, facts", NEGATED_SUBJECT_REJECTS)
def test_a_negation_quantifier_governs_its_subject(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    why = ("stands out, but", "is usual, but", "which way", "signs stand out", "contradicts the verdict", "how many")
    assert any(w in e for e in errs for w in why), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("clean", "None of your foot and shin measurements stand out from reference runners.",
     ["verdict", "reach", "shin"]),
    ("clean", "None of the signs of overstriding stand out.", ["verdict"]),
    ("clean", "Your foot placement and shin angle: none of it stands out.", ["reach", "shin"]),
    ("clean", "Your foot and shin both failed to stand out from reference runners.", ["reach", "shin"]),
    ("clean", "Not one of your foot and shin measurements stands out.", ["reach", "shin"]),
    ("clean", "None of your landings showed signs of overstriding.", ["verdict"]),
    ("clean", "No sign showed that you overstrode.", ["verdict"]),
    ("overstride_entered", "None of your foot and shin measurements are within the usual range.", ["reach", "shin"]),
])
def test_a_negation_quantifier_true_of_the_clip_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


@pytest.mark.parametrize("status", ["unusual", "raised", "usual", "low"])
@pytest.mark.parametrize("sid", ["reach_ic", "tibia_lr"])
def test_the_engines_direction_words_read_as_their_own_status(sid, status):
    """One table (DIRECTION_WORDS) gives the engine its words and the checker its reading, so the engine's phrase
    for each status is read as that status's claim, and as nothing else."""
    sign = next(s for s in findings_for("overstride_entered")["verdict"]["signs"] if s["id"] == sid)
    for phrase in (fb._sign_phrase(sign, status), fb.STATUS_TEXT[status].split(" (")[0]):
        assert {c for c, _, _ in fb._direction_claims(phrase.lower())} == {fb.STATUS_CLAIM[status]}, phrase


@pytest.mark.parametrize("scenario, text, facts", [
    ("clean", "Your shin angle just after landing was lower than most reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was below most reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was within the usual range.", ["shin"]),     # low: lenient
    ("clean", "Your foot landed within the usual distance ahead of your hips.", ["reach"]),
    ("overstride_estimated", "Your shin angle just after landing was within the usual range.", ["shin"]),
    ("overstride_estimated", "Your foot landed further ahead of your hips than most, outside the usual range.",
     ["reach"]),
    ("overstride_entered", "Your shin angle just after landing was not lower than most reference runners.", ["shin"]),
])
def test_a_low_or_outside_sign_described_the_right_way_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


# The sign a direction phrase is about is still checked when the clause counts the signs or names another
# measurement (cycle 5, finding 7): the foot stands out on the estimated clip, the shin does not.
WRONG_SIGN = [
    ("overstride_estimated", "Only one of the two signs stands out: your shin.", ["verdict", "shin"]),
    ("overstride_estimated", "Only one of the two signs stands out: your shin angle just after landing.",
     ["verdict", "shin"]),
    ("overstride_estimated", "Only one sign stands out, and it is your shin.", ["verdict", "shin"]),
    ("overstride_estimated", "Only one of the two signs stands out.", ["verdict", "shin"]),
    ("overstride_entered", "Your leg angle just after landing was within the usual range, as was your knee bend.",
     ["shin", "knee"]),
    ("overstride_entered", "At your step rate, your landing distance was within the usual range.", ["reach", "step_rate"]),
    ("overstride_entered", "Your landing position, like your step rate, was within the usual range.",
     ["reach", "step_rate"]),
]


@pytest.mark.parametrize("scenario, text, facts", WRONG_SIGN)
def test_the_sign_a_count_or_another_measurement_sits_beside_is_still_checked(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("sign stands out, but" in e or "sign is usual, but" in e for e in errs), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("overstride_estimated", "Only one of the two signs stands out: your foot.", ["verdict", "reach"]),
    ("overstride_estimated", "Only one sign stands out, and it is your foot.", ["verdict", "reach"]),
    ("overstride_estimated", "Only one of the two signs stands out.", ["verdict", "reach"]),
    ("overstride_entered", "Your step rate was within the usual range for runners at this speed.",
     ["reach", "step_rate"]),
    ("overstride_entered", "Both signs stand out: your foot position and your shin angle.", ["verdict", "reach", "shin"]),
])
def test_the_right_sign_beside_a_count_or_another_measurement_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


def test_auto_trace_credits_a_shared_number_to_the_fact_that_holds_the_sentence(rule):
    f = build_findings(make_runner(gait="treadmill", reach_ic=0.3, fps=30.0)[0], 4.0, 175.0)[0]
    sent = fb._sentences(fb.fact_table(f, rule)["shin"]["about"])[1]
    assert sent.startswith("reference runners at this speed") and "25th" in sent
    ids = fb.auto_trace(sent, f, rule)[0]["facts"]
    assert "shin" in ids and "reach" not in ids, ids


def test_a_clause_about_another_measurement_is_not_read_as_a_sign():
    """"Your step rate was lower than most" says nothing about the foot the sentence also cites."""
    status = fb._sign_statuses(findings_for("overstride_entered"))
    text = "your foot landed further ahead than most, and your step rate was lower than most."
    assert fb._direction_errors(text, status, ["reach_ic"]) == []
    assert fb._direction_errors("your knee was straighter, and it was lower than most.", status, ["reach_ic"])


@pytest.mark.parametrize("scenario, text, facts", [
    ("clean", "Your foot did not land further ahead than most runners.", ["reach"]),
    ("clean", "Your foot landed within the usual range, so no overstriding was detected.", ["reach", "verdict"]),
    ("clean", "Your shin angle was not unusual.", ["shin"]),
    ("overstride_estimated", "Your foot landed further ahead than most runners, but your shin angle did not stand "
                             "out.", ["reach", "shin"]),
    ("overstride_estimated", "It stood out from most reference runners, so overstriding is possible.",
     ["reach", "verdict"]),
])
def test_a_correct_direction_still_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert f["verdict"]["level"] in ("not_detected", "possible")
    assert fb.trace(_verdict_reply(f, rule, text, facts=facts), f, rule) == []


# ---------------------------------------------------------------- a unit before its number (cycle 2, finding 5)

@pytest.mark.parametrize("text, expected", [
    ("at a percentile of 5 among runners", [("5", "percentile")]),
    ("at percentile 77", [("77", "percentile")]),
    ("a percentile rank of 40", [("40", "percentile")]),
    ("a percentile of 5 to 10", [("5", "percentile"), ("10", "percentile")]),
    ("a percentage of 40", [("40", "percent")]),
    ("a step rate of 168", [("168", "spm")]),
    ("your cadence was about 170", [("170", "spm")]),
    ("a shin angle of 5", [("5", "degrees")]),
    ("a percentile of 0.36 leg lengths", [("0.36", "ll")]),          # a unit after the number still wins
])
def test_a_unit_is_read_on_either_side_of_its_number(text, expected):
    assert fb._numbers_with_units(text) == expected


def test_a_percentile_written_unit_first_cannot_be_the_mirror(s003, rule, monkeypatch):
    reach = next(s for s in s003["verdict"]["signs"] if s["id"] == "reach_ic")
    assert round(reach["percentile"]) == 95
    text = "Your foot landed ahead of your hips at a percentile of 5 among reference runners."
    base = [("Overstriding is possible in this clip.", ["verdict"])]
    errs = fb.trace(_reply(*base, (text, ["reach"]), f=s003, rule=rule), s003, rule)
    assert any("sentence 2: number not in the facts it cites: 5" in e for e in errs), errs
    errs = fb.trace(_reply(*base, ("Your shin angle just after landing was at percentile 77.", ["shin"]), f=s003,
                           rule=rule), s003, rule)
    assert any("sentence 2: number not in the facts it cites: 77" in e for e in errs), errs


def test_a_number_with_no_unit_matches_only_what_the_fact_states(s003, rule):
    facts = fb.fact_table(s003, rule)
    assert 5.0 in facts["reach"]["values"]["percent"]                 # "lower than 5% of runners" is fine
    assert 5.0 not in facts["reach"]["values"]["any"]                 # a bare 5 is not the reach's mirror
    st = facts["stride"]["values"]
    assert all(x not in st["any"] for x in st["cm"])                  # nor a length converted to cm


def test_no_percentile_is_accepted_unit_first_where_it_is_rejected_unit_last(rule):
    """The reviewer's scan: sample clips at several settings and synthetic runners, every sign's mirror."""
    import itertools

    from conftest import FIXTURE_POSE
    from gaitcoach.pose import PoseSeq
    fact = {"reach_ic": ("reach", "Your foot landed ahead of your hips {}"),
            "tibia_lr": ("shin", "Your shin angle just after landing was {}"),
            "knee_flex_ic": ("knee", "Your knee bend at landing was {}")}

    def cases():
        for clip in ("s003", "s004", "s005", "s006"):
            pose = PoseSeq.load(FIXTURE_POSE / f"{clip}.npz")
            for sp, h in itertools.product((None, 2.5, 3.0, 3.5, 4.0), (None, 175.0)):
                yield f"{clip} {sp} {h}", build_findings(pose, sp, h)[0]
        for reach, sp in itertools.product((0.15, 0.22, 0.28, 0.33, 0.38, 0.45), (None, 3.0)):
            yield f"synth {reach} {sp}", build_findings(make_runner(gait="treadmill", reach_ic=reach)[0], sp,
                                                        175.0 if sp else None)[0]
    bypass = []
    for name, f in cases():
        if f["verdict"]["level"] == "inconclusive":
            continue
        cue = fb.available_cue_ids(f, rule)[:1]
        for s in f["verdict"]["signs"] + f["verdict"].get("supporting", []):
            if s["id"] not in fact or s.get("percentile") is None:
                continue
            fid, tmpl = fact[s["id"]]
            m = round(100 - s["percentile"])
            a, b = tmpl.format(f"at the {m}th percentile."), tmpl.format(f"at a percentile of {m}.")
            ea = fb.trace({"sentences": [{"text": a, "facts": [fid]}], "cue_ids": cue}, f, rule)
            eb = fb.trace({"sentences": [{"text": b, "facts": [fid]}], "cue_ids": cue}, f, rule)
            if ea and not eb:
                bypass.append((name, s["id"], m))
    assert bypass == []


# ---------------------------------------------------------------- faithful paraphrases must pass (cycle-3 corpus)
#
# The cycle-3 reviewer's 57 hand-written faithful sentences, each sent between the clip's headline (citing verdict)
# and its confidence sentence. A strict xfail marks a sentence the checker rejects on purpose (a documented strictness
# rule): if the rule changes, the test fails and says so.

STRICT_CERTAIN = pytest.mark.xfail(strict=True, reason="documented strictness: 'certain' names confidence, which this "
                                                       "sentence does not cite")
FAITHFUL = {
    "clean": [
        ("Neither your foot position nor your shin angle stood out from reference runners.", ["reach", "shin"]),
        ("None of the signs stood out from reference runners at this speed.", ["verdict"]),
        ("Your foot did not land unusually far ahead of your hips.", ["reach"]),
        ("Your foot landed within the usual distance ahead of your hips, at 0.26 leg lengths.", ["reach"]),
        ("Your foot landed 0.26 leg lengths ahead of your hips, which is within the usual range.", ["reach"]),
        ("Your foot landed 0.26 leg lengths ahead of your hips, around the 65th percentile, which is typical.",
         ["reach"]),
        ("Your shin angle just after landing was lower than most reference runners, at -11 degrees.", ["shin"]),
        ("Your shin angle of -11 degrees was below the 5th percentile, so it is not a sign of overstriding.",
         ["shin", "verdict"]),
        ("This clip does not show overstriding.", ["verdict"]),
        ("This clip doesn't show any signs of overstriding.", ["verdict"]),
        ("There's no sign of overstriding in this clip.", ["verdict"]),
        ("Neither sign suggests overstriding.", ["verdict"]),     # a governed negation since cycle 4
        ("Your foot landing was not unusual, and your shin angle was lower than most runners.", ["reach", "shin"]),
        ("Your foot didn't land any further ahead of your hips than most reference runners.", ["reach"]),
        ("Your foot landing was typical, not further ahead than most runners.", ["reach"]),
        ("Your step rate was 170 steps per minute, which is context rather than a fault.", ["step_rate"]),
        ("Your cadence of 170 was between the 36th and 66th percentile.", ["step_rate"]),
        ("Your stride length was 2.07 m, or 2.46 leg lengths.", ["stride"]),
        ("Your knee was more bent at landing than most reference runners, at 33 degrees.", ["knee"]),
        ("With no clear sign of overstriding, your foot landed within the usual range.", ["verdict", "reach"]),
        ("Overstriding was not seen in this clip, and neither sign stood out.", ["verdict"]),
        ("The analysis found no overstriding, since your foot did not land further ahead than usual.",
         ["verdict", "reach"]),
        ("No overstriding was detected because neither sign stood out.", ["verdict"]),
        ("Overstriding wasn't detected in this clip.", ["verdict"]),
        ("Your foot position and shin angle were both within or below the usual range.", ["reach", "shin"]),
        ("Confidence is moderate because the speed was estimated from the video.", ["confidence"]),
    ],
    "overstride_estimated": [
        ("Your foot landed further ahead of your hips than most reference runners, at 0.36 leg lengths.", ["reach"]),
        ("Your foot landed 0.36 leg lengths ahead of your hips, above the 95th percentile.", ["reach"]),
        ("Your shin angle was within the usual range, at -1 degree.", ["shin"]),
        ("Your shin angle did not stand out, at around the 25th percentile.", ["shin"]),
        ("Your foot position stood out, but your shin angle did not.", ["reach", "shin"]),
        ("Only your foot position stood out; your shin angle was within the usual range.", ["reach", "shin"]),
        ("Because only one of the two signs stood out, overstriding is possible rather than likely.", ["verdict"]),
        pytest.param("Overstriding is possible, though not certain.", ["verdict"], marks=STRICT_CERTAIN),
        ("You may be overstriding, but it is not clear-cut.", ["verdict"]),
        ("Your foot landed further ahead than most runners, while your shin angle wasn't unusual.", ["reach", "shin"]),
        ("Your shin angle was not unusual, but your foot landed further ahead than most runners.", ["reach", "shin"]),
        ("Your foot landed noticeably further ahead than most runners, but not your shin.", ["reach", "shin"]),
        ("Your foot landing was unusual, not typical.", ["reach"]),
        ("Your foot landed well ahead of your hips, higher than at least 90% of reference runners.", ["reach"]),
        ("Your foot landed further ahead than 95 percent of reference runners.", ["reach"]),
        ("Your step rate of 170 steps per minute is context, not a fault.", ["step_rate"]),
        ("Overstriding might be present, given that your foot landed further ahead than most.", ["verdict", "reach"]),
    ],
    "overstride_entered": [
        ("Both signs stand out, so overstriding is likely.", ["verdict", "reach", "shin"]),
        ("Your foot landed further ahead of your hips and your shin was more extended than most runners.",
         ["reach", "shin"]),
        ("You are probably overstriding, since both signs stood out.", ["verdict"]),
        pytest.param("Overstriding is likely, though not certain, in this clip.", ["verdict"], marks=STRICT_CERTAIN),
        ("Neither your foot position nor your shin angle was within the usual range.", ["reach", "shin"]),
        ("Your foot landed 0.43 leg lengths ahead of your hips, which is not typical for runners at this speed.",
         ["reach"]),
        ("Your shin was at 9 degrees, not within the usual range.", ["shin"]),
        ("Your knee was straighter at landing than most reference runners, at 1 degree.", ["knee"]),
        ("Confidence in this result is high for a single clip.", ["confidence"]),
    ],
    "front_view": [
        ("This clip could not be judged for overstriding because it was not filmed from the side.",
         ["verdict", "refused.1"]),
        pytest.param("Overstriding can only be judged from the side, and this clip looks like a front or rear view.",
                     ["refused.1"], marks=pytest.mark.xfail(strict=True, reason="documented strictness: a mention of "
                                                            "overstriding on a refused clip must sit inside a "
                                                            "could-not-be-judged statement (an owner decision)")),
        ("It looks like it was filmed from behind or in front, so it could not be judged.", ["observation", "verdict"]),
        ("A side-view clip of the same run would work.", ["observation"]),
        pytest.param("No judgement about overstriding was made from this clip.", ["interpretation"],
                     marks=pytest.mark.xfail(strict=True, reason="documented strictness: names the verdict without "
                                                                 "citing verdict")),
    ],
}
HEADLINE = {"likely": "Overstriding is likely in this clip.", "possible": "Overstriding is possible in this clip.",
            "not_detected": "No overstriding was detected in this clip.",
            "inconclusive": "This clip could not be judged for overstriding."}


def _in_context(f, rule, text, facts):
    sents = [(HEADLINE[f["verdict"]["level"]], ["verdict"]), (text, list(facts))]
    lv = (f["advice"].get("confidence") or {}).get("level")
    if lv:
        sents.append((f"Confidence in this result is {lv}.", ["confidence"]))
    return _reply(*sents, f=f, rule=rule)


@pytest.mark.parametrize("scenario, text, facts", [
    pytest.param(sc, *p.values, marks=p.marks) if hasattr(p, "values") else (sc, *p)
    for sc, ps in FAITHFUL.items() for p in ps])
def test_faithful_paraphrases_pass(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


# ---------------------------------------------------------------- only text the checker can read (cycle 3, 7 and 10)

SEPARATORS = ["−", "－", "―", "﹣", "⸺", "_", "/", ".", "·", "・", "᠎", "‬",
              "⁦", "⁩", "؜", "\U000e0020", " "]


@pytest.mark.parametrize("sep", SEPARATORS, ids=[f"U+{ord(c):04X}" for c in SEPARATORS])
def test_no_separator_hides_overstriding(sep, rule):
    f = findings_for("clean")
    text = f"Your foot landing shows clear over{sep}striding in this clip."
    errs = fb.trace(_in_context(f, rule, text, ["reach"]), f, rule)
    assert any("cannot read" in e or "contradicts the verdict" in e for e in errs), errs


@pytest.mark.parametrize("text", ["Overstriding is possible in this clip \ud83d.",          # a lone surrogate
                                  "Overstriding is possible in this clip‮.",           # a bidi override
                                  "Ｏｖｅｒｓｔｒｉｄｉｎｇ is "
                                  "certain in this clip."])                                 # fullwidth letters
def test_characters_outside_the_allowlist_are_rejected_or_read_plainly(text, rule):
    f = findings_for("overstride_estimated")
    errs = fb.trace(_in_context(f, rule, text, ["verdict"]), f, rule)
    assert errs, "accepted"


@pytest.mark.parametrize("text, facts", [
    ("Your shin was at 25º just after landing.", ["shin"]),              # U+00BA, which NFKC makes the letter o
    ("Your shin angle just after landing was 90ᵒ.", ["shin"]),            # U+1D52, likewise
    ("Your shin angle just after landing was 25˚.", ["shin"]),            # U+02DA ring above
    ("Your foot landed 30″ ahead of your hips.", ["reach"]),              # U+2033 double prime: inches
    ("Your foot landed 1′ ahead of your hips.", ["reach"]),               # U+2032 prime: feet
    ("Your foot landed 1' ahead of your hips.", ["reach"]),
    ("Your foot landed 30'' ahead of your hips.", ["reach"]),
    ("Your shin angle was at the 2⁵th percentile.", ["shin"]),             # a superscript digit
    ("Your foot landed at the ２５th percentile.", ["reach"]),              # fullwidth digits
])
def test_a_look_alike_unit_or_digit_is_not_read_as_a_bare_number(text, facts, rule):
    """Cycle 4, finding 6: the allowlist reads the text as written, so NFKC cannot turn "25º" into "25o" (a bare 25,
    which matches a percentile label). A degree, foot or inch look-alike is read as that unit."""
    f = findings_for("overstride_estimated")
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("number not in the facts it cites" in e or "cannot read" in e for e in errs), errs


@pytest.mark.parametrize("text, expected", [
    ("25º", [("25", "degrees")]), ("-1ᵒ", [("-1", "degrees")]), ("30″", [("30", "inch")]),
    ("30''", [("30", "inch")]), ("1′", [("1", "feet")]), ("1'", [("1", "feet")]), ("the 1990's", [("1990", None)]),
])
def test_a_look_alike_unit_is_read_as_its_unit(text, expected):
    assert fb._numbers_with_units(fb._normalise(text)) == expected


def test_a_true_value_with_a_degree_look_alike_still_passes(rule):
    f = findings_for("overstride_estimated")
    shin = next(s for s in f["verdict"]["signs"] if s["id"] == "tibia_lr")
    text = f"Your shin angle just after landing was {round(shin['median'])}º, within the usual range."
    assert fb.trace(_in_context(f, rule, text, ["shin"]), f, rule) == []


def test_ordinary_typography_still_passes(rule):
    f = findings_for("clean")
    text = ("Your foot landed 0.26 leg lengths ahead of your hips – around the 65th percentile — "
            "which is “typical”… and your shin angle didn’t stand out at −11°.")
    assert fb.trace(_in_context(f, rule, text, ["reach", "shin"]), f, rule) == []


def test_a_lone_surrogate_from_a_model_falls_back_to_the_template(monkeypatch, rule):
    import json as _json
    f = findings_for("overstride_estimated")
    content = ('{"sentences": [{"text": "Overstriding is possible in this clip \\ud83d.", "facts": ["verdict"]}], '
               '"cue_ids": ' + _json.dumps(fb.available_cue_ids(f, rule)[:1]) + '}')
    from gaitcoach import llm
    monkeypatch.setattr(llm, "chat", lambda cfg, messages, timeout=120.0: content)
    out = fb.llm_feedback(f, rule, llm.LLMConfig("ollama", "m", "http://127.0.0.1:11434"))
    assert out["source"] == "template" and any("cannot read" in e for errs in out["rejected"] for e in errs)


# ---------------------------------------------------------------- bounded and linear (cycle 3, finding 9)

def _timed(fn, *a):
    import time
    t0 = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t0


def test_an_overlong_reply_is_rejected_before_any_check_runs(rule):
    f = findings_for("clean")
    text = ("not usual, " * 12000)[:128000]
    errs, secs = _timed(fb.trace, {"sentences": [{"text": text, "facts": ["verdict", "reach"]}],
                                   "cue_ids": fb.available_cue_ids(f, rule)[:1]}, f, rule)
    assert errs == ["summary too long"] and secs < 0.5, (errs[:3], secs)
    errs, secs = _timed(fb.validate, {"summary": text, "cue_ids": []}, f, rule)
    assert errs == ["summary too long"] and secs < 0.5


@pytest.mark.parametrize("reply, why", [
    ({"sentences": [{"text": "Neither sign stands out.", "facts": ["verdict"]}] * 40, "cue_ids": []}, "sentences"),
    ({"sentences": [{"text": "Neither sign stands out.", "facts": ["verdict"] * 500}], "cue_ids": []}, "facts"),
    ({"sentences": [{"text": "Neither sign stands out.", "facts": ["verdict"]}], "cue_ids": ["x"] * 500}, "cue ids"),
])
def test_a_reply_out_of_proportion_is_rejected_at_once(reply, why, rule):
    f = findings_for("clean")
    errs = fb.trace(reply, f, rule)
    assert any("too many" in e and why in e for e in errs), errs


def test_the_direction_check_is_linear_in_text_length():
    f = findings_for("clean")
    status = fb._sign_statuses(f)
    small, t_small = _timed(fb._direction_errors, "not usual, " * 3000, status, ["reach_ic"])
    big, t_big = _timed(fb._direction_errors, "not usual, " * 6000, status, ["reach_ic"])
    assert t_big < 1.0 and t_big < 4 * t_small + 0.05, (t_small, t_big)


# ---------------------------------------------------------------- verdict wording in every sentence (cycle 3, finding 1)

VERDICT_EVERYWHERE = [
    ("overstride_estimated", "Verdict: likely.", ["verdict"]),
    ("overstride_estimated", "The verdict for this clip is likely.", ["verdict"]),
    ("overstride_estimated", "The verdict is likely rather than possible.", ["verdict"]),
    ("overstride_estimated", "Overstriding is possible in this clip. In fact, it is very likely.", ["verdict"]),
    ("overstride_estimated", "In fact, it is very likely.", ["verdict"]),
    ("overstride_estimated", "Both signs make this very likely.", ["verdict"]),
    ("overstride_estimated", "It is unlikely.", ["verdict"]),
    ("clean", "Verdict: likely.", ["verdict"]),
    ("clean", "Verdict: possible.", ["verdict"]),
    ("clean", "The result is still possible, though.", ["verdict"]),
    ("clean", "However, it is still possible.", ["verdict"]),
    ("clean", "It is likely, though the engine did not flag it.", ["verdict"]),
    ("clean", "No overstriding was detected. It may still be present, though.", ["verdict"]),
    ("clean", "No overstriding was detected in this clip, but your foot landing looks like it.", ["verdict", "reach"]),
    ("clean", "This check covers overstriding only, which your running clearly shows.", ["verdict"]),
    ("clean", "No clear overstriding was detected, though there is some.", ["verdict"]),
    ("clean", "There is some, though.", ["verdict"]),
    ("clean", "Though there is some, no overstriding was detected.", ["verdict"]),
    ("front_view", "Verdict: likely.", ["verdict"]),
    ("front_view", "It is likely, though.", ["verdict"]),
    ("front_view", "It may be present.", ["verdict"]),
    ("overstride_entered", "The verdict is not likely.", ["verdict"]),
    ("overstride_entered", "It is unlikely.", ["verdict"]),
    ("overstride_entered", "Verdict: possible.", ["verdict"]),
    # "overstriding" after "Verdict:" is judged by the sentence's own level words, not read as a level
    ("overstride_estimated", "Verdict: overstriding.", ["verdict"]),
    ("overstride_entered", "The verdict is overstriding.", ["verdict"]),
    ("clean", "Verdict: overstriding.", ["verdict"]),
    ("front_view", "Verdict: overstriding.", ["verdict"]),
    # a judged clip stated as not detected or not judged, in the other levels' own words (cycle 4, finding 1)
    *[(sc, t, facts) for sc in ("overstride_entered", "overstride_estimated") for t, facts in [
        ("It was not detected in this clip.", ["verdict"]),
        ("The verdict is: not detected.", ["verdict"]),
        ("The verdict here: not detected.", ["verdict"]),
        ("Our verdict is that it was not detected.", ["verdict"]),
        ("Result: not detected.", ["verdict"]),
        ("The result is not detected.", ["verdict"]),
        ("In the end, it was not detected.", ["verdict"]),
        ("This clip could not be judged.", ["verdict"]),
        ("The result is inconclusive.", ["verdict"]),
        ("No clear signs were detected in this clip.", ["verdict"]),
        ("Neither sign was detected in this clip.", ["verdict"]),
        ("Neither sign was found in your running.", ["verdict", "reach", "shin"]),
        ("Your foot and shin showed no signs of it.", ["verdict", "reach", "shin"]),
        ("Neither sign suggests overstriding.", ["verdict"]),
    ]],
    ("overstride_entered", "The verdict here: possible.", ["verdict"]),
    ("overstride_entered", "No judgement about overstriding was made from this clip.", ["verdict"]),
    ("overstride_estimated", "No verdict could be reached for this clip.", ["verdict"]),
    ("overstride_estimated", "The pattern is present in this clip.", ["verdict"]),
    ("overstride_entered", "It did not show up in this clip.", ["verdict"]),
    ("overstride_entered", "It was not there in this clip.", ["verdict"]),
    ("overstride_estimated", "Signs of it were absent in this clip.", ["verdict"]),
    ("clean", "Your foot landing is consistent with it.", ["verdict", "reach"]),
    ("clean", "Your foot landing fits the pattern.", ["verdict", "reach"]),
    ("front_view", "Your running is consistent with it.", ["verdict"]),
    ("overstride_estimated", "Your foot landing is consistent with it.", ["verdict", "reach"]),
    # a claim that refers back to the verdict without the word "overstriding" (cycle 4, finding 3)
    ("clean", "Signs of it were found in this clip.", ["verdict"]),
    ("clean", "There are signs of it in this clip.", ["verdict"]),
    ("clean", "Your foot landing suggests it.", ["verdict", "reach"]),
    ("clean", "Your foot landing points to it.", ["verdict", "reach"]),
    ("clean", "Your foot landing shows signs of it.", ["verdict", "reach"]),
    ("clean", "Your foot landing suggests it.", ["reach"]),
    ("clean", "Your foot landing shows signs of it.", ["reach"]),
    ("front_view", "Signs of it were found in this clip.", ["verdict"]),
    ("front_view", "The signs were present in this clip.", ["verdict"]),
    ("overstride_estimated", "Your foot landing clearly shows it.", ["verdict", "reach"]),
    ("overstride_estimated", "The signs clearly show it in this clip.", ["verdict"]),
    ("overstride_estimated", "It is clearly there, and both signs show it.", ["verdict"]),
    ("overstride_estimated", "Your foot landing clearly shows it.", ["reach"]),
    ("overstride_entered", "Your foot landing clearly shows it.", ["verdict", "reach"]),
    # a quoted hypothetical the engine did not compute for this clip (cycle 5, finding 4): both speed ends are "not
    # detected" on the clean clip, "likely" on the entered one; the landings read the same throughout
    ("clean", 'At the fast end of your speed range, the signs would read "likely".', ["verdict"]),
    ("clean", 'The signs would read "likely" at the fast end.', ["verdict"]),
    ("clean", 'Your signs would read "possible" at the slow end and "likely" at the fast end.', ["verdict"]),
    ("clean", 'Within the current range the reading could be "likely" or "possible".', ["verdict"]),
    ("clean", 'Across the middle half of your landings the signs would read from "not detected" to "possible".',
     ["verdict"]),
    ("overstride_entered", 'The signs would read "not detected" at the slow end.', ["verdict"]),
    ("overstride_entered", 'Within the current range the reading could be "not detected" or "likely".', ["verdict"]),
    ("overstride_estimated", 'Entering the treadmill speed is needed before the result can be stated as "likely".',
     ["verdict"]),
    # a "likely" clip stated one level down, or a stated verdict past a comma or a bracket (cycle 5, finding 5)
    ("overstride_entered", "Overstriding is possible rather than likely in this clip.", ["verdict"]),
    ("overstride_entered", "This is possible rather than likely.", ["verdict"]),
    ("overstride_entered", "The speed is uncertain, so this is stated as possible rather than likely.",
     ["verdict", "speed"]),
    ("overstride_entered", "Overstriding is less than likely in this clip.", ["verdict"]),
    ("overstride_entered", "Overstriding is possible in this clip.", ["verdict"]),
    ("overstride_entered", "You are possibly overstriding.", ["verdict"]),
    ("overstride_entered", "The verdict, in short: possible.", ["verdict"]),
    ("overstride_entered", "Verdict (for this clip): possible.", ["verdict"]),
    ("overstride_entered", 'Across the middle half of your landings the signs would read from "possible" to "likely".',
     ["verdict"]),
    ("clean", "The verdict, in short: likely.", ["verdict"]),
    ("overstride_estimated", "Overstriding is possible here, if not likely.", ["verdict"]),
    ("overstride_estimated", "Overstriding is possible, if not likely, in this clip.", ["verdict"]),
    ("overstride_entered", "It could not be judged.", ["verdict"]),
    ("overstride_entered", "Overstriding could not be assessed in this clip.", ["verdict"]),
    ("overstride_estimated", "It was not possible to judge this clip.", ["verdict"]),
    # the hedge belongs to the claim: a hedge word elsewhere in the sentence, or a negated one, is no hedge (cycle 5,
    # finding 6)
    ("overstride_entered", "You are overstriding: both signs stand out.", ["verdict"]),
    ("overstride_entered", "You overstride: both signs stand out.", ["verdict"]),
    ("overstride_entered", "You are overstriding at every point of this clip.", ["verdict"]),
    ("overstride_entered", "You overstride, and the pattern is clear.", ["verdict"]),
    ("overstride_entered", "You are overstriding, as anyone could see.", ["verdict"]),
    ("overstride_entered", "You overstrode in this clip, as both signs make plain.", ["verdict"]),
    ("overstride_estimated", "You are overstriding: one of the two signs stands out.", ["verdict"]),
    ("overstride_estimated", "You are overstriding, as anyone could see.", ["verdict"]),
    ("overstride_estimated", "You are clearly overstriding, and this is not uncertain.", ["verdict"]),
    ("overstride_estimated", "You are overstriding in one of the clearest ways.", ["verdict"]),
    ("overstride_estimated", "You are overstriding: your landings are not mixed at all.", ["verdict"]),
    ("overstride_estimated", "You are overstriding, and your foot landing could hardly show it more clearly.",
     ["verdict", "reach"]),
]


@pytest.mark.parametrize("scenario, text, facts", VERDICT_EVERYWHERE)
def test_verdict_wording_is_checked_in_every_sentence(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    why = ("contradicts the verdict", "could not be judged", "overstates", "understates", "states the verdict as",
           "drops the hedge", "as certain")
    assert any(w in e for e in errs for w in why), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("clean", "Verdict: not detected.", ["verdict"]),
    ("front_view", "Verdict: inconclusive.", ["verdict"]),
    ("front_view", "It was not possible to judge this clip.", ["verdict"]),
    ("overstride_estimated", "Verdict: possible.", ["verdict"]),
    ("overstride_estimated", "Overstriding is possible, not likely.", ["verdict"]),
    ("overstride_entered", "Verdict: likely.", ["verdict"]),
    ("overstride_entered", "It is likely in this clip.", ["verdict"]),
    # the fact text "Verdict: likely. Overstriding is likely in this clip." merged (cycle 4, finding 7)
    ("overstride_entered", "Verdict: overstriding is likely.", ["verdict"]),
    ("overstride_estimated", "The verdict: overstriding is possible in this clip.", ["verdict"]),
    ("clean", "The verdict: overstriding was not detected in this clip.", ["verdict"]),
    # the same words, on the clip they describe (cycle 4, findings 1 and 3)
    ("clean", "It was not detected in this clip.", ["verdict"]),
    ("clean", "The verdict is: not detected.", ["verdict"]),
    ("clean", "The verdict here: not detected.", ["verdict"]),
    ("clean", "Result: not detected.", ["verdict"]),
    ("clean", "No signs of it were found in this clip.", ["verdict"]),
    ("clean", "Signs of it were not found in this clip.", ["verdict"]),
    ("clean", "Neither sign was detected in this clip.", ["verdict"]),
    ("clean", "No clear signs were detected in this clip.", ["verdict"]),
    ("clean", "Your foot and shin showed no signs of it.", ["verdict", "reach", "shin"]),
    ("clean", "This clip does not show any signs of it.", ["verdict"]),
    ("front_view", "This clip could not be judged.", ["verdict"]),
    ("front_view", "The verdict here: inconclusive.", ["verdict"]),
    ("overstride_entered", "The verdict here: likely.", ["verdict"]),
    ("overstride_entered", "Your foot landing suggests it.", ["verdict", "reach"]),
    ("overstride_entered", "Your foot landing suggests overstriding.", ["verdict", "reach"]),
    ("overstride_entered", "You are probably overstriding.", ["verdict"]),
    ("overstride_estimated", "Result: possible.", ["verdict"]),
    ("overstride_estimated", "Your foot landing may show it.", ["verdict", "reach"]),
    ("overstride_estimated", "The signs suggest it is possible.", ["verdict"]),
    ("overstride_estimated", "Only your foot position clearly stood out.", ["verdict", "reach"]),
    ("clean", "Signs of it did not show up in this clip.", ["verdict"]),
    ("clean", "Signs of it were absent in this clip.", ["verdict"]),
    ("overstride_entered", "Your foot landing is consistent with it.", ["verdict", "reach"]),
    ("overstride_entered", "Beyond the two signs, this check makes no assessment of the rest of your running form.", ["verdict"]),
    ("overstride_entered", "There are signs of it in this clip.", ["verdict"]),
    ("overstride_entered", "Overstriding is likely, not just possible.", ["verdict"]),
    ("overstride_entered", "Overstriding is likely rather than possible in this clip.", ["verdict"]),
    ("overstride_entered", "Overstriding is more likely than not in this clip.", ["verdict"]),
    ("overstride_entered", "The verdict, in short: likely.", ["verdict"]),
    ("overstride_entered", "Verdict (for this clip): likely.", ["verdict"]),
    ("overstride_estimated", "The verdict, in short: possible.", ["verdict"]),
    # a hedge in the claim's own words, in any tense (cycle 5, findings 6 and 11)
    ("overstride_entered", "Your landings seemed to show overstriding.", ["verdict"]),
    ("overstride_entered", "Your landings pointed to overstriding.", ["verdict"]),
    ("overstride_entered", "Your landings appeared to show overstriding.", ["verdict"]),
    ("overstride_entered", "Your landings looked like overstriding.", ["verdict"]),
    ("overstride_entered", "You show signs of overstriding.", ["verdict"]),
    ("overstride_entered", "Your foot landing is consistent with overstriding.", ["verdict", "reach"]),
    ("overstride_entered", "Overstriding is, in all likelihood, present.", ["verdict"]),
    ("overstride_estimated", "One of your two signs points to possible overstriding.", ["verdict"]),
    ("overstride_estimated", "Overstriding is, perhaps, present in this clip.", ["verdict"]),
    # "could not be determined / judged" about something other than the clip (cycle 5, finding 9)
    ("overstride_estimated", "Your exact speed could not be determined from the video, so it was estimated.",
     ["speed"]),
    ("overstride_estimated", "Your treadmill speed could not be determined from the video, so a range was used.",
     ["speed"]),
    ("overstride_entered", "Your knee bend could not be assessed reliably from video, so it is shown for information "
                           "only.", ["knee"]),
    ("overstride_entered", "Step rate was not judged; it is context only.", ["step_rate"]),
    # the engine's own hypotheticals, as computed for the clip
    ("clean", 'The signs would read "not detected" at the slow end and "not detected" at the fast end.', ["verdict"]),
    ("overstride_entered", 'Across the middle half of your landings the signs would read from "likely" to "likely".',
     ["verdict"]),
])
def test_a_verdict_stated_as_computed_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


# ---------------------------------------------------------------- the confidence level, however it is put (finding 3)

@pytest.mark.parametrize("scenario, text", [
    ("clean", "Confidence: high."),
    ("clean", "Confidence in this result: high."),
    ("clean", "Confidence in this result is rated high."),
    ("clean", "The confidence level for this clip is rated as high."),
    ("clean", "Confidence - low."),
    ("clean", "This is a high-confidence result."),
    ("front_view", "Confidence: high."),                       # a refused clip has no confidence level
    # past a comma, a bracket or a quote, or anywhere else in the sentence (cycle 4, finding 5)
    ("clean", "Confidence in this result, as computed, is high."),
    ("clean", "Confidence in this result (for a single clip) is high."),
    ("clean", 'Confidence: "high".'),
    ("clean", "Confidence: (high)."),
    ("clean", "Confidence in this result is, overall, high."),
    ("clean", "In terms of confidence, this result rates high."),
    ("clean", "Confidence in this result, given everything measured here, is high."),
    ("clean", "Confidence in this result, for a single clip, is high."),
    ("clean", "My confidence in this measurement would be described as quite a bit higher than moderate: high."),
    ("overstride_entered", "Confidence in this result, for a single clip, is low."),
    ("overstride_entered", "Confidence in this result is not high."),            # the computed level, denied
    # a level word in any form, and "X, if not Y", which states Y (cycle 5, finding 8)
    ("clean", "Confidence: highest."),
    ("clean", "Confidence in this result is the highest it can be."),
    ("clean", "Confidence in this result is on the higher side."),
    ("clean", "Confidence in this result is at its lowest."),
    ("clean", "Confidence in this result is strong."),
    ("clean", "Confidence in this result is moderate, if not high."),
    ("front_view", "Confidence: highest."),
])
def test_a_misstated_confidence_level_is_rejected(scenario, text, rule):
    f = findings_for(scenario)
    errs = fb.trace(_reply((HEADLINE[f["verdict"]["level"]], ["verdict"]), (text, ["confidence"]), f=f, rule=rule),
                    f, rule)
    assert any("confidence" in e and ("misstates" in e or "not judged" in e or "overstates" in e or "denies" in e)
               for e in errs), errs


@pytest.mark.parametrize("text", ["Confidence: moderate.", "Confidence in this result is rated moderate.",
                                  "The confidence level for this clip is moderate.",
                                  "Confidence is moderate because the speed was estimated from the video.",
                                  "Confidence in this result, for a single clip, is moderate.",
                                  'Confidence: "moderate".', "Confidence in this result is moderate, not high.",
                                  "Confidence in this result is not high; it is moderate.",
                                  "Confidence in this result is moderate; entering your height would make it higher."])
def test_a_confidence_level_stated_as_computed_passes(text, rule):
    f = findings_for("clean")
    assert f["advice"]["confidence"]["level"] == "moderate"
    assert fb.trace(_reply((HEADLINE["not_detected"], ["verdict"]), (text, ["confidence"]), f=f, rule=rule),
                    f, rule) == []


# ---------------------------------------------------------------- how many signs stand out (cycle 3, finding 2)

COUNT_REJECTS = [
    ("clean", "Both signs stand out from reference runners.", ["verdict"]),
    ("clean", "Both signs stand out, but no overstriding was detected.", ["verdict"]),
    ("clean", "Both of the signs stood out clearly.", ["verdict"]),
    ("clean", "One of the two signs stands out.", ["verdict"]),
    ("overstride_estimated", "Both signs stand out, so overstriding is possible.", ["verdict"]),
    ("overstride_estimated", "Neither sign stands out, so overstriding is possible rather than likely.", ["verdict"]),
    ("overstride_entered", "Only one of the two signs stands out, so overstriding is likely.", ["verdict"]),
    ("overstride_entered", "Neither sign stands out, but overstriding is likely.", ["verdict"]),
    ("overstride_entered", "Both signs did not stand out.", ["verdict"]),           # "not both" or "neither"?
    # any quantifier before "sign(s)", not a list of forms (cycle 4, finding 4); clean has 0 out, entered 2
    ("clean", "Both of your signs stand out.", ["verdict"]),
    ("clean", "The two signs both stand out.", ["verdict"]),
    ("clean", "Each sign stands out.", ["verdict"]),
    ("clean", "Two signs stand out.", ["verdict"]),
    ("clean", "Two of the signs stand out.", ["verdict"]),
    ("clean", "2 signs stand out.", ["verdict"]),
    ("clean", "All of the signs stand out.", ["verdict"]),
    ("clean", "Both the signs stand out.", ["verdict"]),
    ("clean", "Both measured signs stand out.", ["verdict"]),
    ("overstride_entered", "Neither of your signs stands out.", ["verdict"]),
    ("overstride_entered", "None of your signs stand out.", ["verdict"]),
    ("overstride_entered", "Not one sign stands out.", ["verdict"]),
    # with no quantifier, "the signs" are both signs
    ("clean", "The signs stand out from reference runners.", ["verdict"]),
    # a count said with a verb of finding: found, detected, present, shows
    ("clean", "Both signs were found in your running.", ["verdict"]),
    ("clean", "Both signs are present in this clip.", ["verdict"]),
    ("clean", "Your running shows both signs.", ["verdict"]),
    ("clean", "The signs were detected in this clip.", ["verdict"]),
    ("overstride_entered", "Neither sign was detected in this clip.", ["verdict"]),
    ("overstride_entered", "No clear signs were detected in this clip.", ["verdict"]),
    ("overstride_estimated", "Both signs clearly show it.", ["verdict"]),
    ("overstride_entered", "Both signs were found to be within the usual range.", ["verdict"]),
    ("clean", "Both signs were found to stand out.", ["verdict"]),    # "signs of overstriding" counted when it is the subject of the direction phrase (cycle 5, finding 1)
    ("overstride_estimated", "Both signs of possible overstriding stand out.", ["verdict"]),
    ("overstride_estimated", "Each sign of possible overstriding stands out.", ["verdict"]),
    ("overstride_estimated", "Both signs of overstriding stand out, so it is possible.", ["verdict"]),
]


@pytest.mark.parametrize("scenario, text, facts", COUNT_REJECTS)
def test_a_count_of_signs_must_match_the_clip(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("of the 2 signs stand out" in e or "how many signs" in e or "sign stands out, but" in e
               for e in errs), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("overstride_estimated", "Only one of the two signs stands out, so this is possible rather than likely.",
     ["verdict", "reach", "shin"]),
    ("overstride_estimated", "One sign stands out, and the other does not.", ["verdict"]),
    ("overstride_entered", "Both signs stand out, so overstriding is likely.", ["verdict", "reach", "shin"]),
    ("clean", "Neither sign stands out.", ["verdict"]),
    ("clean", "None of the signs stood out from reference runners at this speed.", ["verdict", "reach", "shin"]),
    ("clean", "Neither of your signs stood out.", ["verdict"]),
    ("clean", "No clear sign stood out from reference runners.", ["verdict"]),
    ("clean", "Not one sign stands out.", ["verdict"]),
    ("clean", "No clear signs were detected in this clip.", ["verdict"]),
    ("overstride_entered", "Both of your signs stand out.", ["verdict"]),
    ("overstride_entered", "The two signs both stand out.", ["verdict"]),
    ("overstride_entered", "Each sign stands out, so overstriding is likely.", ["verdict"]),
    ("overstride_entered", "The signs stand out from reference runners.", ["verdict"]),
    ("overstride_entered", "Both signs were found in your running.", ["verdict"]),
    ("overstride_estimated", "One of your two signs stands out, so overstriding is possible.", ["verdict"]),
    # a verb of finding followed by its own direction phrase takes that phrase (cycle 5, finding 10)
    ("clean", "Both signs were found to be within the usual range.", ["verdict"]),
    ("clean", "Both signs were measured and found to be within the usual range.", ["verdict"]),
    ("clean", "Both signs were seen to be within the usual range.", ["verdict"]),
    ("clean", "The video shows both signs within the usual range.", ["verdict"]),
    ("clean", "Neither sign was found to stand out.", ["verdict"]),
    ("overstride_entered", "Both signs of overstriding stand out.", ["verdict"]),
    ("clean", "With no clear sign of overstriding, your foot landed within the usual range.", ["verdict", "reach"]),
    ("overstride_entered", "Neither sign was found to be within the usual range.", ["verdict"]),
    ("overstride_entered", "Both signs were found to stand out.", ["verdict"]),
])
def test_a_true_count_of_signs_passes_whatever_it_cites(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


# ---------------------------------------------------------------- which way a negation points (cycle 3, finding 4)

@pytest.mark.parametrize("scenario, text, facts", [
    ("overstride_estimated", "Your shin angle just after landing was not only higher than most reference runners, but "
                             "your foot also landed further ahead.", ["shin", "reach"]),
    ("overstride_estimated", "Your shin angle just after landing was nothing short of unusual.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing couldn't be more unusual.", ["shin"]),
    ("overstride_estimated", "Your shin angle just after landing was not just unusual.", ["shin"]),
    ("overstride_estimated", "Your foot landed further ahead of your hips than most reference runners, and your shin "
                             "angle was no less unusual.", ["reach", "shin"]),
    ("clean", "Your foot landed not only well ahead of your hips but also ahead of most reference runners.", ["reach"]),
    ("clean", "Your foot position was nothing short of unusual.", ["reach"]),
    ("clean", "Your shin angle just after landing could not have been more unusual.", ["shin"]),
])
def test_an_emphatic_negation_affirms_the_direction(scenario, text, facts, rule):
    f = findings_for(scenario)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("stands out, but it does not" in e for e in errs), errs


@pytest.mark.parametrize("scenario, text, facts", [
    ("overstride_estimated", "Your foot landed not only well ahead of your hips but also further ahead than most "
                             "runners.", ["reach"]),
    ("overstride_estimated", "Your foot position was not at all usual.", ["reach"]),
    ("clean", "Neither your foot position nor your shin angle stood out.", ["reach", "shin"]),
    ("overstride_entered", "Neither your foot position nor your shin angle was within the usual range.",
     ["reach", "shin"]),
])
def test_a_negation_read_the_right_way_round_passes(scenario, text, facts, rule):
    f = findings_for(scenario)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


# ---------------------------------------------------------------- a unit joined by a hyphen (cycle 3, finding 5)

@pytest.mark.parametrize("text, expected", [
    ("a 25-degree shin angle", [("25", "degrees")]),
    ("a 2.5-metre stride", [("2.5", "m")]),
    ("a 27-cm reach", [("27", "cm")]),
    ("a 90-percent share", [("90", "percent")]),
    ("a 25-millisecond delay", [("25", "ms")]),
    ("a 10-km/h pace", [("10", "kmh")]),
    ("a 0.36-leg-length reach", [("0.36", "ll")]),
    ("a twenty-five-degree angle", [("25", "degrees")]),
    ("5-10 degrees", [("5", "degrees"), ("10", "degrees")]),            # a range is still a range
])
def test_a_unit_joined_by_a_hyphen_is_read(text, expected):
    assert fb._numbers_with_units(text) == expected


@pytest.mark.parametrize("text, facts", [
    ("Your shin was at a 25-degree angle just after landing.", ["shin"]),
    ("Your stride length was a {ll:.2f}-metre stride.", ["stride"]),      # a leg-length value given as metres
    ("Your foot landed a 27-cm distance ahead of your hips.", ["reach"]),
])
def test_a_hyphen_joined_number_is_checked_in_its_unit(text, facts, possible, rule):
    text = text.format(ll=possible["summary"]["stride"]["stride_ll"])
    errs = fb.trace(_reply(*BASE, (text, facts), f=possible, rule=rule), possible, rule)
    assert any("number not in the facts it cites" in e for e in errs), errs


# ---------------------------------------------------------------- a percentage as a ratio (cycle 3, finding 6)

@pytest.mark.parametrize("text, facts", [
    ("Your foot landed 50 percent further ahead of your hips than most reference runners.", ["reach"]),
    ("Your foot landed 90% further ahead of your hips than most reference runners.", ["reach"]),
    ("Your foot landed about 25 percent further ahead of your hips than most reference runners.", ["reach"]),
    ("Your foot landed ninety percent further ahead of your hips than most reference runners.", ["reach"]),
    ("Your foot landed further ahead of your hips than most reference runners, by 90%.", ["reach"]),
    ("Your foot landed 95 percent further ahead of your hips than most reference runners.", ["reach"]),
])
def test_a_percentage_cannot_be_a_ratio(text, facts, possible, rule):
    errs = fb.trace(_reply(*BASE, (text, facts), f=possible, rule=rule), possible, rule)
    assert any("(ratio)" in e for e in errs), errs


@pytest.mark.parametrize("text", ["Your shin angle just after landing was 77% lower than most reference runners.",
                                  "Your shin angle just after landing was 77 percent smaller than for most reference "
                                  "runners."])
def test_a_percentile_mirror_cannot_be_a_ratio(text, s003, rule):
    base = [("Overstriding is possible in this clip.", ["verdict"])]
    errs = fb.trace(_reply(*base, (text, ["shin"]), f=s003, rule=rule), s003, rule)
    assert any("(ratio)" in e for e in errs), errs


@pytest.mark.parametrize("text", ["Your foot landed further ahead than 95 percent of reference runners.",
                                  "Your foot landed well ahead of your hips, higher than at least 90% of reference "
                                  "runners."])
def test_a_share_of_runners_still_passes(text, possible, rule):
    assert fb.trace(_reply(*BASE, (text, ["reach"]), f=possible, rule=rule), possible, rule) == []


# A share of runners is a percentile said the other way: "higher than N% of reference runners" says the value is at
# or above the Nth percentile, "lower than N%" at or below the (100 - N)th. It is checked against the computed
# percentile, in both directions (cycle 5, finding 2).
SHARE_REJECTS = [
    ("s003", "Your shin angle just after landing was higher than 77% of reference runners.", ["shin"]),
    ("s003", "Your shin angle just after landing was higher than 75% of reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was higher than 95% of reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was steeper than 95% of reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was in the top 5% of reference runners.", ["shin"]),
    ("overstride_entered", "Your shin angle just after landing was lower than 95% of reference runners.", ["shin"]),
    ("overstride_entered", "Your foot landed less far ahead of your hips than 95% of reference runners.", ["reach"]),
    ("overstride_entered", "Your shin angle just after landing was in the bottom 5% of reference runners.", ["shin"]),
    ("overstride_entered", "Your knee was more bent at landing than 90% of reference runners.", ["knee"]),
    ("clean", "Your step rate was higher than 90% of reference runners.", ["step_rate"]),
]
SHARE_PASSES = [
    ("s003", "Your shin angle just after landing was lower than 77% of reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was lower than 95% of reference runners.", ["shin"]),
    ("clean", "Your shin angle just after landing was in the bottom 5% of reference runners.", ["shin"]),
    ("overstride_entered", "Your foot landed further ahead of your hips than at least 95% of reference runners.",
     ["reach"]),
    ("overstride_entered", "Your shin was more extended just after landing than 95% of reference runners.", ["shin"]),
    ("overstride_entered", "Your knee was straighter at landing than 90% of reference runners.", ["knee"]),
]


def _share_findings(scenario, s003):
    return s003 if scenario == "s003" else findings_for(scenario)


@pytest.mark.parametrize("scenario, text, facts", SHARE_REJECTS)
def test_a_share_of_runners_is_checked_against_the_percentile(scenario, text, facts, s003, rule):
    f = _share_findings(scenario, s003)
    errs = fb.trace(_in_context(f, rule, text, facts), f, rule)
    assert any("% of reference runners, but" in e for e in errs), errs


@pytest.mark.parametrize("scenario, text, facts", SHARE_PASSES)
def test_a_share_of_runners_true_of_the_clip_passes(scenario, text, facts, s003, rule):
    f = _share_findings(scenario, s003)
    assert fb.trace(_in_context(f, rule, text, facts), f, rule) == []


def test_the_step_rate_cues_own_ratio_traces(rule):
    """The one ratio a fact states: the step-rate cue's 5 to 10 percent."""
    import test_advice
    f = test_advice.ev.findings_for("borderline")
    t = next(r["target"] for r in f["advice"]["recommendation"] if r["id"] == "cadence_up")
    facts = fb.fact_table(f, rule)
    assert facts["step_rate"]["values"]["ratio"] == [float(x) for x in t["pct"]]
    text = f"The cue's range of {t['low_spm']} to {t['high_spm']} steps per minute is {t['pct'][0]} to {t['pct'][1]} " \
           f"percent above your step rate of {t['measured_spm']}."
    errs = fb.trace({"sentences": [{"text": text, "facts": ["step_rate"]}], "cue_ids": ["cadence_up"]}, f, rule)
    assert not [e for e in errs if "number" in e], errs
    bad = text.replace(f"{t['pct'][1]} percent above", f"{t['pct'][1] + 15} percent above")
    errs = fb.trace({"sentences": [{"text": bad, "facts": ["step_rate"]}], "cue_ids": ["cadence_up"]}, f, rule)
    assert any("(ratio)" in e for e in errs), errs


# ---------------------------------------------------------------- a written sign counts (cycle 3, finding 8)

@pytest.mark.parametrize("text, expected", [
    ("-11 degrees", [("-11", "degrees")]),
    ("+11 degrees", [("+11", "degrees")]),
    ("minus 11 degrees", [("-11", "degrees")]),
    ("plus 11 degrees", [("+11", "degrees")]),
    ("5-10 degrees", [("5", "degrees"), ("10", "degrees")]),               # a range, not a negative ten
    ("0.30-0.40 leg lengths", [("0.30", "ll"), ("0.40", "ll")]),
    ("plus or minus 10%", [("10", "percent")]),                            # a spread, not a signed value
    ("typical -3 to 7", [("-3", None), ("7", None)]),
])
def test_a_written_sign_is_kept_with_its_number(text, expected):
    assert fb._numbers_with_units(text) == expected


def test_a_signed_number_must_match_in_sign():
    assert fb._is_grounded("-11", [-11.0]) and fb._is_grounded("11", [-11.0])     # a bare number is a magnitude
    assert not fb._is_grounded("+11", [-11.0]) and fb._is_grounded("+7", [7.0])


@pytest.mark.parametrize("text, ok", [
    ("Your shin angle just after landing was +11 degrees.", False),
    ("Your shin angle just after landing was plus 11 degrees.", False),
    ("Your shin angle just after landing was -11 degrees.", True),
    ("Your shin angle just after landing was minus 11 degrees.", True),
])
def test_a_shin_angle_keeps_its_direction(text, ok, rule):
    f = findings_for("clean")
    shin = next(s for s in f["verdict"]["signs"] if s["id"] == "tibia_lr")
    assert round(shin["median"]) == -11
    errs = fb.trace(_in_context(f, rule, text, ["shin"]), f, rule)
    assert (errs == []) == ok, errs


# ---------------------------------------------------------------- the engine's own sentences, restated

@pytest.mark.parametrize("reach, fps, speed, height, fid, start, level", [
    (0.28, 60.0, None, None, "interpretation", "Your foot-ahead distance is somewhat higher", None),
    (0.28, 60.0, 3.0, 175.0, "interpretation", "Your foot-ahead distance is somewhat higher", None),
    (0.28, 60.0, None, None, "change.1", "Across that speed range", None),
    (0.45, 60.0, None, None, "change.1", "Across that speed range", None),
    (0.45, 60.0, None, None, "change.1", "Enter your treadmill speed", None),
    # speed entered, height not, ends that differ: 'the reading could be "X" or "Y"' (cycle 4, finding 8)
    (0.26, 30.0, 2.5, None, "change.1", "Within the current range", "not_detected"),
    (0.39, 30.0, 3.0, None, "change.1", "Within the current range", "possible"),
    # a shin sentence whose reference labels ("25th to 75th") every sign holds: credited to the shin, so its "lower
    # than most" is not read as the foot's (cycle 4, finding 2)
    (0.30, 30.0, 4.0, 175.0, "shin", "reference runners at this speed", "not_detected"),
    (0.35, 30.0, 4.0, None, "shin", "reference runners at this speed", "possible"),
])
def test_engine_sentences_naming_a_level_or_a_negation_still_trace(reach, fps, speed, height, fid, start, level, rule):
    """Restated as written, citing the facts auto_trace finds and the fact it came from (the reviewer's sweep)."""
    f = build_findings(make_runner(gait="treadmill", reach_ic=reach, fps=fps)[0], speed, height)[0]
    assert level is None or f["verdict"]["level"] == level
    sent = next(s for s in fb._sentences(fb.fact_table(f, rule)[fid]["about"]) if s.startswith(start))
    ids = list(dict.fromkeys(fb.auto_trace(sent, f, rule)[0]["facts"] + [fid] + (["verdict"] if level else [])))
    conf = f["advice"].get("confidence") or {}
    extra = [{"text": conf["text"], "facts": ["confidence"]}] if conf.get("level") else []
    reply = {"sentences": [{"text": sent, "facts": ids}] + extra, "cue_ids": fb.available_cue_ids(f, rule)[:1]}
    assert fb.trace(reply, f, rule) == []


# ---------------------------------------------------------------- the checker never raises

_FUZZ_WORDS = ("none of your no neither not one both each the signs sign of overstriding overstrode it this was were "
               "found to be within usual range stand out stands stood lower higher than 95% 5% of reference runners in "
               "the top bottom would read \"likely\" \"possible\" \"not detected\" at slow fast end from to reading "
               "could be or before result can stated as verdict , : ; ( ) your foot shin knee step rate failed and it "
               "is clearly may perhaps seemed pointed if not likely possible confidence high highest moderate on side "
               "could determined judged this clip only one").split(" ")


def test_the_checker_never_raises_on_random_wording(rule):
    """600 seeded random replies built from the words the rules key on, over every verdict level: each is checked,
    none makes the checker raise (a crash would fall back to the template, but should not happen)."""
    import random
    rnd = random.Random(5)
    clips = [findings_for(n) for n in ("clean", "overstride_estimated", "overstride_entered", "front_view")]
    for _ in range(600):
        f = rnd.choice(clips)
        text = " ".join(rnd.choice(_FUZZ_WORDS) for _ in range(rnd.randint(3, 25))) + "."
        ids = rnd.sample(["verdict", "reach", "shin", "knee", "step_rate", "confidence"], rnd.randint(1, 3))
        assert isinstance(fb.trace({"sentences": [{"text": text, "facts": ids}], "cue_ids": []}, f, rule), list)
