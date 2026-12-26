"""checks.py: is the step rate low, and do the feet land too close together. Limits are in rules/steps.yaml."""
import json
from pathlib import Path

import pytest

from gaitcoach.checks import narrow_steps_check, step_rate_check
from gaitcoach.extras import reference
from gaitcoach.verdict import load_rule

RULE = load_rule("steps")
LABELS = json.loads((Path(__file__).parent / "golden" / "form_labels.json").read_text())["clips"]


@pytest.mark.parametrize("spm, result", [(140, "low"), (155, "low"), (159.4, "low"), (159.6, "ok"), (160, "ok"), (168, "ok"), (190, "ok")])
def test_below_160_is_low(spm, result):
    assert step_rate_check(spm)["result"] == result


@pytest.mark.parametrize("spm, target", [
    (157, [165, 170]),        # 5 to 10% more, kept inside 160 to 170
    (155, [163, 170]),
    (148, [160, 163]),
    (146, [153, 161]),        # 10% more barely reaches 160: go up in stages
    (140, [147, 154]),
])
def test_the_target_is_5_to_10_percent_more_and_never_above_170(spm, target):
    c = step_rate_check(spm)
    assert c["target"] == target
    assert all(str(t) in c["try"] for t in target)
    assert ("160 to 170" in c["try"]) == (spm < 147)


def test_every_low_rate_gets_a_reachable_target():
    for spm in range(100, 160):
        lo, hi = step_rate_check(spm)["target"]
        assert spm < lo <= hi <= 170
        assert hi <= round(spm * 1.10)
        assert hi - lo >= 2, spm                       # a range, not "160 to 160"


def test_a_rate_that_is_not_low_gets_no_target_and_no_advice():
    c = step_rate_check(165)
    assert c["target"] is None and c["try"] is None


@pytest.mark.parametrize("width, result", [
    (-0.06, "yes"), (0.0, "yes"), (0.041, "yes"), (0.043, "borderline"), (0.083, "borderline"), (0.085, "no"), (0.15, "no")])
def test_narrow_means_the_heels_overlap_by_more_than_half(width, result):
    assert narrow_steps_check(width)["result"] == result


def test_step_width_limits_are_half_a_heel_and_a_whole_heel():
    w = RULE["step_width"]
    assert w["narrow_below"] == pytest.approx(w["heel_width"] / 2) and w["clear_from"] == pytest.approx(w["heel_width"])
    assert w["heel_width"] == pytest.approx(0.041 / 0.49, abs=0.001)       # heel 4.1% of height, leg 49% of height


def test_only_narrow_steps_get_something_to_try():
    assert narrow_steps_check(0.0)["try"]
    assert narrow_steps_check(0.06)["try"] is None and narrow_steps_check(0.12)["try"] is None


def test_the_gap_is_also_given_in_heel_widths_next_to_a_typical_runner():
    c = narrow_steps_check(0.042)
    assert c["heels"] == 0.5
    assert c["typical_heels"] == pytest.approx(reference()["measures"]["step_width"]["percentiles"]["50"] / 0.084, abs=0.06)


def test_most_healthy_runners_are_not_called_narrow():
    p = reference()["measures"]["step_width"]["percentiles"]
    assert narrow_steps_check(p["25"])["result"] != "yes" and narrow_steps_check(p["50"])["result"] == "no"


@pytest.mark.parametrize("name", ["rear_high", "rear_low"])
def test_the_labelled_step_widths_and_the_app_give_the_same_answer(name):
    """Both raters also marked the left and right shoes as overlapping at every step of both clips."""
    from gaitcoach.pose import PoseSeq
    from gaitcoach.rear import analyze_rear
    app = analyze_rear(PoseSeq.load(Path(__file__).parent / "fixtures" / "pose" / f"{name}.npz")).step_width
    widths = [app, *LABELS[name]["step_width_by_rater"].values()]
    assert {narrow_steps_check(w)["result"] for w in widths} == {"yes"}


def test_no_injury_claims():
    texts = [c[k] or "" for c in (step_rate_check(150), step_rate_check(170), narrow_steps_check(0.0), narrow_steps_check(0.06),
                                  narrow_steps_check(0.12)) for k in ("text", "why", "try")]
    assert "injur" not in " ".join(texts).lower()


def test_every_source_is_listed():
    for part in ("step_rate", "step_width"):
        assert RULE[part]["citations"] and set(RULE[part]["citations"]) <= set(RULE["citations"])


# ---------------------------------------------------------------- in the reports

def test_a_side_clip_gets_the_step_rate_check_and_one_target():
    from test_advice import ev
    f = ev.findings_for("overstrider_entered")
    assert [c["id"] for c in f["checks"]] == ["step_rate"]
    cue = next((r for r in f["advice"]["recommendation"] if r["id"] == "cadence_up"), None)
    low = ev.findings_for("very_low_cadence")
    c = low["checks"][0]
    assert c["result"] == "low"
    rec = next(r for r in low["advice"]["recommendation"] if r["id"] == "cadence_up")
    assert [rec["target"]["low_spm"], rec["target"]["high_spm"]] == c["target"]      # never two different numbers
    assert cue is None or cue["target"]["low_spm"] > f["summary"]["cadence_spm"]


def test_the_checks_do_not_touch_the_overstriding_verdict():
    from test_advice import ev
    f = ev.findings_for("very_low_cadence")
    assert not any(s["id"].startswith(("cadence", "step")) for s in f["verdict"]["signs"])


def test_a_clip_from_behind_gets_both_checks():
    from test_rear import rear_runner

    from gaitcoach.cli import report_md
    from gaitcoach.pipeline import build_findings
    f, _ = build_findings(rear_runner(width=0.0, spm=150))
    assert [(c["id"], c["result"]) for c in f["rear"]["checks"]] == [("narrow_steps", "yes"), ("step_rate", "low")]
    md = report_md(f)
    assert "Narrow steps: yes" in md and "Step rate: low" in md
    f, _ = build_findings(rear_runner(width=0.12, spm=170))
    assert [c["result"] for c in f["rear"]["checks"]] == ["no", "ok"]


@pytest.mark.parametrize("cadence", [140, 150, 155, 159, 160, 162, 165, 168, 170, 172, 187, 205])
def test_an_overstrider_is_only_told_to_step_quicker_when_the_step_rate_is_low(cadence):
    """The advice and the step rate check agree: no target above the goal, and none for a rate already in it."""
    from synth import make_runner

    from gaitcoach.pipeline import build_findings
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.42, cadence=float(cadence))[0], 3.33)      # no height, as on the coach clip
    assert f["verdict"]["level"] in ("possible", "likely")
    check = f["checks"][0]
    rec = {r["id"]: r for r in f["advice"]["recommendation"]}
    assert ("cadence_up" in rec) == (check["result"] == "low") == (cadence < 160)
    assert ("cadence_up" in [c["id"] for c in f["feedback"]["cues"]]) == (cadence < 160) and "land_under" in rec
    if cadence < 160:
        t = rec["cadence_up"]["target"]
        assert [t["low_spm"], t["high_spm"]] == check["target"] and t["high_spm"] <= 170
