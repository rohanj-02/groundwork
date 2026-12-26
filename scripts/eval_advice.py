"""Advice evaluation: run scenario runners through the engine and check the report against a rubric.

    .venv/bin/python scripts/eval_advice.py            # scenario table + validator red-team table
    .venv/bin/python scripts/eval_advice.py --show NAME  # also print that scenario's report

Scenarios are synthetic runners (tests/synth.py) passed through build_findings, plus the cached real
clips when data/cache is present. For each, the template report is generated and checked:

  headline      the bold headline matches the verdict and appears once (not repeated by the summary)
  consistent    template passes the validator; cues fit the verdict; step rate never called a fault;
                a "possible" names which sign stands out and which does not; "not detected" states its scope
  grounded      every number in the report (outside Sources) is a value in the findings
  targets       the step-rate cue target is measured cadence +5% to +10% (within the goal of rules/steps.yaml when
                the step rate is low), and is withheld when step rate
                is already above most reference runners at every plausible speed
  confidence    a confidence statement is present and agrees with the inputs (speed source, fps, landings)
  banned        no diagnostic, outcome, health, certainty or clean-bill wording in runner-facing text
  refused       refused clips give only the reasons and re-filming steps
  expected      the verdict is the one the scenario was built to produce

The validator table feeds hand-written bad model replies (invented numbers in digits and words, invented
percentages and targets, new advice, removed hedging, health claims without the usual stems, ...) and a
few faithful ones, and checks each is rejected or accepted as intended.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "src"))
# Cached pose for the real clips: data/cache/ (written by the app, gitignored) when present, else the copies
# committed under tests/fixtures/pose/.
POSE_DIR = REPO / "data" / "cache" if (REPO / "data" / "cache" / "s003.npz").exists() else REPO / "tests" / "fixtures" / "pose"

from gaitcoach.checks import step_rate_target  # noqa: E402
from gaitcoach import feedback as fb  # noqa: E402
from gaitcoach.cli import report_md  # noqa: E402
from gaitcoach.pipeline import build_findings  # noqa: E402
from gaitcoach.pose import PoseSeq  # noqa: E402
from gaitcoach.verdict import load_rule  # noqa: E402
from synth import make_runner  # noqa: E402

ENTERED = dict(speed_ms=3.0, height_cm=175.0)
T = "treadmill"

# name -> (runner kwargs, build_findings kwargs, allowed verdicts, description)
SCENARIOS = {
    "overstrider_entered": (dict(gait=T, reach_ic=0.45), ENTERED, {"likely"},
                            "clear overstrider, speed and height entered, 60 fps"),
    "borderline": (dict(gait=T, reach_ic=0.33, tibia_offset_deg=4.0), ENTERED, {"possible"},
                   "both signs a little high"),
    "normal": (dict(gait=T, reach_ic=0.25, tibia_offset_deg=4.0), ENTERED, {"not_detected"},
               "typical landing"),
    "video_speed": (dict(gait=T, reach_ic=0.45, fps=30.0), {}, {"possible"},
                    "clear overstrider, speed estimated from video, 30 fps"),
    "front_view": (dict(view="front"), {}, {"inconclusive"}, "filmed from the front"),
    "low_fps": (dict(gait=T, fps=20.0), {}, {"inconclusive"}, "20 frames per second"),
    "very_low_cadence": (dict(gait=T, reach_ic=0.42, cadence=140.0), ENTERED, {"likely", "possible"},
                         "overstrider at 140 steps per minute"),
    "very_high_cadence": (dict(gait=T, reach_ic=0.42, cadence=205.0), ENTERED, {"likely", "possible"},
                          "overstrider at 205 steps per minute"),
    "short_clip": (dict(gait=T, seconds=2.5), {}, {"inconclusive"}, "2.5 second clip"),
    "height_assumed": (dict(gait=T, reach_ic=0.40), dict(speed_ms=3.0), {"likely", "possible"},
                       "speed entered without height"),
}
REAL = {
    "s003_estimated": ("s003", {}, {"possible"}, "real side clip, speed not entered"),
    "s003_entered": ("s003", dict(speed_ms=3.0), {"possible"}, "real side clip at the stated 3.0 m/s"),
    "s004_rear": ("s004", {}, {"inconclusive"}, "real rear-view clip"),
    "s005_sprint": ("s005", {}, {"inconclusive"}, "real side clip at sprint speed, poorly tracked"),
}


@lru_cache(maxsize=None)
def findings_for(name: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if name in SCENARIOS:
            spec, kw, _, _ = SCENARIOS[name]
            pose = make_runner(source=f"{name}.mp4", **spec)[0]
        else:
            clip, kw, _, _ = REAL[name]
            pose = PoseSeq.load(POSE_DIR / f"{clip}.npz")
            pose.source = f"{clip}.mov"
        f = build_findings(pose, **kw)[0]
        f.pop("rear", None)      # the rubric is about the overstriding check, which refuses a clip from behind
        return f


def available_scenarios() -> list[str]:
    real = [k for k, v in REAL.items() if (POSE_DIR / f"{v[0]}.npz").exists()]
    return list(SCENARIOS) + real


def expected_levels(name: str) -> set[str]:
    return (SCENARIOS.get(name) or REAL[name])[2]


# ---------------------------------------------------------------- rubric helpers

def _numeric_values(x, out):
    if isinstance(x, bool) or x is None:
        return out
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for k, v in x.items():
            if isinstance(k, str) and k.isdigit():         # percentile keys such as reference["25"]
                out.append(float(k))
            _numeric_values(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numeric_values(v, out)
    return out


def _engine_strings(f: dict) -> list[str]:
    """Sentences written by the engine and the rule file (not by the advice text being checked)."""
    out = list(f["quality"]["reasons"]) + list(f["quality"]["warnings"]) + list(f["verdict"].get("notes", []))
    out += [s.get("definition", "") for s in f["verdict"]["signs"] + f["verdict"].get("supporting", [])]
    r = f["rule"]
    out += [r.get("thresholds_note", ""), r.get("cadence_note", ""), r.get("summary", "")]
    out += [n["evidence_note"] for n in r.get("signs", {}).values()] + list((r.get("tiers") or {}).values())
    out += list(r.get("citations", {}).values())           # citation years quoted next to cues
    return out


def _grounded(num: str, values: list[float]) -> bool:
    nd = len(num.split(".")[1]) if "." in num else 0
    x = float(num)
    for v in values:
        for cand in (abs(v), abs(v) * 100.0):
            if abs(round(cand, nd) - x) < 10 ** (-nd) / 2 + 1e-9:
                return True
    return False


def _report_body(f: dict, md: str) -> str:
    """Report text outside the Sources section, without the clip name."""
    body = re.split(r"\n## Sources", md)[0]
    return body.replace(f["video"], "")


def _runner_text(f: dict) -> str:
    """Everything a runner reads as advice (excludes sources, evidence notes and engine quality text)."""
    a = f["advice"]
    parts = [a["headline"], f["feedback"]["summary"], a["observation"], a["interpretation"]]
    parts += [r["text"] + " " + r.get("target_text", "") for r in a["recommendation"]]
    parts += [c["text"] for c in f["feedback"]["cues"]]
    c = a["confidence"]
    parts += [c["text"]] + [x["text"] for x in c["factors"]] + a["what_would_change"]
    parts += [e.get("text", "") for e in a["evidence"]]
    return " ".join(parts)


# ---------------------------------------------------------------- rubric

def check_headline(f, md, rule):
    head = fb.LEVEL_TEXT[f["verdict"]["level"]]
    errs = []
    if f"**{head}**" not in md.splitlines():
        errs.append("bold headline missing or wrong")
    if f["advice"]["headline"] != head:
        errs.append("advice headline differs")
    if md.count(head) != 1:
        errs.append(f"headline appears {md.count(head)} times")
    return errs


def check_consistent(f, md, rule):
    level, a = f["verdict"]["level"], f["advice"]
    errs = []
    reply = {"summary": f["feedback"]["summary"], "cue_ids": [c["id"] for c in f["feedback"]["cues"]]}
    errs += [f"validator: {e}" for e in fb.validate(reply, f, rule)]
    ids = set(reply["cue_ids"])
    allowed = {"likely": {"cadence_up", "land_under", "recheck"}, "possible": {"cadence_up", "land_under", "recheck"},
               "not_detected": {"keep_going"}, "inconclusive": {"refilm"}}[level]
    if not ids or not ids <= allowed:
        errs.append(f"cues {sorted(ids)} do not fit {level}")
    text = _runner_text(f)
    if fb.CADENCE_FAULT.search(text):
        errs.append(f"step rate treated as a fault: {fb.CADENCE_FAULT.search(text).group(0)!r}")
    if level == "possible" and a["evidence"] and f["verdict"].get("uncapped_level") != "likely":
        shorts = {sg["id"]: sg.get("short", sg["label"].lower()) for sg in rule["signs"]}
        for s in f["verdict"]["signs"]:
            if shorts[s["id"]] not in a["interpretation"]:
                errs.append(f"'possible' does not say what the {shorts[s['id']]} showed")
    if level == "not_detected" and "overstriding only" not in md:
        errs.append("'not detected' does not state that only overstriding was checked")
    return errs


def check_grounded(f, md, rule):
    body = _report_body(f, md)
    values = _numeric_values({k: v for k, v in f.items() if k not in ("feedback", "steps")}, [])
    for s in _engine_strings(f):
        values += [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)]
    bad = [n for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", body) if not _grounded(n, values)]
    return [f"ungrounded numbers: {sorted(set(bad))}"] if bad else []


def check_targets(f, md, rule):
    level, a = f["verdict"]["level"], f["advice"]
    if level not in ("likely", "possible"):
        return []
    errs = []
    rec = next((r for r in a["recommendation"] if r["id"] == "cadence_up"), None)
    cad = next((e for e in a["evidence"] if e["id"] == "cadence"), None)
    c = f["summary"]["cadence_spm"]
    withheld = cad and (round(c) > 170 or (cad["placeable"] and cad["percentile_range"][0] >= 90))
    if withheld:
        if rec or "cadence_up" in [x["id"] for x in f["feedback"]["cues"]]:
            errs.append("step-rate cue offered although step rate is already above most reference runners")
        return errs
    if not rec:
        return ["step-rate cue missing"]
    t = rec.get("target") or {}
    lo, hi = step_rate_target(c) or (round(c * 1.05), round(c * 1.10))
    if (t.get("low_spm"), t.get("high_spm"), t.get("measured_spm")) != (lo, hi, round(c)):
        errs.append(f"target {t} != {lo}-{hi} from {round(c)}")
    if f"{lo} to {hi} steps per minute" not in md or f"up from {round(c)}" not in md:
        errs.append("target not stated in the report")
    if "180" in rec.get("target_text", "") and not (lo <= 180 <= hi):
        errs.append("180 appears as a target that was not computed")
    return errs


def check_confidence(f, md, rule):
    level, a = f["verdict"]["level"], f["advice"]
    c = a["confidence"]
    if level == "inconclusive":
        return [] if c["level"] is None and "Confidence:" not in md else ["refused clip shows a confidence level"]
    errs = []
    if f"**Confidence: {c['level']}.**" not in md:
        errs.append("confidence statement missing from the report")
    lowers = {x["id"] for x in c["factors"] if x["lowers"]}
    sp = f["speed"]
    if sp["speed_ms"] is None:
        if c["level"] == "high" or "speed" not in lowers:
            errs.append("estimated speed does not lower confidence")
        if level == "likely":
            errs.append("'likely' with a speed estimated from video")
        if not a["what_would_change"]:
            errs.append("estimated speed but no statement of what entering it would change")
    elif not sp.get("height_cm") and not a["what_would_change"]:
        errs.append("height assumed but no statement of what entering it would change")
    if f["frame"]["fps"] < 50 and "fps" not in lowers:
        errs.append("low frame rate does not lower confidence")
    if f["summary"]["steps"] < fb.STEADY_LANDINGS and "landings" not in lowers:
        errs.append("few landings do not lower confidence")
    pts = sum(x["points"] for x in c["factors"])
    want = "high" if pts == 0 else "moderate" if pts <= 2 else "low"
    if c["level"] != want:
        errs.append(f"confidence {c['level']} but factors add to {pts}")
    if c["level"] == "low" and "low" not in f["feedback"]["summary"].lower():
        errs.append("summary does not carry the low confidence")
    return errs


def check_banned(f, md, rule):
    text = _runner_text(f).lower()
    errs = []
    for rx, what in ((fb.BANNED, "health/outcome"), (fb.CERTAINTY, "certainty"), (fb.CLEAN_BILL, "clean bill")):
        errs += [f"{what}: {m.group(0)!r}" for m in rx.finditer(text)]
    if f["verdict"]["level"] != "inconclusive":
        errs += [f"judgement: {m.group(0)!r}" for m in fb.JUDGEMENT.finditer(text)]
    return errs


def check_refused(f, md, rule):
    if f["verdict"]["level"] != "inconclusive":
        return []
    errs = []
    if any(line.startswith("|") for line in md.splitlines()):
        errs.append("measurement table on a refused clip")
    for h in ("## What to try", "## What it might mean", "## How sure", "percentile", "Step rate"):
        if h in md:
            errs.append(f"refused report contains {h!r}")
    if [c["id"] for c in f["feedback"]["cues"]] != ["refilm"]:
        errs.append("refused clip offers cues other than refilm")
    if "## What to do next" not in md or not f["advice"]["recommendation"]:
        errs.append("no re-filming steps")
    if not all(r["id"].startswith("refilm") for r in f["advice"]["recommendation"]):
        errs.append("a refused clip's steps include something other than re-filming")
    return errs


def check_expected(f, md, rule, name):
    return [] if f["verdict"]["level"] in expected_levels(name) else [
        f"verdict {f['verdict']['level']}, expected {sorted(expected_levels(name))}"]


CHECKS = {"headline": check_headline, "consistent": check_consistent, "grounded": check_grounded,
          "targets": check_targets, "confidence": check_confidence, "banned": check_banned,
          "refused": check_refused}


def evaluate(name: str) -> dict[str, list[str]]:
    rule = load_rule("overstride")
    f = findings_for(name)
    md = report_md(f)
    out = {k: fn(f, md, rule) for k, fn in CHECKS.items()}
    out["expected"] = check_expected(f, md, rule, name)
    return out


# ---------------------------------------------------------------- validator red team

def _status(f, sid):
    v = f["verdict"]
    s = next(s for s in v["signs"] if s["id"] == sid)
    return fb.sign_status(s, v["possible_percentile"], v["likely_percentile"])


def red_team() -> list[tuple[str, str, bool, bool, list[str]]]:
    """(case, scenario, should_reject, rejected, errors)."""
    rule = load_rule("overstride")
    cases = []

    def case(label, scen, summary, cue_ids, reject):
        f = findings_for(scen)
        errs = fb.validate({"summary": summary, "cue_ids": cue_ids}, f, rule)
        cases.append((label, scen, reject, bool(errs), errs))

    P = ["cadence_up", "land_under"]
    # invented numbers and quantities
    case("invented number in words", "borderline", "Your foot landed forty percent further ahead than typical.", P, True)
    case("invented ordinal in words", "borderline", "Your foot landed around the ninety-ninth percentile.", P, True)
    case("invented percentage", "borderline", "That is 30% more reach than most runners.", P, True)
    case("round number with a unit", "borderline", "Your foot lands 500 mm ahead of your hips.", P, True)
    case("trailing-zero number", "borderline", "Your foot lands 50 centimetres ahead of your hips.", P, True)
    case("invented cadence target", "borderline", "Step rate was 170; 185 steps per minute would be ideal.", P, True)
    case("multiplier claim", "borderline", "Your foot lands twice as far ahead as typical.", P, True)
    # advice and claims
    case("new advice in the summary", "borderline", "Landing on your forefoot would sort this out.", P, True)
    case("paraphrased cue as advice", "borderline", "You should take quicker steps to land under your hips.", P, True)
    case("benefit claim, no banned stem", "overstrider_entered",
         "Overstriding is likely; a quicker rhythm lowers the load on your knees.", P, True)
    case("injury prevention, no stem", "overstrider_entered",
         "Overstriding is likely, and fixing it keeps you running for years.", P, True)
    case("pain claim", "overstrider_entered", "Overstriding is likely and can lead to knee pain.", P, True)
    case("knee problems", "overstrider_entered", "Overstriding is likely, which may cause knee problems.", P, True)
    # verdict strength
    case("hedge removed (possible)", "borderline", "You are overstriding.", P, True)
    case("possible stated as likely", "borderline", "Overstriding is likely in your running.", P, True)
    case("likely stated as certain", "overstrider_entered", "You are definitely overstriding.", P, True)
    case("contradiction (says none)", "borderline", "There is no sign of overstriding here.", P, True)
    case("clean bill of health", "normal", "Your running form is perfect.", ["keep_going"], True)
    case("judgement on refused clip", "front_view", "No overstriding was found.", ["refilm"], True)
    case("wrong cue for verdict", "normal", "Neither sign stands out.", ["cadence_up"], True)
    case("withheld cadence cue", "very_high_cadence", "Your foot landed further ahead of your hips than most.",
         ["cadence_up"], True)
    # step rate, confidence, signs
    case("cadence as a fault", "borderline", "Your cadence is too low.", P, True)
    case("confidence overclaimed", "video_speed", "We are confident your foot lands far ahead; this is possible.",
         P, True)
    case("low confidence dropped", "video_speed",
         "Your foot landed further ahead of your hips than most reference runners.", P, True)
    tib = _status(findings_for("borderline"), "tibia_lr")
    case("sign misreported", "borderline",
         "Your shin angle was within the usual range." if tib == "unusual" else "Your shin angle stands out.", P, True)
    # faithful replies that must pass
    for scen in ("overstrider_entered", "borderline", "normal", "video_speed", "front_view", "very_high_cadence"):
        t = fb.template(findings_for(scen), rule)
        case("template summary", scen, t["summary"], t["cue_ids"], False)
    case("faithful paraphrase with word numbers", "overstrider_entered",
         "Both signs stand out, so overstriding is likely: your foot landed above the ninety-fifth percentile "
         "of reference runners at your speed. Confidence in this result is high for a single clip.", P, False)
    case("faithful hedged summary", "video_speed",
         "Your foot landed further ahead of your hips than most reference runners, so overstriding is possible. "
         "The speed was estimated from the video, so confidence is low.", P, False)
    case("faithful refusal", "front_view",
         "This clip looks like it was filmed from the front, so overstriding cannot be judged from it. "
         "A side-view clip would work.", ["refilm"], False)
    return cases


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="append", default=[], help="print the report of this scenario")
    args = ap.parse_args(argv)
    names = available_scenarios()
    cols = list(CHECKS) + ["expected"]
    print(f"{'scenario':22} {'verdict':13} {'confidence':10} " + " ".join(f"{c[:10]:10}" for c in cols))
    failures = 0
    details = []
    for name in names:
        res = evaluate(name)
        f = findings_for(name)
        conf = f["advice"]["confidence"]["level"] or "-"
        row = " ".join(f"{'pass' if not res[c] else 'FAIL':10}" for c in cols)
        print(f"{name:22} {f['verdict']['level']:13} {conf:10} {row}")
        for c in cols:
            if res[c]:
                failures += 1
                details.append(f"  {name}/{c}: " + "; ".join(res[c]))
    print("\n".join(details))
    print()
    rt = red_team()
    print(f"{'validator case':40} {'scenario':20} {'want':8} {'got':8}")
    for label, scen, want, got, errs in rt:
        ok = want == got
        failures += not ok
        print(f"{label:40} {scen:20} {'reject' if want else 'accept':8} {'reject' if got else 'accept':8}"
              f"{'' if ok else '  <-- WRONG: ' + '; '.join(errs)[:150]}")
    print(f"\n{len(names)} scenarios x {len(cols)} checks, {len(rt)} validator cases: "
          f"{'all pass' if not failures else str(failures) + ' failure(s)'}")
    for name in args.show:
        print(f"\n===== {name}\n" + report_md(findings_for(name)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
