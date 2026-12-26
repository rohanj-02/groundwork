"""Plain-language feedback over measured findings.

The verdict and every number are produced by the engine. `advice()` turns the
findings into five deterministic parts (observation, evidence, interpretation,
recommendation, confidence). A language model is only allowed to phrase a short
summary over those parts and choose cues from the rule's list; its output is
checked by `validate()` and discarded in favour of a fixed template if it
introduces a number, a cue, advice or a claim the findings do not contain.
"""
from __future__ import annotations

import json
import re
import unicodedata

from . import quality

LEVEL_TEXT = {
    "likely": "Overstriding is likely in this clip.",
    "possible": "Overstriding is possible in this clip.",
    "not_detected": "No overstriding was detected in this clip.",
    "inconclusive": "This clip could not be judged for overstriding.",
}
NOT_MEDICAL = "This is a description of one clip, not medical advice."
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_HEIGHT_CM = 172.0
# Guidance constants quoted in re-filming advice; stored in findings so every number is traceable.
FILMING = {"min_fps": quality.MIN_FPS, "good_fps": 60, "min_seconds": 10}
STEADY_LANDINGS = 16          # below this a median over landings is noticeably less steady
SUMMARY_MAX_CHARS = 700
# A reply larger than this is rejected before any check runs, so checking time stays small whatever a model sends.
MAX_SENTENCES, MAX_FACTS_PER_SENTENCE, MAX_CUE_IDS = 12, 12, 8
MAX_REPLY_ECHO = 4000         # at most this much of a rejected reply is sent back to the model with the reasons

# ---------------------------------------------------------------- formatting


def _fmt_value(v: float, unit: str) -> str:
    return f"{v:.2f}" if unit == "leg lengths" else f"{v:.0f}"


def _with_unit(v: float, unit: str) -> str:
    """'0.34 leg lengths', '-1 degree', '14 degrees'."""
    s = _fmt_value(v, unit)
    return f"{s} {'degree' if unit == 'degrees' and s.lstrip('-') == '1' else unit}"


def _ordinal_n(p: float) -> str:
    p = round(p)
    return f"{p}{'th' if 11 <= p % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(p % 10, 'th')}"


def _ordinal(p: float) -> str:
    p = round(p)
    if p >= 95:
        return "above the 95th percentile"
    if p <= 5:
        return "below the 5th percentile"
    return f"around the {_ordinal_n(p)} percentile"


def pct_short(p: float) -> str:
    """Compact percentile for tables: 'above 95th', 'below 5th', '34th'."""
    p = round(p)
    return "above 95th" if p >= 95 else "below 5th" if p <= 5 else _ordinal_n(p)


def _quote(level: str) -> str:
    return {"likely": '"likely"', "possible": '"possible"', "not_detected": '"not detected"'}.get(level, level)


# ---------------------------------------------------------------- reading of one measure


def sign_status(s: dict, possible: float, likely: float) -> str:
    """unusual / raised / usual / low for verdict signs (direction high).
    For a direction-low supporting sign: unusual_low / low / usual / high."""
    p = s["percentile"]
    if s.get("direction", "high") == "low":
        if p <= 100 - likely:
            return "unusual_low"
        if p <= 100 - possible:
            return "low"
        if p >= possible:
            return "high"
        return "usual"
    if p >= likely:
        return "unusual"
    if p >= possible:
        return "raised"
    if p <= 100 - possible:
        return "low"
    return "usual"


# Which way a sign points, in words: one table for the engine and the checker. The engine writes a sign's status
# with the phrase filed under its claim (STATUS_TEXT, _sign_phrase), and the checker reads each phrase back as that
# claim (_direction_claims). So the engine's own words for one status ("closer under your hips than most" for a low
# reach) cannot be read as another. A status's claim is STATUS_CLAIM.
DIRECTION_WORDS = {
    "raised": {"generic": "higher than most", "reach_ic": "further ahead of your hips than most",
               "tibia_lr": "more extended just after landing than most"},
    "usual": {"generic": "within the usual range", "reach_ic": "within the usual distance ahead of your hips",
              "tibia_lr": "within the usual range"},
    "low": {"generic": "lower than most", "reach_ic": "closer under your hips than most", "tibia_lr": "lower than most"},
}
STATUS_CLAIM = {"unusual": "raised", "raised": "raised", "usual": "usual", "low": "low"}
_DW = DIRECTION_WORDS
STATUS_TEXT = {
    "unusual": f"stands out: {_DW['raised']['generic']} reference runners at this speed",
    "raised": f"somewhat {_DW['raised']['generic']} reference runners at this speed",
    "usual": f"{_DW['usual']['generic']} for reference runners at this speed",
    "low": f"{_DW['low']['generic']} reference runners at this speed (not a sign of overstriding)",
}


def _sign_phrase(s: dict, status: str) -> str:
    """Clause for the summary: what the value says, with its number and percentile."""
    num = f"{_with_unit(s['median'], s['unit'])}, {_ordinal(s['percentile'])}"
    words = {st: _DW[claim].get(s["id"]) for st, claim in STATUS_CLAIM.items()}
    if s["id"] == "reach_ic":
        return {"unusual": f"your foot landed {words['unusual']} reference runners at a similar speed ({num})",
                "raised": f"your foot landed somewhat {words['raised']} reference runners at a similar speed ({num})",
                "usual": f"your foot landed {words['usual']} ({num})",
                "low": f"your foot landed {words['low']} reference runners ({num})"}[status]
    if s["id"] == "tibia_lr":
        return {"unusual": f"your shin was {words['unusual']} reference runners ({num})",
                "raised": f"your shin was somewhat {words['raised']} reference runners ({num})",
                "usual": f"your shin angle just after landing was {words['usual']} ({num})",
                "low": f"your shin angle just after landing was {words['low']} reference runners ({num})"}[status]
    return f"{s['label'].lower()}: {num}"


def _shin_words(deg: float) -> str:
    if abs(deg) < 2:
        return "close to vertical"
    return "ankle ahead of the knee" if deg > 0 else "knee ahead of the ankle"


# ---------------------------------------------------------------- speed, cadence, confidence


def _speed_info(sp: dict) -> dict:
    height = sp.get("height_cm")
    leg_m = sp.get("leg_m") or 0.49 * (height or DEFAULT_HEIGHT_CM) / 100.0
    out = {"source": sp["source"], "entered": sp.get("speed_ms") is not None, "height_entered": bool(height),
           "height_cm_used": round(height or DEFAULT_HEIGHT_CM), "ll_per_s": round(sp["ll_per_s"], 1)}
    if sp.get("speed_ms") is not None:
        out.update(ms=round(sp["speed_ms"], 1), kmh=round(sp["speed_ms"] * 3.6, 1))
    else:
        lo, hi = sp["low"] * leg_m, sp["high"] * leg_m
        out.update(range_ms=[round(lo, 1), round(hi, 1)], range_kmh=[round(lo * 3.6), round(hi * 3.6)])
    return out


def _speed_text(si: dict) -> str:
    if si["entered"]:
        return f"{si['ms']:.1f} m/s ({si['kmh']:.1f} km/h)"
    (lo, hi), (klo, khi) = si["range_ms"], si["range_kmh"]
    return f"roughly {lo:.1f} to {hi:.1f} m/s ({klo} to {khi} km/h) for a runner {si['height_cm_used']} cm tall"


def _cadence_item(findings: dict, rule: dict) -> dict | None:
    sm = findings.get("summary") or {}
    cc = sm.get("cadence_context")
    c = sm.get("cadence_spm")
    if c is None or cc is None:
        return None
    lo, hi = cc["percentile_range"]

    def band(x):
        return "lower" if x <= 10 else "higher" if x >= 90 else "usual"
    # Placed only if the reading is the same at both ends of the plausible speed range.
    placeable = band(lo) == band(hi) and hi - lo <= 40
    ref = {k: round(cc["reference"][k]) for k in ("10", "50", "90")}
    p = round(cc["percentile"])
    status = band(p) if placeable else "unplaced"
    value = round(c)
    if placeable:
        where = {"lower": "lower than most of them", "higher": "higher than most of them",
                 "usual": _ordinal(p) if hi - lo <= 10 else
                 f"between {_ordinal(lo).replace('around ', '')} and {_ordinal(hi).replace('around ', '')}"}[status]
        text = (f"{value} steps per minute. Reference runners at this speed mostly run between {ref['10']} and "
                f"{ref['90']} (10th to 90th percentile), so yours is {where}. This is context, not a fault.")
    else:
        text = (f"{value} steps per minute. Step rate rises with speed, and without the treadmill speed it cannot be "
                f"placed reliably: depending on your real speed it would be "
                f"{_ordinal(lo).replace('around ', '')} to {_ordinal(hi).replace('around ', '')} among reference "
                "runners. This is context, not a fault.")
    return {"id": "cadence", "role": "context", "label": "Step rate", "value": value, "unit": "steps per minute",
            "percentile": p, "percentile_range": [round(lo), round(hi)], "reference": ref, "placeable": placeable,
            "status": status, "used_in_verdict": False, "text": text,
            "note": " ".join(rule.get("cadence_note", "").split())}


def _confidence(findings: dict, si: dict) -> dict:
    v, sm, fps = findings["verdict"], findings["summary"], findings["frame"]["fps"]
    factors = []

    def add(fid, lowers, points, text, short=None):
        factors.append({"id": fid, "lowers": lowers, "points": points, "text": text, "short": short})

    if not si["entered"]:
        lo, hi = si["range_ms"]
        add("speed", True, 2, f"Speed was estimated from the video, and that estimate is uncertain (anywhere from "
                              f"{lo:.1f} to {hi:.1f} m/s).", "the speed was estimated from the video")
    elif not si["height_entered"]:
        add("height", True, 1, f"Your height was assumed to be {si['height_cm_used']} cm; speed is compared per leg "
                               "length, so your real height shifts the comparison a little.",
            "your height was not entered")
    else:
        add("speed", False, 0, "Treadmill speed and height were entered.")
    if fps < 50:
        add("fps", True, 1, f"Filmed at {fps:.0f} frames per second; the moment of landing, and the shin and knee "
                            "angles read from it, are less precise than at 60 or more.",
            f"the clip was filmed at {fps:.0f} frames per second")
    else:
        add("fps", False, 0, f"Filmed at {fps:.0f} frames per second.")
    n = sm["steps"]
    if n < STEADY_LANDINGS:
        add("landings", True, 1, f"Only {n} landings were measured; a longer clip gives a steadier median.",
            f"only {n} landings were measured")
    else:
        add("landings", False, 0, f"{n} landings were measured.")
    spread = v.get("level_across_landings") or {}
    if spread and spread.get("q25") != spread.get("q75"):
        add("spread", True, 1, f"Your landings varied: across the middle half of them the signs would read from "
                               f"{_quote(spread['q25'])} to {_quote(spread['q75'])}.", "your landings varied")
    elif spread:
        add("spread", False, 0, "The reading is the same across the middle half of your landings.")
    if any(s.get("speed_outside_reference") for s in v["signs"]):
        add("reference", True, 1, "Your speed is outside the range of the reference runners, so percentiles are "
                                  "approximate.", "your speed is outside the reference range")
    ends = v.get("level_at_speed_ends") or {}
    if si["entered"] and ends and len(set(ends.values())) > 1:
        add("speed_range", True, 1, "The reading changes within the uncertainty of the speed.",
            "the reading changes within the speed uncertainty")
    pts = sum(f["points"] for f in factors)
    level = "high" if pts == 0 else "moderate" if pts <= 2 else "low"
    reasons = [f["short"] for f in sorted(factors, key=lambda f: -f["points"]) if f["lowers"]][:2]
    if level == "high":
        text = "Confidence in this result is high for a single clip."
    else:
        text = f"Confidence in this result is {level}, mainly because {' and '.join(reasons)}."
    limits = [
        "The hip stands in for your centre of mass, which video cannot locate; leaning forward moves the real "
        "centre of mass ahead of the hip.",
        "Body landmarks from phone video have not yet been checked against laboratory motion capture for running, "
        "so all values are approximate.",
        "One clip is a single snapshot of one speed on one day.",
    ]
    for f in factors:
        f.pop("short")
    return {"level": level, "points": pts, "text": text, "factors": factors, "limits": limits}


# ---------------------------------------------------------------- the five parts


def _interpretation(v: dict, items: dict, cad: dict | None, rule: dict, adv_conf: dict) -> str:
    possible, likely = v["possible_percentile"], v["likely_percentile"]
    signs = v["signs"]
    st = {s["id"]: sign_status(s, possible, likely) for s in signs}
    short = {sg["id"]: sg.get("short", sg["label"].lower()) for sg in rule["signs"]}
    level = v["level"]
    out = []
    a, b = signs[0], signs[1] if len(signs) > 1 else None
    if level == "likely":
        out.append(f"Both signs stand out: your {short[a['id']]} and your {short[b['id']]} are each higher than at "
                   f"least {likely}% of reference runners at this speed. Together that is the pattern described as "
                   "overstriding, with the foot reaching out in front of the body at landing.")
    elif level == "possible":
        if v.get("uncapped_level") == "likely":
            why = ("the speed was estimated from the video" if v.get("level_at_speed_ends", {}).get("slow")
                   == v.get("level_at_speed_ends", {}).get("fast") else
                   "at the other end of the plausible speed range they would not")
            out.append(f"Both signs stand out at the best estimate of your speed, but {why}, so this is stated as "
                       "possible rather than likely.")
        else:
            hi = [s for s in signs if st[s["id"]] == "unusual"]
            mid = [s for s in signs if st[s["id"]] == "raised"]
            lo = [s for s in signs if st[s["id"]] not in ("unusual", "raised")]
            if hi and lo:
                out.append(f"Your {short[hi[0]['id']]} stands out, higher than at least {likely}% of reference "
                           f"runners at this speed, but your {short[lo[0]['id']]} is "
                           f"{STATUS_TEXT[st[lo[0]['id']]].split(' (')[0]}. Only one of the two signs stands out, "
                           "so overstriding is possible rather than likely; the signs mean more together than "
                           "alone (Souza 2016).")
            elif hi and mid:
                out.append(f"Your {short[hi[0]['id']]} stands out and your {short[mid[0]['id']]} is somewhat higher "
                           "than most as well, but not by enough to stand out. One clear sign and one borderline "
                           "sign make overstriding possible rather than likely.")
            else:
                out.append(f"Both your {short[a['id']]} and your {short[b['id']]} are somewhat higher than most "
                           "reference runners at this speed, but neither stands out on its own, so overstriding is "
                           "possible rather than likely.")
        out.append("If it is overstriding, laboratory studies link landing further ahead of the body with larger "
                   "braking forces and more work for the knee.")
    if level == "likely":
        out.append("Laboratory studies link landing further ahead of the body with larger braking forces and more "
                   "work for the knee. This describes how you ran in this clip, not what it means for you over time.")
    if level == "not_detected":
        mid = [s for s in signs if st[s["id"]] == "raised"]
        if mid:
            out.append(f"Your {short[mid[0]['id']]} is somewhat higher than most reference runners at this speed, "
                       "but not enough on its own to point to overstriding.")
        else:
            out.append("Neither sign stands out from reference runners at this speed.")
        out.append("This check covers overstriding only; it does not assess the rest of your running form.")
    k = items.get("knee_flex_ic")
    if k:
        val, r = _with_unit(k["median"], k["unit"]), k["reference"]
        typical = f"typical {r['25']:.0f} to {r['75']:.0f}"
        ks = k["status"]
        if ks == "high":
            out.append(f"Your knee was more bent at landing than most reference runners ({val}; {typical}); "
                       "a straighter knee is what usually goes with overstriding.")
        elif ks in ("low", "unusual_low"):
            out.append(f"Your knee was straighter at landing than most reference runners ({val}; {typical}), "
                       "which fits the overstriding pattern.")
        else:
            out.append(f"Your knee bend at landing ({val}) was within the usual range.")
        out.append("Knee bend is shown for information only and is less reliable from video.")
    if cad and cad["placeable"] and level in ("likely", "possible"):
        if cad["status"] == "lower":
            out.append("Your step rate is lower than most reference runners at this speed. At the same speed a "
                       "lower step rate means longer steps, one common route to landing further ahead "
                       "(Lieberman 2015).")
        elif cad["status"] == "higher":
            out.append("Your step rate is already higher than most reference runners at this speed, so a still "
                       "quicker rhythm is not suggested here.")
    return " ".join(out)


def _what_would_change(v: dict, si: dict, cad: dict | None, rule: dict) -> list[str]:
    out = []
    ends = v.get("level_at_speed_ends") or {}
    reach = next((s for s in v["signs"] if s["id"] == "reach_ic"), v["signs"][0])
    short = {sg["id"]: sg.get("short", sg["label"].lower()) for sg in rule["signs"]}[reach["id"]]
    pe = reach.get("percentile_at_speed_ends", {})
    if not si["entered"]:
        lo, hi = si["range_ms"]
        text = (f"Speed was estimated from the video as roughly {lo:.1f} to {hi:.1f} m/s for a runner "
                f"{si['height_cm_used']} cm tall. ")
        if pe:
            a, b = sorted([pe["fast"], pe["slow"]])
            where = (_ordinal(a).replace("around ", "") if round(a) == round(b) or (a >= 95 and b >= 95)
                     else f"between {_ordinal(a).replace('around ', '')} and {_ordinal(b).replace('around ', '')}")
            text += f"Across that range your {short} stays {where}" if where[0] != "b" or where.startswith("below") \
                else f"Across that range your {short} sits {where}"
            text += (f", and the signs would read {_quote(ends.get('slow'))} at the slow end and "
                     f"{_quote(ends.get('fast'))} at the fast end. " if ends else ". ")
        text += "Entering the treadmill speed and your height would compare you with runners at your actual speed"
        text += (", and is needed before the result can be stated as \"likely\"." if "likely" in ends.values()
                 or v.get("uncapped_level") == "likely" else ".")
        out.append(text)
        if cad and not cad["placeable"]:
            out.append("It would also let your step rate be placed among runners at your speed.")
    elif not si["height_entered"]:
        text = (f"Your height was assumed to be {si['height_cm_used']} cm. Entering it would narrow the speed "
                "comparison")
        if ends and len(set(ends.values())) > 1:
            text += (f"; within the current range the reading could be {_quote(ends['slow'])} or "
                     f"{_quote(ends['fast'])}.")
        else:
            text += "; within the current range the result does not change."
        out.append(text)
    return out


def _refilm(findings: dict, rule: dict) -> tuple[str, list[dict]]:
    """Plain explanation and specific re-filming steps for a refused clip, from the gate's metrics."""
    m = findings["quality"]["metrics"]
    view, fps = m.get("view"), m.get("fps") or 0.0
    tracked, legs = m.get("tracked_frames") or 0.0, m.get("valid_leg_frames")
    leg_px, steps, cad = m.get("leg_px"), m.get("steps"), m.get("cadence_spm")
    dur = m.get("duration_s") or 0.0
    cues = {c["id"]: c for c in rule["cues"]}
    explain, steps_out = [], []

    def step(sid, text):
        steps_out.append({"id": sid, "text": text, "evidence_tier": "C", "citations": []})

    if view == "unknown" or tracked == 0:
        explain.append("No runner could be found in this clip.")
        step("refilm_body", "Keep the whole body in frame from head to feet, with good light and nobody passing "
                            "in front of the camera.")
    elif view != "side":
        explain.append("It looks like it was filmed from behind or in front, and where the foot lands relative to "
                       "the hips only shows from the side. A side-view clip of the same run would work.")
        step("refilm_side", "Add a clip filmed from the side: camera level at hip height and square to the "
                            "treadmill, so the hips and the landing foot are both visible. This version of the app "
                            "analyses side views only, so a rear or front view cannot be used for this check yet.")
    if fps and fps < quality.MIN_FPS:
        explain.append("The frame rate is too low to locate each landing.")
        step("refilm_fps", f"Film at {FILMING['good_fps']} frames per second or more if your phone allows "
                           f"(at least {FILMING['min_fps']}). If the file is slow motion, enter its real capture "
                           "frame rate.")
    if view == "side" and 0 < tracked < quality.MIN_TRACKED:
        explain.append("The runner could not be tracked through enough of the clip, which usually comes from motion "
                       "blur, low light or part of the body being hidden.")
        step("refilm_body", "Keep the whole body in frame from head to feet, with good light and nobody passing "
                            "in front of the camera. Fast running blurs in dim light; more light or a higher frame "
                            "rate helps.")
    elif view == "side" and legs is not None and legs < quality.MIN_VALID_LEG:
        explain.append("The legs could not be measured through enough of the clip.")
        step("refilm_legs", "Make sure both legs stay visible, not hidden by a handrail, the treadmill console or "
                            "the edge of the frame.")
    if leg_px is not None and leg_px < quality.MIN_LEG_PX:
        explain.append("The runner is too small in the frame to measure reliably.")
        step("refilm_closer", "Move the camera closer, or film at a higher resolution, so the runner fills more of "
                              "the frame.")
    if cad is not None and not quality.CADENCE_RANGE[0] <= cad <= quality.CADENCE_RANGE[1]:
        explain.append("The step rate came out outside the range for running, which usually means a slow-motion "
                       "file is being read at the wrong frame rate.")
        step("refilm_slowmo", "If this is a slow-motion clip, enter its real capture frame rate so time is measured "
                              "correctly.")
    if view == "side" and (steps is None or steps < quality.MIN_STEPS) and not steps_out:
        explain.append("Too few landings were found to judge from.")
    if view == "side" and dur < FILMING["min_seconds"] and (steps is None or steps < quality.MIN_STEPS):
        step("refilm_longer", f"Film for {FILMING['min_seconds']} seconds or more at a steady speed.")
    if not explain:
        explain.append("The clip did not pass the quality check described below.")
    step("refilm", cues["refilm"]["text"])
    seen, uniq = set(), []
    for s in steps_out:
        if s["id"] not in seen:
            seen.add(s["id"])
            uniq.append(s)
    return " ".join(dict.fromkeys(explain)), uniq


def advice(findings: dict, rule: dict) -> dict:
    """Observation, evidence, interpretation, recommendation and confidence for the overstride finding.

    Deterministic: every number is copied from the findings, so the parts can be shown as they are
    and are also the only facts a language model may rephrase."""
    v = findings["verdict"]
    level = v["level"]
    base = {"version": 1, "rule": rule["id"], "level": level, "headline": LEVEL_TEXT[level],
            "scope": "This check looks at overstriding only. It does not assess the rest of your running form.",
            "disclaimer": NOT_MEDICAL, "filming": dict(FILMING)}
    if level == "inconclusive":
        expl, steps = _refilm(findings, rule)
        base.update(observation=expl, evidence=[], interpretation="No judgement about overstriding was made from "
                    "this clip.", recommendation=steps, what_would_change=[],
                    confidence={"level": None, "text": "Not applicable: the clip was not judged.", "factors": [],
                                "limits": []})
        return base

    possible, likely = v["possible_percentile"], v["likely_percentile"]
    sm, sp = findings["summary"], findings["speed"]
    si = _speed_info(sp)
    leg_m = sp.get("leg_m") or 0.49 * si["height_cm_used"] / 100.0
    sign_meta = {sg["id"]: sg for sg in rule["signs"] + rule.get("supporting", [])}
    evidence, items = [], {}
    for role, group in (("sign", v["signs"]), ("information", v.get("supporting", []))):
        for s in group:
            stt = sign_status(s, possible, likely)
            nd = 2 if s["unit"] == "leg lengths" else 0
            r = s["reference"]
            e = {"id": s["id"], "role": role, "label": s["label"], "unit": s["unit"],
                 "value": round(s["median"], nd), "spread": [round(s["q25"], nd), round(s["q75"], nd)],
                 "n": s["n"], "percentile": round(s["percentile"]),
                 "percentile_text": _ordinal(s["percentile"]), "percentile_short": pct_short(s["percentile"]),
                 "reference": {k: round(r[k], nd) for k in ("10", "25", "50", "75", "90")},
                 "status": stt, "used_in_verdict": role == "sign",
                 "evidence_tier": s["evidence_tier"], "citations": sign_meta.get(s["id"], {}).get("citations", [])}
            if s["unit"] == "leg lengths":
                e["approx_cm"] = round(s["median"] * leg_m * 100)
            if role == "sign":
                reading = STATUS_TEXT[stt]
            else:
                reading = {"high": "more bent than most reference runners (the opposite of the overstriding pattern)",
                           "low": "straighter than most reference runners", "unusual_low": "straighter than most "
                           "reference runners", "usual": "within the usual range"}[stt]
                reading += "; information only, not used in the verdict"
            e["reading"] = reading
            e["text"] = (f"{s['label']}: {_with_unit(s['median'], s['unit'])} (middle half of landings "
                         f"{_fmt_value(s['q25'], s['unit'])} to {_fmt_value(s['q75'], s['unit'])}); reference runners "
                         f"at this speed {_fmt_value(r['25'], s['unit'])} to {_fmt_value(r['75'], s['unit'])} "
                         f"(25th to 75th percentile), so yours is {_ordinal(s['percentile'])}: {reading}.")
            evidence.append(e)
            items[s["id"]] = {**s, "status": stt}
    cad = _cadence_item(findings, rule)
    if cad:
        evidence.append(cad)

    # observation: what was measured, in plain words
    reach, tib = items.get("reach_ic"), items.get("tibia_lr")
    obs = [f"{sm['steps']} landings were measured from the side at {findings['frame']['fps']:.0f} frames per second. "
           f"Speed: {_speed_text(si)} ({si['source']})."]
    if reach:
        cm = round(reach["median"] * leg_m * 100)
        obs.append(f"At landing your foot was a median {reach['median']:.2f} leg lengths ahead of your hips (roughly "
                   f"{cm} cm for a runner {si['height_cm_used']} cm tall).")
    if tib:
        obs.append(f"Just after landing your shin was at {_with_unit(tib['median'], 'degrees')} from vertical "
                   f"({_shin_words(round(tib['median']))}).")
    if cad:
        obs.append(f"Step rate: {cad['value']} steps per minute.")

    conf = _confidence(findings, si)

    # recommendations, with a computed target for the step-rate cue
    recs = []
    for c in rule["cues"]:
        if level not in c["when"]:
            continue
        rec = {"id": c["id"], "text": c["text"], "evidence_tier": c["evidence_tier"], "citations": c["citations"]}
        if c["id"] == "cadence_up" and cad:
            skip = c.get("skip_above_percentile")
            if skip is not None and cad["placeable"] and cad["percentile_range"][0] >= skip:
                continue
            p_lo, p_hi = c.get("target_pct", [5, 10])
            c_now = sm["cadence_spm"]
            lo, hi = round(c_now * (1 + p_lo / 100)), round(c_now * (1 + p_hi / 100))
            rec["target"] = {"measured_spm": cad["value"], "low_spm": lo, "high_spm": hi, "pct": [p_lo, p_hi]}
            rec["target_text"] = (f"For you that means about {lo} to {hi} steps per minute at the same speed, up "
                                  f"from {cad['value']} in this clip.")
        recs.append(rec)

    base.update(
        observation=" ".join(obs),
        evidence=evidence,
        interpretation=_interpretation(v, items, cad, rule, conf),
        recommendation=recs,
        confidence=conf,
        what_would_change=_what_would_change(v, si, cad, rule),
        speed=si,
        counts={"signs": len(v["signs"]),
                "signs_standing_out": sum(items[s["id"]]["status"] == "unusual" for s in v["signs"]),
                "landings": sm["steps"]},
        thresholds={"possible": possible, "likely": likely},
    )
    return base


def available_cue_ids(findings: dict, rule: dict) -> list[str]:
    adv = findings.get("advice") or advice(findings, rule)
    ids = [r["id"] for r in adv["recommendation"]]
    known = {c["id"] for c in rule["cues"]}
    return [i for i in ids if i in known]


# ---------------------------------------------------------------- template


def template(findings: dict, rule: dict) -> dict:
    v = findings["verdict"]
    level = v["level"]
    adv = findings.get("advice") or advice(findings, rule)
    cue_ids = available_cue_ids({**findings, "advice": adv}, rule)
    if level == "inconclusive":
        return {"summary": adv["observation"], "cue_ids": cue_ids, "source": "template",
                "trace": auto_trace(adv["observation"], {**findings, "advice": adv}, rule)}
    possible, likely = v["possible_percentile"], v["likely_percentile"]
    st = {s["id"]: sign_status(s, possible, likely) for s in v["signs"]}
    phrases = [_sign_phrase(s, st[s["id"]]) for s in v["signs"]]
    joined = phrases[0] if len(phrases) == 1 else ", and ".join(phrases[:-1]) + ", and " + phrases[-1]
    if level == "likely":
        first = "Both signs stand out: " + joined + "."
        rest = []
    elif level == "possible":
        n_out = sum(x == "unusual" for x in st.values())
        if n_out == 1 and len(phrases) == 2 and any(x not in ("unusual", "raised") for x in st.values()):
            joined = phrases[0] + ", but " + phrases[1]
        first = joined[0].upper() + joined[1:] + "."
        rest = ["Only one of the two signs stands out, so this is possible rather than likely." if n_out == 1
                else "Neither sign stands out clearly on its own, so this is possible rather than likely."
                if n_out == 0 else "The speed is uncertain, so this is stated as possible rather than likely."]
    else:
        first = "Neither sign stands out: " + joined + "."
        rest = ["This check covers overstriding only."]
    summary = " ".join([first] + rest + [adv["confidence"]["text"]])
    return {"summary": summary, "cue_ids": cue_ids, "source": "template",
            "trace": auto_trace(summary, {**findings, "advice": adv}, rule)}


# ---------------------------------------------------------------- validator

_UNITS_W = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
            "sixteen seventeen eighteen nineteen").split()
_UNITS = {w: i for i, w in enumerate(_UNITS_W)}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_ORD = {"first": 1, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
        "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
        "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
        "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
        "hundredth": 100}
_NUMWORD = re.compile(r"\b(?:%s)(?:(?:[\s-]+(?:and[\s-]+)?)(?:%s))*\b" % (
    "|".join(list(_UNITS) + list(_TENS) + list(_ORD) + ["hundred", "thousand", "second"]),
    "|".join(list(_UNITS) + list(_TENS) + list(_ORD) + ["hundred", "thousand", "second"])), re.I)


def _words_to_digits(text: str) -> str:
    """'ninety-fifth percentile' -> '95th percentile', 'five to ten percent' -> '5 to 10 percent'."""
    def conv(m):
        words = re.split(r"[\s-]+", m.group(0).lower())
        words = [w for w in words if w != "and"]
        if words == ["second"] or (words and words[0] == "second"):
            return m.group(0)                      # "a second", "per second": a unit, not a number
        total, cur, ordinal = 0, 0, False
        for w in words:
            if w in _UNITS:
                cur += _UNITS[w]
            elif w in _TENS:
                cur += _TENS[w]
            elif w == "second":
                cur += 2
                ordinal = True
            elif w in _ORD:
                cur = cur * 100 if w == "hundredth" else cur + _ORD[w]
                ordinal = True
            elif w == "hundred":
                cur = (cur or 1) * 100
            elif w == "thousand":
                total += (cur or 1) * 1000
                cur = 0
        return f"{total + cur}{'th' if ordinal else ''}"
    return _NUMWORD.sub(conv, text)


# ---- spelling: every rule below runs on normalised text, so a variant spelling cannot step round a pattern

# Typographic characters a model may write, read as their plain forms: curly quotes, every dash and minus, the
# ellipsis, no-break and other fixed-width spaces, and the degree, foot and inch look-alikes ("25\u00ba" is 25 degrees,
# as the runner reads it; "30\u2033" is 30 inches). Everything else outside printable ASCII is refused (_unreadable),
# not chased one code point at a time: the rules only read ASCII, and the engine writes it.
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2e3a\u2e3b\ufe58\ufe63\uff0d"
_SPACES = "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2032": "'", "\u201c": '"', "\u201d": '"',
                        "\u2033": '"', "\u2026": "...", "\u00ba": "\u00b0", "\u1d52": "\u00b0", "\u02da": "\u00b0",
                        **{d: "-" for d in _DASHES}, **{s: " " for s in _SPACES}})
_READABLE = re.compile(r"[\x20-\x7e\t\n\r\u00b0]")          # printable ASCII and the degree sign
# the verb's stem in every inflection and spelling: overstride(s), overstriding, overstridden, and the past tense
# overstrode, joined or split ("over-strode", "over strode"), all read as "overstrid..."
_OVER_STRIDE = re.compile(r"\bover(?:\.(?!\s)|[^A-Za-z0-9\s.!?;]|\s){0,3}str[io]d", re.I)


def _plain(text: str) -> str:
    """The explicit mappings above first, so NFKC cannot make a look-alike into a letter ("\u00ba" into "o"), then NFKC
    and the mappings again. Text that passes the allowlist (_unreadable) is ASCII by then, so NFKC changes nothing
    in a reply that is shown; it only keeps the rules' reading of a rejected one close to what was written."""
    return unicodedata.normalize("NFKC", text.translate(_PLAIN)).translate(_PLAIN)


def _normalise(text: str) -> str:
    """The text as the rules read it: plain (see _plain), a hyphen between letters read as a space ("step-rate" is
    "step rate"), and every form of the verb overstride, however spelt ("over-striding", "over striding",
    "overstrode"), read with the stem "overstrid", which every verdict rule keys on."""
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", _plain(text))
    return _OVER_STRIDE.sub("overstrid", text)


def _unreadable(text: str) -> list[str]:
    """Characters outside the allowlist, in the text as written after only the explicit mappings (_PLAIN), never
    after NFKC: format and bidi controls, zero-width characters, lone surrogates, look-alike and fullwidth letters,
    superscript and fullwidth digits, "½". Each would let text the rules read differ from what the runner sees."""
    return sorted({f"U+{ord(ch):04X}" for ch in text.translate(_PLAIN) if not _READABLE.match(ch)})


# unit name -> regex matched right after a number; "strict" units must match a value of that kind
_UNIT_RE = [
    ("percentile", r"(?:st|nd|rd|th)?\s*(?:(?:-|–|to|and)\s*\d+(?:st|nd|rd|th)?\s*)?(?:percentile|centile)"),
    # a percentage used as a ratio ("90% further ahead", "5 to 10 percent above it"): only a fact that states a ratio
    # (the step-rate cue's target) has values of this kind, so a percentile or its mirror cannot pass as one
    ("ratio", r"\s*(?:%|percent\b|per\s+cent\b|pct\b)\s+(?:more|further|farther|longer|higher|larger|greater|bigger|"
              r"less|lower|shorter|smaller|closer|steeper|straighter|wider|faster|slower|extra|above|below)\b"),
    ("percent", r"\s*(?:%|percent\b|per cent\b|pct\b)"),
    ("spm", r"\s*(?:(?:steps?|strides?)\s*(?:per|a|each|/)\s*min|spm\b|per minute|a minute)"),
    ("degrees", r"\s*(?:°|degrees?\b|deg\b)"),
    ("ll_per_s", r"\s*leg[- ]?lengths?\s*(?:per|a|/)\s*s"),
    ("ll", r"\s*leg[- ]?lengths?"),
    ("speed_ms", r"\s*(?:m/s|metres per second|meters per second|m per s)\b"),
    ("kmh", r"\s*(?:km/h|kph|km per hour|kilometres per hour|kilometers per hour)"),
    ("mph", r"\s*(?:mph|miles per hour)"),
    ("cm", r"\s*(?:cm|centimet(?:re|er)s?)\b"),
    ("mm", r"\s*(?:mm|millimet(?:re|er)s?)\b"),
    ("m", r"\s*(?:m|metres?|meters?)\b"),
    ("inch", r"\s*(?:inch(?:es)?|\")|''"),                  # '' and the double prime (read as ") right after it
    ("feet", r"\s*(?:ft|feet)\b|'(?![\w'])"),              # a prime or apostrophe right after it, not "1990's"
    ("kg", r"\s*(?:kg|kilo)"),
    ("fps", r"\s*(?:fps|frames?)\b"),
    ("landings", r"\s*(?:landings?|footfalls?|foot ?strikes?|steps?)\b"),
    ("ms", r"\s*(?:ms|milliseconds?)\b"),
    ("seconds", r"\s*(?:s|secs?|seconds?)\b"),
    ("pixels", r"\s*(?:px|pixels?)\b"),
    ("years", r"\s*(?:years?|yrs?)\b"),
    ("signs", r"\s*(?:(?:out\s+)?of\s+(?:the\s+|these\s+|those\s+)?(?:\d+\s+)?)?(?:[a-z]+\s+)?signs?\b"),
]
# Every recognised unit is strict: a number written with it must match a value of that kind ("0.36 seconds" is not
# a leg-length value, "27 milliseconds" is not a landing count). Only a number with no unit may match any value.
STRICT_UNITS = {name for name, _ in _UNIT_RE}
# Kinds whose values count only when said in that unit: the verdict's "one of the two signs" makes 1 and 2 numbers
# of signs, not numbers a unitless "1 in 2 runners" may use.
COUNT_ONLY = {"signs"}
# unit name -> regex matched right before a number, when none follows it: "a percentile of 5", "a step rate of 168"
_PRE_FILL = r"(?:\s*[:=]|\s+(?:of|was|is|were|at|around|about|near|roughly|approximately|only|just))*\s*$"
_PRE_UNIT = [
    ("percentile", r"\b(?:percentile|centile)(?:\s+(?:rank(?:ing)?|score|value|position))?" + _PRE_FILL),
    ("percent", r"(?:\bpercent(?:age)?|\bper\s+cent)" + _PRE_FILL),
    ("spm", r"\b(?:step\s+rate|cadence|stride\s+rate|steps\s+per\s+minute)" + _PRE_FILL),
    ("degrees", r"\b(?:angle|bend|flexion)" + _PRE_FILL),
]
_BY_RATIO = re.compile(r"\bby\s+(?:(?:about|around|roughly|some|nearly|almost|over|under)\s+)?$", re.I)
# "0.36", "36" and ".36"; not the inner parts of "1.2.3" or a digit glued to a word ("s003")
# with a sign written right before it ("-11", "+11"), but not the second number of a range ("5-10")
_NUM = re.compile(r"(?<![\w.])([+-]?(?:\d*\.\d+|\d+(?:\.\d+)?))")


def _number_text(text: str) -> str:
    """Text as the number reader sees it: number words as digits, and a hyphen joining a number to its unit read as
    a space ("a 25-degree angle", "a 2.46-metre stride"). A range between two numbers ("5-10") is left alone."""
    text = re.sub(r"(?<=\d)-(?=[A-Za-z])", " ", _words_to_digits(text))
    text = re.sub(r"\bplus\s+or\s+minus\s+(?=\d)", "", text, flags=re.I)         # a spread, not a sign
    text = re.sub(r"\b(?:minus|negative)\s+(?=\d)", "-", text, flags=re.I)
    return re.sub(r"\bplus\s+(?=\d)", "+", text, flags=re.I)


def _unread_numbers(text: str) -> list[str]:
    """Words holding a digit that _numbers_with_units does not read, such as "hips.62" or "v2", or a numeric
    character that is not a digit ("½", "²", "Ⅻ").

    A reply may not carry a number the checker cannot check, so these are rejected rather than skipped."""
    text = _number_text(text)
    read: set[int] = set()
    for m in _NUM.finditer(text):
        read.update(range(m.start(1), m.end(1)))
    out = []
    for m in re.finditer(r"\S+", text):
        if any((ch.isdecimal() and m.start() + i not in read) or unicodedata.category(ch) in ("No", "Nl")
               for i, ch in enumerate(m.group(0))):
            out.append(m.group(0))
    return out


def _numbers_with_units(text: str) -> list[tuple[str, str | None]]:
    """[(number as written, unit or None)]. The unit is read after the number ("5 percent"), or, if none follows,
    right before it ("a percentile of 5"). A range shares a unit: "5 to 10 percent", "a percentile of 5 to 10"."""
    text = _number_text(text)
    found = []
    for m in _NUM.finditer(text):
        after = text[m.end():m.end() + 40]
        unit = next((name for name, rx in _UNIT_RE if re.match(rx, after, re.I)), None)
        rng = bool(re.match(r"\s*(?:-|–|to|and|or)\s*(?=\d)", after)) and unit is None
        before = text[max(0, m.start() - 40):m.start()]
        if unit is None:
            unit = next((name for name, rx in _PRE_UNIT if re.search(rx, before, re.I)), None)
        elif unit == "percent" and _BY_RATIO.search(before):    # "further ahead by 50%"
            unit = "ratio"
        found.append([m.group(1), unit, rng])
    for i in range(len(found) - 2, -1, -1):          # a range takes the unit of its second number
        if found[i][2] and found[i + 1][1]:
            found[i][1] = found[i + 1][1]
    for i in range(len(found) - 1):                   # or, unit first, of its first
        if found[i][2] and found[i + 1][1] is None:
            found[i + 1][1] = found[i][1]
    return [(n, u) for n, u, _ in found]


def _walk_numbers(x, out: list):
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for y in x.values():
            _walk_numbers(y, out)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _walk_numbers(y, out)


def _walk_strings(x, out: list):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for y in x.values():
            _walk_strings(y, out)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _walk_strings(y, out)


def grounded_values(findings: dict, rule: dict | None = None) -> dict[str, list[float]]:
    """Numbers a reply may use, by kind. "any" holds everything; strict kinds hold only values of that kind."""
    v = findings.get("verdict") or {}
    adv = findings.get("advice") or (advice(findings, rule) if rule else {})
    sets: dict[str, list[float]] = {k: [] for k in STRICT_UNITS | {"any"}}
    every: list[float] = []
    for part in (v, findings.get("summary"), findings.get("speed"), adv, findings.get("frame"),
                 (findings.get("quality") or {}).get("metrics")):
        _walk_numbers(part, every)
    # numbers quoted inside the engine's own sentences (quality reasons and warnings, verdict notes, definitions)
    texts: list[str] = []
    _walk_strings({"q": [(findings.get("quality") or {}).get("reasons"), (findings.get("quality") or {}).get("warnings")],
                   "v": [v.get("notes"), [s.get("definition") for s in v.get("signs", [])]],
                   "a": adv.get("interpretation")}, texts)          # e.g. citation years in the interpretation
    for t in texts:
        for n, u in _numbers_with_units(t):
            every.append(float(n))
            if u in sets:
                sets[u].append(float(n))
    sets["any"] = every + [1.0, 2.0]               # "one clip", "one of the two signs"
    counts = adv.get("counts") or {}
    sets["signs"] += [1.0, 2.0] + [float(counts[k]) for k in ("signs", "signs_standing_out")
                                   if isinstance(counts.get(k), (int, float))]
    # a number the engine's own sentences give with a unit ("27 landings were measured", "filmed at 60 frames per
    # second") may be restated in that unit
    if adv.get("headline") and v.get("level"):
        for fc in fact_table({**findings, "advice": adv}, rule).values():
            for n, u in _numbers_with_units(fc["about"]):
                if u in sets:
                    sets[u].append(float(n))
    # percentiles and percentages
    pct = [float(p) for p in (10, 25, 50, 75, 90)]
    for s in v.get("signs", []) + v.get("supporting", []):
        vals: list[float] = []
        _walk_numbers([s.get("percentile"), s.get("percentile_range"), s.get("percentile_at_speed_ends"),
                       s.get("percentile_q25_q75")], vals)
        pct += vals
    for e in adv.get("evidence", []):
        _walk_numbers([e.get("percentile"), e.get("percentile_range")], pct)
    _walk_numbers([v.get("possible_percentile"), v.get("likely_percentile")], pct)
    for r in adv.get("recommendation", []):
        _walk_numbers((r.get("target") or {}).get("pct"), pct)
        _walk_numbers((r.get("target") or {}).get("pct"), sets["ratio"])        # "5 to 10 percent above it"
    m = (findings.get("quality") or {}).get("metrics") or {}
    for k in ("tracked_frames", "valid_leg_frames"):
        if isinstance(m.get(k), (int, float)):
            pct.append(100.0 * m[k])
    sets["percentile"] += pct
    # "lower than 77% of runners" is the 23rd percentile said the other way round; as a percentile it is wrong
    sets["percent"] += pct + [100.0 - p for p in pct]
    # by unit of measurement
    for s in v.get("signs", []) + v.get("supporting", []):
        key = {"leg lengths": "ll", "degrees": "degrees"}.get(s.get("unit"))
        if key:
            _walk_numbers([s.get("median"), s.get("q25"), s.get("q75"), s.get("reference"),
                           [d.get("median") for d in (s.get("by_leg") or {}).values()]], sets[key])
    sm = findings.get("summary") or {}
    _walk_numbers([sm.get("cadence_spm"), sm.get("cadence_reference"), (sm.get("cadence_context") or {}).get("reference"),
                   m.get("cadence_spm")], sets["spm"])
    for e in adv.get("evidence", []):
        if e.get("unit") == "steps per minute":
            _walk_numbers([e.get("value"), e.get("reference")], sets["spm"])
        if e.get("approx_cm") is not None:
            sets["cm"].append(float(e["approx_cm"]))
    for r in adv.get("recommendation", []):
        t = r.get("target") or {}
        _walk_numbers([t.get("measured_spm"), t.get("low_spm"), t.get("high_spm")], sets["spm"])
    st = sm.get("stride") or {}
    _walk_numbers([st.get("stride_m"), st.get("step_m"), st.get("range_m")], sets["m"])
    _walk_numbers([st.get("stride_ll"), st.get("step_ll"), st.get("range_ll")], sets["ll"])
    sets["cm"] += [100.0 * x for x in sets["m"]]
    sp, si = findings.get("speed") or {}, adv.get("speed") or {}
    _walk_numbers([sp.get("speed_ms"), si.get("ms"), si.get("range_ms")], sets["speed_ms"])
    _walk_numbers([si.get("kmh"), si.get("range_kmh")], sets["kmh"])
    _walk_numbers([sp.get("ll_per_s"), sp.get("low"), sp.get("high"), si.get("ll_per_s")], sets["ll_per_s"])
    _walk_numbers([sp.get("height_cm"), si.get("height_cm_used")], sets["cm"])
    return sets


def _is_grounded(num: str, values: list[float]) -> bool:
    """num equals some value rounded to the precision it is written with (exact, no trailing-zero games).

    A number written with a sign ("+11", "-11") must match in sign as well; a bare number is a magnitude."""
    sign = num[:1] if num[:1] in "+-" else ""
    body = num[1:] if sign else num
    nd = len(body.split(".")[1]) if "." in body else 0
    x = float(body)
    tol = 0.5 * 10 ** (-nd) + 1e-9
    if sign:
        target = -x if sign == "-" else x
        return any(abs(val - target) < tol for val in values)
    return any(abs(abs(val) - x) < tol for val in values)


def allowed_numbers(findings: dict) -> set[str]:
    """Every number the findings contain, as strings at 0-2 decimals (kept for callers of the old API)."""
    out = set()
    for val in grounded_values(findings)["any"]:
        for nd in (0, 1, 2):
            out.add(f"{abs(val):.{nd}f}")
    return out


def _rx(*words: str) -> re.Pattern:
    return re.compile(r"\b(?:%s)" % "|".join(words), re.I)


# outcome, medical and injury-prevention language, including phrasings without the obvious stems
BANNED = _rx("injur", "diagnos", "fractur", "tendin", "tendon", "syndrome", "patholog", "damag", "arthrit", r"cure\b",
             "cured", "heal", "rehab", "treat", "therap", "physio", "doctor", "clinic", "medic", "hurt", "pain",
             r"ache", "aching", "sore", "strain", "sprain", "prevent", r"risk", r"safe", "unsafe", "harm", "protect",
             r"wear and tear", "shin splint", "plantar", "achilles", "patellofemoral", "ligament", "cartilage",
             "menisc", r"itb\b", r"it band", r"runner'?s knee", r"stress\b", "problem", r"issues?\b", "trouble",
             "sideline", "longevity", "you will", r"will (?:help|reduce|fix|improve|make|keep|stop|lower|cut|ease)",
             r"keeps? you running", "guarantee", "warning sign")
JUDGEMENT = _rx(r"severe", r"extreme", "dangerous", r"serious", "alarming", "terrible", r"bad\b", r"poor\b",
                r"wrong\b", "faulty", "flawed", "abnormal", "excessive", "significant", "worrying", "concerning")
CLEAN_BILL = _rx("perfect", "flawless", r"ideal\b", "excellent", r"great\b", "healthy", r"correct\b", r"proper\b",
                 r"efficient", r"good (?:form|running|technique|news|shape)", r"nothing (?:wrong|to worry)",
                 r"no need to worry", r"(?:you're|you are) (?:fine|all set|good to go)",
                 r"no (?:problems?|issues?|concerns?)\b", r"all good")
CERTAINTY = _rx("definitely", "certainly", "undoubtedly", r"without (?:a )?doubt", "for sure", r"prove[sn]?\b",
                r"confirm(?:s|ed)?\b", "obviously", r"100 ?%", r"no doubt", r"beyond (?:any )?doubt",
                r"never in doubt")
ADVICE = _rx(r"try\b", r"trying\b", "should", r"aim (?:for|to|at)", "focus on", "make sure", "work on", "practi[cs]e",
             r"consider\b", "recommend", r"need to", r"needs to", r"have to", r"has to", r"must\b",
             r"you can (?:improve|fix|reduce|change|work)", "forefoot", "midfoot", r"heel[- ]?strik", r"toe[- ]strik",
             "barefoot", "minimalist", r"shoes?\b", r"trainers\b", "orthotic", "insole", "stretch", "strengthen",
             r"foam[- ]?roll", r"drills?\b", r"exercises?\b", r"glutes?\b", r"core\b", r"warm[- ]?up", r"cool[- ]?down",
             "mileage")
BENEFIT = re.compile(r"\b(?:reduc|lower|less|decreas|cut)\w*\b[^.]{0,40}\b(?:load|impact|stress|force|strain|pressure|"
                     r"shock|braking)", re.I)
CADENCE_FAULT = re.compile(r"\b(?:cadence|step rate|steps per minute|stride rate|spm)\b[^.]{0,50}\b(?:too (?:low|slow|"
                           r"high|fast)|ideal|optimal|correct|right|wrong|target|aim|should|needs?\b|must)|\b(?:low|slow|"
                           r"poor|bad|insufficient|short) (?:cadence|step rate)\b", re.I)
# "half" except in the engine's own "middle half (of landings)"; "a dozen", "a couple of", "a fifth" have the same shape
QUANT_WORDS = re.compile(r"\b(?:twice|double[sd]?|triple[sd]?|quarters?|(?<!middle )half|halves|halved?|"
                         r"(?:a|one|two) thirds?|a\s+(?:dozen|couple|fifth|tenth))\b|"
                         r"(?<![\w.])(?:\d*\.?\d+|one|two|three|four|five|six|seven|eight|nine|ten)[\s-]*"
                         r"(?:times\b|fold\b|x\b|×)", re.I)
NEGATION = re.compile(r"\b(?:no|not|none|nothing|nobody|nowhere|neither|nor|never|without|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
                      r"can't|cannot|couldn't)\b", re.I)
SOFT_NEG = re.compile(r"\b(?:not|isn't|doesn't|don't) (?:necessarily|certain|sure|definite|clear)", re.I)
# A negation clears "overstriding" only where it governs the word: directly before it ("no overstriding", "no clear
# sign of overstriding", "did not detect overstriding") or as the predicate right after it ("overstriding was not
# detected"). A negation elsewhere in the sentence ("No doubt, ...", "While no single sign stood out, ...") does not.
#
# The same statements may refer back to the verdict instead of naming it ("it was not detected", "no signs of it were
# found") or count the signs ("neither sign was detected", "no clear signs were found"). These forms are the
# allowlist: on a "not detected" clip, a sentence about the verdict may claim nothing outside them.
_GOV_ADJ = r"(?:(?:clear|obvious|definite|strong|real|visible|single|consistent|marked|any)\s+)?"
_GOV_OF = r"(?:(?:signs?|evidence|indications?|hints?|traces?)\s+(?:of|for)\s+)"
# not "found to be within the usual range" or "seen as usual": that introduces a direction phrase, read by that check
_GOV_FOUND = (r"(?:detected|found|seen|present|observed|identified|shown|evident|visible|indicated)"
              r"(?!\s+(?:to\s+(?:be|stand|sit|lie|fall)|as)\b)")
_GOV_IT = r"(?:it|this|that|them)\b"                                # the verdict, referred back to
_GOV_BE = r"(?:was|were|is|are|has\s+been|have\s+been|had\s+been)"
_GOV_BE_NOT = (r"(?:" + _GOV_BE + r"\s+(?:not|never)|wasn't|weren't|isn't|aren't|hasn't\s+been|haven't\s+been)\s+"
               r"(?:clearly\s+|yet\s+)?" + _GOV_FOUND + r"\b")
_GOV_SUBJ = r"(?:it|this|they|overstrid\w*|(?:the\s+)?signs?(?:\s+of\s+(?:it|this|that|overstrid\w*))?)"
# A negation quantifier and the subject it governs, whatever that subject is called: "no sign", "neither of your
# signs", "none of your foot and shin measurements", "not one of your landings", "none of it". One definition, used
# by the verdict's governing statements (NEG_GOVERNS) and the direction check (_DIR_NEG_SUBJECT).
_NEG_Q = r"(?:none|no|neither|not\s+one|not\s+a\s+single|not\s+any|zero)"
_SUBJ_HEAD = r"(?:signs?|measurements?|landings?|steps?|strides?|values?|readings?|results?|numbers?|it|them|these|those)"
NEG_SUBJECT = (r"\b" + _NEG_Q + r"(?:\s+of)?(?:\s+(?:the|your|these|those|its|my|their|two|both|2))*"
               r"(?:\s+[a-z']+){0,4}?\s+" + _SUBJ_HEAD + r"\b(?:\s+of\s+(?:overstrid\w*|it|this|that))?")
_GOV_COUNT0 = NEG_SUBJECT                                         # "neither sign", "none of your landings", ...
# "...showed (that you were) (signs of) overstriding / it"
_GOV_THAT = r"(?:that\s+(?:you|the\s+runner|they)\s+(?:were\s+|are\s+|was\s+|had\s+|have\s+)?)?"
NEG_GOVERNS = re.compile(
    r"(?:\b(?:found|finds|detected|detects|saw|sees|shows?|showed|there\s+(?:is|was|are|were))\s+)?"
    r"\b(?:no|without|nor)\s+" + _GOV_ADJ + _GOV_OF + r"?overstrid\w*"
    r"(?:\s+(?:was|were|is|has\s+been)\s+" + _GOV_FOUND + r"\b)?"
    r"|(?:\b(?:found|finds|detected|detects|saw|sees|shows?|showed|there\s+(?:is|was|are|were))\s+)?"
    r"\b(?:no|without|nor)\s+" + _GOV_ADJ + _GOV_OF + _GOV_IT +
    r"(?:\s+(?:was|were|is|are|has\s+been|have\s+been)\s+" + _GOV_FOUND + r"\b)?"
    r"|\bnot\s+(?:a|any)\s+" + _GOV_ADJ + _GOV_OF + r"(?:overstrid\w*|" + _GOV_IT + r")"
    # "none of the signs of overstriding", "neither of the signs of it": "no signs of overstriding", quantified
    r"|\b(?:none|neither|not\s+one|not\s+any)\s+of\s+(?:the|your|these|those)\s+(?:two\s+|2\s+)?(?:[a-z]+\s+)?"
    r"(?:signs?|indications?|hints?|traces?)\s+(?:of|for)\s+(?:overstrid\w*|" + _GOV_IT + r")"
    r"|\bnot\s+overstrid\w*"
    r"|\boverstrid\w*\s+" + _GOV_BE_NOT +
    r"|\b(?:it|this|they)\s+" + _GOV_BE_NOT +                      # "it was not detected"
    r"|\b" + _GOV_OF + r"(?:overstrid\w*|" + _GOV_IT + r")\s+" + _GOV_BE_NOT +    # "signs of it were not found"
    r"|" + _GOV_COUNT0 + r"\s+(?:" + _GOV_BE + r"\s+)?(?:clearly\s+)?"
    r"(?:" + _GOV_FOUND + r"\b|(?:suggest(?:s|ed)?|indicat(?:es|ed)|shows?|showed|points?\s+to|pointed\s+to|"
    r"reveal(?:s|ed)?)\s+" + _GOV_THAT + r"(?:any\s+)?" + _GOV_ADJ + _GOV_OF + r"?(?:overstrid\w*|" + _GOV_IT + r"))"
    # "neither sign was detected", "no sign showed that you overstrode", "none of your landings showed signs of it"
    r"|\b(?:does|do|did)\s*(?:not|n't)\s+(?:clearly\s+)?(?:show|indicate|suggest|detect|find|see|point\s+(?:clearly\s+)?to)"
    r"\s+" + _GOV_THAT + r"(?:any\s+)?" + _GOV_ADJ + _GOV_OF + r"?(?:overstrid\w*|" + _GOV_IT + r")"
    r"|\bnot\s+enough(?:\s+on\s+its\s+own)?\s+to\s+point\s+to\s+overstrid\w*"
    r"|\bnothing(?:\s+in\s+this\s+clip)?\s+points?\s+(?:clearly\s+)?to\s+overstrid\w*"
    r"|\b" + _GOV_SUBJ + r"\s+(?:does|do|did)\s*(?:not|n't)\s+(?:clearly\s+)?(?:show|turn)\s+up\b"   # "it did not show up"
    r"|\b" + _GOV_SUBJ + r"\s+(?:(?:was|were|is|are)\s+(?:clearly\s+)?(?:absent|missing|not\s+there)|"
    r"(?:wasn't|weren't|isn't|aren't)\s+there)\b"
    r"|\bnot\s+(?:been\s+)?detected\b|\bundetected\b", re.I)
# On a refused clip, the mention must sit inside the could-not-be-judged statement itself.
_JUDGED = r"(?:judged?|assess(?:ed)?|check(?:ed)?|tell|told|determined?|measured?)"
CANT_JUDGE_GOVERNS = re.compile(
    r"\b(?:could\s+not|couldn't|cannot|can't|was\s+not|wasn't|(?:it\s+)?(?:was\s+)?not\s+possible\s+to|"
    r"wasn't\s+possible\s+to|unable\s+to|not\s+able\s+to)\s+(?:be\s+)?" + _JUDGED +
    r"(?:\s+(?:for|on|about|whether|if)(?:\s+(?:you|the\s+runner|there\s+(?:is|was)|this\s+clip\s+shows?)"
    r"(?:\s+(?:are|were|is|was))?)?)?\s+(?:any\s+)?overstrid\w*"
    r"|\bno\s+(?:judge?ment|verdict|assessment|call)\s+(?:about|on|of|for)\s+overstrid\w*"
    r"|\boverstrid\w*\s+(?:could\s+not|couldn't|cannot|can't)\s+be\s+" + _JUDGED + r"\b", re.I)
# With nothing found (or judged), no claim of it may sit elsewhere in the sentence: "No overstriding was detected,
# though it may be present", "This check covers overstriding only, and it found it", "It is not true that ..."
_CLAIM_VERB = (r"(?:shows?|showed|shown|suggest\w*|indicat\w*|points?\s+to|pointed\s+to|hints?\s+at|hinted\s+at|"
               r"reveal\w*|confirm\w*|demonstrat\w*|proves?|proved|proven|reflects?|reflected)")
CLAIM_LEFT = re.compile(r"\b(?:may|might|could|possibl\w*|perhaps|maybe|likely|probabl\w*|suggest\w*|hint\w*|"
                        r"appear\w*|seems?|seemed|found|detected|present|evident|visible|" + _CLAIM_VERB[3:-1] +
                        r"|(?:signs?|evidence|indications?|traces?)\s+of)\b", re.I)
# A claim about the verdict that refers back to it rather than naming it: "your foot landing suggests it", "signs of
# it", "it is there". Such a sentence is about the verdict whatever it cites.
PRONOUN_CLAIM = re.compile(r"\b" + _CLAIM_VERB + r"\s+(?:that\s+)?(?:it|this|them)\b"
                           r"|\b(?:signs?|evidence|indications?|hints?|traces?)\s+of\s+(?:it|this|that|them)\b"
                           r"|\b(?:it|this)\s+(?:is|was)\s+(?:\w+\s+)?(?:there|present|happening)\b"
                           r"|\b(?:consistent\s+with|in\s+line\s+with|fits?|match(?:es)?|typical\s+of)\s+"
                           r"(?:it|this|that|the\s+pattern)\b", re.I)
# On a judged clip, a statement that it was not judged: "this clip could not be judged", "the result is inconclusive"
# Its subject must be the clip, the verdict or overstriding ("this clip could not be judged", "it was not possible to
# judge this clip"): "your exact speed could not be determined" is about the speed. "It" / "this" count as the clip
# only in a sentence that cites the verdict (NOT_JUDGED_IT).
_JUDGE_SUBJ = (r"(?:this\s+clip|the\s+clip|this\s+video|the\s+video|the\s+result|the\s+verdict|your\s+running|"
               r"overstrid\w*)")
_CANT_BE_JUDGED = (r"\s+(?:could\s+not|couldn't|cannot|can't|was\s+not|wasn't|is\s+not|isn't)\s+(?:be\s+)?"
                   r"(?:judged?|assess(?:ed)?|determined?)\b")
NOT_JUDGED = re.compile(r"\b" + _JUDGE_SUBJ + _CANT_BE_JUDGED +
                        r"|\b(?:not\s+possible|unable|not\s+able|impossible)\s+to\s+(?:judge|assess|determine|tell)\s+"
                        r"(?:" + _JUDGE_SUBJ + r"|it\b|whether|if)"
                        r"|\bno\s+(?:judge?ment|verdict|assessment|call)\s+(?:(?:about|on|of|for)\s+(?:overstrid\w*|"
                        r"it\b|this\s+clip|the\s+clip)|(?:was|could\s+be)\s+(?:made|reached|given))"
                        r"|\binconclusive\b|\b" + _JUDGE_SUBJ + r"\s+(?:was|is)\s+not\s+judged\b", re.I)
NOT_JUDGED_IT = re.compile(r"\b(?:it|this|that)" + _CANT_BE_JUDGED + r"|\b(?:it|this)\s+(?:was|is)\s+not\s+judged\b",
                           re.I)
REVERSAL = re.compile(r"(?:\bnot|n't|\bnever)\s+(?:true|the\s+case|correct|accurate|right)\b|\buntrue\b|\bfalse\b",
                      re.I)

# ---- the verdict's own words, checked in every sentence whatever else it says
LEVEL_WORD = re.compile(r"\b(?:likely|unlikely|probabl\w*|improbabl\w*|possibl\w*)\b")
# a hedge whose subject could be the verdict ("it may", "there might", "this could"); "could not" is inability
HEDGE_SUBJECT = re.compile(r"\b(?:it|this|that|there|which|they|you|verdict|result|finding|pattern|outcome|overstrid\w*)"
                           r"\b(?:\s+[\w']+){0,2}?\s+(?:may|might|could(?!\s+not\b))\b|\b(?:perhaps|maybe)\b")
# "could not be judged", "it was not possible to judge": inability, which a refused clip may state
INABILITY = re.compile(r"\b(?:could\s+not|couldn't|cannot|can't|was\s+not|wasn't|is\s+not|isn't|(?:was\s+|is\s+)?not\s+"
                       r"possible\s+to|not\s+able\s+to|unable\s+to)\s+(?:be\s+)?(?:judged?|assess(?:ed)?|checked?|told|tell|"
                       r"determined?|measured?|tracked|used)\b")
# The engine's own hypotheticals name a level in quotes: 'the signs would read "possible" at the slow end and "not
# detected" at the fast end', 'across the middle half of them the signs would read from "possible" to "likely"',
# 'needed before the result can be stated as "likely"', 'within the current range the reading could be "possible" or
# "not detected"'. A hypothetical is set aside from the verdict rules only when its quoted levels are the ones the
# engine computed for this clip (_readings: the level at each end of the speed range, across the middle half of the
# landings, and whether "likely" is reachable). An invented one is read like any other words.
_QL = r'"(likely|possible|not detected)"'
_HYP_ENDS = re.compile(r"\bwould\s+read\s+" + _QL + r"\s+at\s+the\s+(slow|fast)\s+end"
                       r"(?:\s+and\s+" + _QL + r"\s+at\s+the\s+(slow|fast)\s+end)?")
_HYP_SPREAD = re.compile(r"\bwould\s+read\s+from\s+" + _QL + r"\s+to\s+" + _QL)
_HYP_STATED = re.compile(r"\bbefore\s+the\s+result\s+can\s+be\s+stated\s+as\s+" + _QL)
_HYP_EITHER = re.compile(r"\breading\s+could\s+be\s+" + _QL + r"\s+or\s+" + _QL)


def _readings(findings: dict) -> dict:
    """The levels the engine computed that its hypotheticals quote, in their quoted spelling."""
    v = findings.get("verdict") or {}
    ends, spread = v.get("level_at_speed_ends") or {}, v.get("level_across_landings") or {}
    q = lambda x: (x or "").replace("_", " ")
    return {"slow": q(ends.get("slow")), "fast": q(ends.get("fast")), "q25": q(spread.get("q25")),
            "q75": q(spread.get("q75")), "likely": "likely" in ends.values() or v.get("uncapped_level") == "likely"}


def _hypotheticals(s: str, readings: dict | None) -> list[tuple[int, int]]:
    """Spans of the engine's quoted hypotheticals in `s` whose levels are the computed ones."""
    if not readings:
        return []
    out = []
    for m in _HYP_ENDS.finditer(s):
        pairs = [(m.group(1), m.group(2))] + ([(m.group(3), m.group(4))] if m.group(3) else [])
        if all(readings[end] == lv for lv, end in pairs):
            out.append(m.span())
    out += [m.span() for m in _HYP_SPREAD.finditer(s) if (m.group(1), m.group(2)) == (readings["q25"], readings["q75"])]
    out += [m.span() for m in _HYP_STATED.finditer(s) if m.group(1) == "likely" and readings["likely"]]
    out += [m.span() for m in _HYP_EITHER.finditer(s) if {m.group(1), m.group(2)} == {readings["slow"], readings["fast"]}]
    return out


CONTRAST = re.compile(r"\b(?:but|though|although|yet|however|still|nevertheless|nonetheless|except|which)\b")
# "Verdict: overstriding is likely" is not a stated level: what follows "overstriding" is judged by the rules for
# level words and mentions, like any other sentence.
# "Verdict: X", "the verdict for this clip is X", "the verdict is: X", "the verdict here: X", "Result: X"
STATED_VERDICT = re.compile(r"(?:\bverdict\b(?:\s+(?:for|of|on|in)\s+(?:this|the|your)\s+\w+)?"
                            r"(?:\s*\([^()]{0,40}\)|\s*,[^,:;.!?()]{1,40},?)?"     # "verdict (for this clip):", "verdict, in short:"
                            r"(?:\s+(?!(?:is|was|remains|reads|of)\b)[\w']+){0,2}?\s*(?::|=|\b(?:is|was)\b\s*:?|"
                            r"\bremains\b|\breads\b|\bof\b)|\b(?:result|outcome)\s*[:=])"
                            r"\s*[\"']?\s*(?:an?\s+)?(not\s+detected|not_detected|"
                            r"likely|possible|inconclusive|unlikely|probable|certain|definite|clear|positive|negative|"
                            r"none|no|yes|unclear)\b")
VERDICT_WORD = {"likely": "likely", "probable": "likely", "possible": "possible", "not detected": "not_detected",
                "not_detected": "not_detected", "negative": "not_detected", "none": "not_detected", "no": "not_detected",
                "inconclusive": "inconclusive", "unclear": "inconclusive"}
# on a "possible" clip, "likely" only where it is set aside: "possible rather than likely", "possible, not likely"
# "X, if not Y" states Y, the stronger claim: "possible, if not likely" is not "likely" set aside
_LIKELY_SET_ASIDE = re.compile(r"(?:rather\s+than|instead\s+of|short\s+of|less\s+than|but\s+not|than|(?<!\bif\s)not|nor)\s+"
                               r"(?:(?:yet|quite|as|very|so|necessarily)\s+)?$")
# on a "likely" clip, "possible" only where it is set aside: "likely, not just possible", "likely rather than possible"
_POSSIBLE_SET_ASIDE = re.compile(r"(?:\bnot|n't|\brather\s+than|\binstead\s+of|\bmore\s+than|\bbeyond|\bthan|\bnor)\s+"
                                 r"(?:(?:just|merely|only|simply|even|quite)\s+)?$")
_NOT_LIKELY = re.compile(r"\b(?:unlikely|improbabl\w*)\b|\bnot\s+(?:(?:very|so|that|as|particularly|necessarily)\s+)?"
                         r"(?:likely|probabl\w*)\b")


def _verdict_errors(text: str, level: str, about: bool = False, readings: dict | None = None) -> list[str]:
    """Is the verdict worded as computed, in every sentence of `text` (normalised, lower case)?

    `about`: every sentence is about the verdict (trace() passes it for a sentence that cites the verdict fact), so
    a pronoun sentence ("There is some, though.", "Your foot landing suggests it.") is held to the same rules as one
    that names overstriding. A sentence that refers back to the verdict with a claim (PRONOUN_CLAIM) is too."""
    errs = []
    nothing = level in ("not_detected", "inconclusive")
    for s in _sentences(text):
        for m in STATED_VERDICT.finditer(s):
            said = VERDICT_WORD.get(re.sub(r"\s+", " ", m.group(1)), "certain")
            if said != level:
                errs.append(f"summary states the verdict as {m.group(1)} (it is {level})")
        mentions = [m.start() for m in re.finditer("overstrid", s)]
        hypothetical = _mask(s, _hypotheticals(s, readings))
        if nothing:
            # Nothing was found (or judged). Every mention of overstriding must sit inside a statement that says so
            # (or that says what the check covers); no level word or hedge may stand outside one; and a sentence
            # about the verdict may not go on to qualify it ("..., though there is some", "..., which ... shows").
            governs = [CANT_JUDGE_GOVERNS, SCOPE, INABILITY] if level == "inconclusive" else [NEG_GOVERNS, SCOPE,
                                                                                               FOUND_USUAL]
            spans = [m.span() for rx in governs for m in rx.finditer(s)]
            covered = _mask(s, spans)
            rest = "".join(" " if covered[i] or hypothetical[i] else ch for i, ch in enumerate(s))
            on_topic = about or bool(mentions) or bool(TOPIC["verdict"].search(s))
            # a contrast word right before a governing statement introduces it ("..., but not enough to point to
            # overstriding"); anywhere else it qualifies the verdict ("No overstriding was detected, though there is
            # some", "Though there is some, no overstriding was detected")
            starts = {a for a, _ in spans}
            qualifies = any(len(s) - len(s[m.end():].lstrip(" ,")) not in starts for m in CONTRAST.finditer(rest))
            # about the verdict, by name, by citation or by referring back: nothing may be claimed outside the
            # allowlist of governing statements ("signs of it were found", "your foot landing suggests it")
            claims = PRONOUN_CLAIM.search(rest) or ((mentions or about) and CLAIM_LEFT.search(rest))
            bad = (any(not covered[i] for i in mentions)
                   or LEVEL_WORD.search(rest) or HEDGE_SUBJECT.search(rest) or claims
                   or (on_topic and (qualifies or REVERSAL.search(s)))
                   or (level == "inconclusive" and ASSERTS.search(s)))
            if bad:
                errs.append("summary judges overstriding on a clip that could not be judged" if level == "inconclusive"
                            else "summary contradicts the verdict (implies overstriding)")
            continue
        if level == "possible":
            if any(not hypothetical[m.start()] and not _LIKELY_SET_ASIDE.search(s[max(0, m.start() - 40):m.start()])
                   for m in re.finditer(r"\b(?:likely|probabl\w*)\b", s)):
                errs.append("summary overstates the verdict (possible, not likely)")
            if re.search(r"\b(?:unlikely|improbabl\w*)\b", s):
                errs.append("summary contradicts the verdict (possible, not unlikely)")
        if level == "likely" and _NOT_LIKELY.search(s):
            errs.append("summary contradicts the verdict (likely, not unlikely)")
        if level == "likely":
            # one level down: "possible rather than likely", "less than likely", "possibly overstriding"
            if any(not hypothetical[m.start()] and _LIKELY_SET_ASIDE.search(s[max(0, m.start() - 40):m.start()])
                   and not _NOT_LIKELY.search(s[max(0, m.start() - 40):m.end()])
                   for m in re.finditer(r"\b(?:likely|probabl\w*)\b", s)) \
                    or any(not hypothetical[m.start()] and not _POSSIBLE_SET_ASIDE.search(s[max(0, m.start() - 40):m.start()])
                           for m in re.finditer(r"\bpossibl[ey]\b(?!\s+to\b)", s)):
                errs.append("summary understates the verdict (likely, not possible)")
        # A judged clip is not stated as not detected or as not judged, in any words the checker reads as such
        # ("it was not detected", "neither sign was found", "no clear signs were detected", "this clip could not be
        # judged"), outside the engine's quoted hypotheticals.
        if any(not hypothetical[m.start()] for m in NEG_GOVERNS.finditer(s)):
            errs.append("summary contradicts the verdict (says no overstriding)")
        if any(not hypothetical[m.start()] for rx in ((NOT_JUDGED, NOT_JUDGED_IT) if about else (NOT_JUDGED,))
               for m in rx.finditer(s)):
            errs.append(f"summary says the clip could not be judged (it is {level})")
        if not mentions:
            # a claim that refers back to the verdict keeps its strength too: "your foot landing clearly shows it"
            # a verb of finding whose subject or object is the signs is a count, checked as one: "both signs were
            # found", "your running shows both signs"
            claims = [m.start() for m in PRONOUN_CLAIM.finditer(s)] + \
                     ([m.start() for m in _ASSERTED.finditer(s)
                       if not re.search(r"\bsigns?\b(?:\s+[\w']+){0,3}\s+$", s[max(0, m.start() - 40):m.start()])
                       and not re.match(r"\s+(?:[\w']+\s+){0,2}signs?\b(?!\s+of)", s[m.end():m.end() + 30])]
                      if about else [])
            if claims:
                if level == "likely" and not _hedged(s, claims, HEDGE_LIKELY):
                    errs.append("summary states overstriding as certain; the verdict is only likely")
                elif level == "possible" and (ASSERT_LIKELY.search(s) or not _hedged(s, claims, HEDGE_POSSIBLE)):
                    errs.append("summary drops the hedge; the verdict is only possible")
            continue
        neg_m = NEGATION.search(s)
        neg = bool(neg_m) and neg_m.start() < mentions[0]
        soft = SOFT_NEG.search(s)
        if neg and not soft:
            errs.append("summary contradicts the verdict (says no overstriding)")
        elif level == "likely" and not neg and not _hedged(s, mentions, HEDGE_LIKELY):
            errs.append("summary states overstriding as certain; the verdict is only likely")
        elif level == "possible":
            if ASSERT_LIKELY.search(s):                       # even after a soft "not necessarily"
                errs.append("summary overstates the verdict (possible, not likely)")
            elif not neg and not _hedged(s, mentions, HEDGE_POSSIBLE):
                errs.append("summary drops the hedge; the verdict is only possible")
    return errs
# a sentence citing the verdict that asserts something of it: "the signs clearly show it", "it is clearly there"
_ASSERTED = re.compile(r"\b(?:" + _CLAIM_VERB[3:-1] + r"|found|detected|present|evident|visible)\b")
# On a "not detected" clip, a verb of finding whose complement is a direction phrase reports that phrase, which the
# direction check compares with the clip: "both signs were found to be within the usual range", "neither sign was
# found to stand out", "the video shows both signs within the usual range". It is not a claim of overstriding.
FOUND_USUAL = re.compile(r"\b(?:found|seen|shown|shows?|showed|measured|observed)\b(?=(?:\s+[\w']+){0,4}?\s+(?:within|"
                         r"usual|typical|normal|unusual|stands?|stood|standing|below|above|lower|higher|further|closer|"
                         r"outside|beyond)\b)")
# what the check covers, not what it found: "this check covers overstriding only"
SCOPE = re.compile(r"\b(?:check|analysis)\s+(?:only\s+(?:covers|looks\s+(?:at|for)|checks\s+for)\s+overstrid\w*|"
                   r"(?:covers|looks\s+(?:at|for)|checks\s+for|is\s+about)\s+overstrid\w*\s+only)\b", re.I)
ASSERTS = re.compile(r"\b(?:you(?:'re| are| were)? (?:\w+ )?overstrid|overstriding (?:is|was|seems|looks|appears)"
                     r"(?: to be)? (?:\w+ )?(?:likely|probable|possible|present|clear|visible|evident|happening|"
                     r"detected|there)|signs? of overstriding|you overstride|points? (?:\w+ )?to overstriding)", re.I)
# Hedges, in every inflection. A hedge counts only in the segment of the sentence that makes the claim (_hedged), and
# not where a negation governs it ("not uncertain", "could hardly"). "signs", "point" and "one of the" on their own
# hedge nothing; "signs of", "points to" do.
_MODAL = r"may|might|could(?!\s+(?:not|hardly|scarcely|n't)\b)|perhaps|maybe|possibl\w*"
HEDGE_LIKELY = re.compile(r"\b(?:likely|likelihood|probabl\w*|pattern|" + _MODAL + r"|suggest\w*|indicat\w*|seem\w*|"
                          r"appear\w*|look\w*\s+(?:like|to|as)|point(?:s|ed|ing)?\s+to|signs?\s+of|consistent\s+with|"
                          r"in\s+line\s+with)\b", re.I)
HEDGE_POSSIBLE = re.compile(r"\b(?:" + _MODAL + r"|uncertain\w*|unclear|mixed|some\s+signs?\s+of|"
                            r"not\s+(?:certain|clear|sure|definite))\b", re.I)
_HEDGE_NEGATED = re.compile(r"(?:\bnot|n't|\bno|\bnever|\bhardly|\bscarcely)\s+(?:[\w']+\s+)?$", re.I)
# where a sentence breaks into segments: its clauses, and commas and brackets within them
_SEGMENT_BREAK = re.compile(r",?\s+(?:(?<!\banything\s)(?<!\bnothing\s)(?<!\ball\s)but|while|whereas|although|"
                            r"though|yet)\s+|;|:\s+|,\s+(?:and|so)\s+|[,()]")


def _hedged(s: str, positions: list[int], hedge: re.Pattern) -> bool:
    """Is each claim (at `positions` in `s`) hedged in its own segment of the sentence? A short aside that is only a
    hedge (", perhaps,", ", in all likelihood,") hedges the whole sentence."""
    cuts = [0] + [x for m in _SEGMENT_BREAK.finditer(s) for x in m.span()] + [len(s)]
    segments = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts) - 1, 2)]

    def hedges(a, b):
        return [m for m in hedge.finditer(s, a, b)
                if not (_HEDGE_NEGATED.search(s[max(a, m.start() - 25):m.start()]) and not m.group(0).startswith("not"))]

    aside = any(hedges(a, b) and len(s[a:b].split()) <= 3 for a, b in segments)
    return all(aside or any(a <= p < b and hedges(a, b) for a, b in segments) for p in positions)
ASSERT_LIKELY = re.compile(r"\b(?:is|are|was|looks|seems)\s+(?:very |quite |most |highly )?likely\b|\bprobabl", re.I)
OVERCONFIDENT = re.compile(r"\b(?:high|strong|good|great|full|complete) (?:confidence|certainty)\b|\bvery (?:confident|"
                           r"sure|reliable|accurate|precise)\b|\bhighly (?:reliable|accurate|precise)\b|\b(?:reliable|"
                           r"accurate|precise|robust) (?:result|measurement|reading|finding)s?\b|\bconfident\b", re.I)
LOW_ACK = re.compile(r"\b(?:low confidence|uncertain\w*|tentative|rough|approximate\w*|estimated|caution\w*|not (?:very )?"
                     r"sure|less sure|limited)\b", re.I)
# A confidence level is read wherever it is put. In a sentence that names confidence (TOPIC["confidence"]), every
# level word counts, wherever it stands: "high confidence", "Confidence: high", 'Confidence: "high"', "confidence in
# this result, for a single clip, is high", "in terms of confidence, this result rates high". A level word set aside
# by a negation ("not high", "moderate rather than high", "higher than moderate") is not stated; set aside, the
# computed level is denied.
# a level in any form: "high", "highest", "on the higher side", "strong" (high), "weak" (low), "medium" (moderate)
_LEVEL_WORD = re.compile(r"\b(?:(low|moderate|medium|high|strong|weak)(?:est)?|on\s+the\s+(high|low)(?:er)?\s+side)\b",
                         re.I)
_LEVEL_OF = {"low": "low", "weak": "low", "moderate": "moderate", "medium": "moderate", "high": "high", "strong": "high"}
_LEVEL_SET_ASIDE = re.compile(r"(?:(?<!\bif\s)\bnot|n't|\bnever|\bnor|\bneither|\brather\s+than|\binstead\s+of|\bthan)\s+"
                              r"(?:(?:very|so|that|as|particularly|quite|too|especially|exactly)\s+)?$", re.I)


def _stated_confidence(text: str) -> tuple[list[str], list[str]]:
    """(levels stated, levels set aside), from every sentence of `text` that names confidence."""
    said, denied = [], []
    for s in _sentences(text):
        if not TOPIC["confidence"].search(s):
            continue
        for m in _LEVEL_WORD.finditer(s):
            w = _LEVEL_OF[(m.group(1) or m.group(2)).lower()]
            (denied if _LEVEL_SET_ASIDE.search(s[max(0, m.start() - 30):m.start()]) else said).append(w)
    return said, denied
SIGN_WORDS = {"reach_ic": re.compile(r"\b(?:foot|feet|reach\w*|ahead|in front)\b", re.I),
              "tibia_lr": re.compile(r"\b(?:shin|tibia|lower leg)\b", re.I)}
# Direction phrases by claim. "outside / above / beyond the usual range", "higher than usual" and "far from typical"
# are read whole, as raised, before "usual" is read on its own; the engine's own phrases (DIRECTION_WORDS) first.
_NORM = r"(?:the\s+)?(?:usual|typical|normal|average)\b"
RAISED = re.compile(r"\b(?:unusual\w*|atypical\w*|stands? out|stood out|standing out|higher than most|further ahead|"
                    r"farther ahead|more extended|well above|above most|larger than most|more than most|"
                    r"too (?:far|much|long)|(?:well|far) ahead)\b"
                    r"|\b(?:outside|above|beyond|out\s+of)\s+(?:of\s+)?" + _NORM +
                    r"|\b(?:higher|more|greater|larger|bigger|further|farther)\s+than\s+(?:is\s+)?" + _NORM +
                    r"|\b(?:far|different)\s+from\s+" + _NORM + r"|\banything\s+but\s+" + _NORM, re.I)
LOW = re.compile(r"\b(?:lower|smaller|shorter|less)\s+than\s+(?:most\b|(?:is\s+)?" + _NORM + r")"
                 r"|\bbelow\s+(?:most\b|" + _NORM + r")|\bless\s+extended\b"
                 r"|\bcloser\s+(?:under|beneath|to\s+(?:your\s+|the\s+)?(?:hips?|body))\b", re.I)
USUAL = re.compile(r"\b(?:usual|typical|normal|within)\b", re.I)
_DIRECTION_RX = ([(re.compile(r"\b" + r"\s+".join(map(re.escape, p.split())) + r"\b"), claim)
                  for claim, p in sorted({(c, p) for c, ps in DIRECTION_WORDS.items() for p in ps.values()},
                                         key=lambda cp: -len(cp[1]))]
                 + [(RAISED, "raised"), (LOW, "low"), (USUAL, "usual")])
# a negation flips a claim: "not typical" is raised, "did not stand out" usual, "not lower than most" not low
_FLIP = {"raised": "usual", "usual": "raised", "low": "not_low"}
# A direction phrase whose own subject is another measurement ("your step rate was lower than most", "your knee bend
# at landing was within the usual range") is not read as a sign's direction. Only the subject right before the
# phrase counts: "your landing distance, like your step rate, was usual" is still about the foot.
_OTHER_BEFORE = re.compile(r"\b(?:knees?|step\s+rate|cadence|strides?|step\s+length)(?:\s+(?:bend|angle|flexion|length))?"
                           r"(?:\s+at\s+landing)?(?:\s*\([^()]{0,40}\))?\s+(?:(?:was|were|is|are|has|had|been|also|"
                           r"clearly|still|already|somewhat|much|well|slightly|just|even|quite)\s+){1,4}$", re.I)
# A short apposition that names the sign a previous clause spoke of: "only one sign stands out: your shin", "..., and
# it is your shin". It takes that clause's claim.
_APPOSITION = re.compile(r"^\s*(?:(?:and\s+)?(?:it|that|this|which)\s+(?:is|was|being)\s+)?(?:your|the)\s+"
                         r"(?:[\w']+\s*){1,6}[.!?]?\s*$")
# a negation that governs the direction phrase right after it: "not typical", "did not stand out", "nothing like a usual"
_DIR_NEG = re.compile(r"(?:\b(?:not|no|nothing|never|hardly|neither|nor|without|fail(?:s|ed|ing)?\s+to)|n't)\s+"
                      r"(?:[\w']+\s+){0,2}$", re.I)
# a negated subject right before the phrase, with only auxiliaries between: "none of your foot and shin measurements
# stand out", "none of it stands out", "not one of your landings was within the usual range"
_DIR_NEG_SUBJECT = re.compile(NEG_SUBJECT + r"\s+(?:(?:was|were|is|are|has|have|had|been|be|did|does|do|clearly|"
                              r"really|actually|ever|even|both|all)\s+){0,3}$", re.I)
# a negated subject that names no sign speaks of them all ("none of the signs", "none of your landings", "none of it")
_ALL_SIGNS_SUBJECT = re.compile(r"\b(?:signs?|measurements?|landings?|steps?|strides?|values?|readings?|results?|"
                                r"numbers?|it|them|these|those)\b")
SIGN_OF_FACT = {"reach": "reach_ic", "shin": "tibia_lr"}
_DIR_WINDOW = 80
# Emphatic forms that affirm the phrase after them: "not only higher than most", "nothing short of unusual",
# "no less unusual", "couldn't be more unusual". Read before _DIR_NEG, which would otherwise flip them.
_AFFIRM = re.compile(r"(?:\bnot\s+(?:only|just|merely|simply)|\bnothing\s+(?:short\s+of|but)|\bno\s+less(?:\s+than)?|"
                     r"(?:\bcould\s+not|couldn't|\bcannot|can't)\s+(?:have\s+)?(?:be|been)\s+(?:any\s+)?more|"
                     r"\bnever\s+more|\bnone\s+other\s+than)\s+(?:[\w']+\s+){0,3}$", re.I)
# "neither X nor Y <phrase>": the phrase is negated for X and for Y
_NEITHER_NOR = re.compile(r"\bneither\b(?:\s+[\w']+){1,6}?\s+nor(?:\s+[\w']+){1,6}?\s+$", re.I)


def _mask(text: str, spans: list[tuple[int, int]]) -> bytearray:
    """1 where some span covers the character. Linear in the text and the total span length."""
    out = bytearray(len(text))
    for a, b in spans:
        out[a:b] = b"\x01" * (b - a)
    return out


def _sign_statuses(findings: dict) -> dict[str, str]:
    v = findings["verdict"]
    if v["level"] == "inconclusive":
        return {}
    return {s["id"]: sign_status(s, v["possible_percentile"], v["likely_percentile"]) for s in v["signs"]}


# A count of signs as the subject of a clause: any quantifier before "sign(s)", with up to an article or possessive,
# "two" and one other word between ("both signs", "both of your signs", "the two signs", "each sign", "2 signs",
# "neither of the two signs", "no clear sign", "only one of your two signs"). Not "no sign of overstriding", which
# is about the verdict. With no quantifier, "the signs" are both signs (_SIGNS).
_COUNT_HEAD = (r"\b(?:only\s+|just\s+)?(both|each|every|all|two|2|neither|none|no|zero|not\s+one|not\s+a\s+single|one|"
               r"1|a\s+single)(?:\s+of)?(?:\s+(?:the|your|these|those|its|my))?(?:\s+(?:two|2))?"
               r"(?:\s+(?!of\b|signs?\b)[a-z]+)?\s+signs?\b")
_SIGN_COUNT = re.compile(_COUNT_HEAD + r"(?!\s+of\b)")
# "both signs of (possible) overstriding stand out": a count too, but only as the subject of the direction phrase
# right after it; "with no clear sign of overstriding, your foot landed within the usual range" is not one
_SIGN_COUNT_OF = re.compile(_COUNT_HEAD + r"\s+of\s+(?:(?:possible|likely|probable|clear)\s+)?(?:overstrid\w*|it|this)\b")
_COUNT_OF = {"both": 2, "each": 2, "every": 2, "all": 2, "two": 2, "2": 2, "neither": 0, "none": 0, "no": 0,
             "zero": 0, "not one": 0, "not a single": 0, "one": 1, "1": 1, "a single": 1}
_SIGNS = re.compile(r"\bsigns\b(?!\s+of\b)")
# With a count of signs as its subject, a verb of finding says how many stand out: "both signs were found", "neither
# sign was detected", "your running shows both signs".
DETECTED = re.compile(r"\b(?:found|detected|present|seen|shown|visible|evident|observed|identified|shows?|showed|"
                      r"appears?|appeared)\b")
# ... only where it is attached to the count: after it, with only auxiliaries and adverbs between ("neither sign was
# clearly detected"), or right before it ("shows both signs"); not the "detected" of "no overstriding was detected"
_AFTER_COUNT = re.compile(r"\s+(?:(?:was|were|is|are|has|have|had|been|be|being|clearly|also|really|actually|not|"
                          r"never|\w+n't)\s+){0,4}")
_BEFORE_COUNT = re.compile(r"\s+(?:(?:clearly|also|really|actually)\s+)?")


def _direction_claims(c: str, count: tuple[int, int] | None = None) -> list[tuple[str, int, int]]:
    """(claim, start, end) of every direction phrase in clause `c`, before any negation, in order of position.

    Phrases are read in the order of _DIRECTION_RX, the engine's own first, and one inside a phrase already read (the
    "usual" of "outside the usual range") is not read again. `count`: the span of a count of signs that is the
    clause's subject; a verb of finding attached to it (DETECTED) claims raised too. Linear in the clause."""
    seen = bytearray(len(c))
    out = []
    for rx, claim in _DIRECTION_RX + ([(DETECTED, "raised")] if count else []):
        for m in rx.finditer(c):
            if rx is DETECTED and (not (_AFTER_COUNT.fullmatch(c, count[1], m.start())
                                        or _BEFORE_COUNT.fullmatch(c, m.end(), count[0]))
                                   # "found to be within the usual range": the phrase after it is the claim
                                   or any(a >= m.end() for _, a, _ in out)):
                continue
            if not any(seen[m.start():m.end()]):
                seen[m.start():m.end()] = b"\x01" * (m.end() - m.start())
                out.append((claim, m.start(), m.end()))
    return sorted(out, key=lambda t: t[1])


def _direction_errors(text: str, status: dict[str, str], cited: list[str] = (), readings: dict | None = None
                      ) -> list[str]:
    """Does the text describe each sign the way the engine computed it?

    Each direction phrase claims "raised", "usual" or "low" (_direction_claims); a negation that governs it ("not
    typical", "did not stand out", "not lower than most", "none of your measurements stand out") flips the claim. The
    claims hold for every sign the clause names, or, with none named, for the signs the sentence cites (`cited`). A
    phrase whose own subject is another measurement ("your step rate was lower than most") is not about a sign. A
    clause whose subject is a count of signs ("both signs stand out", "only one of the two signs stands out") is
    checked as a count against the clip; a count of one, citing one sign, checks that sign too. A short apposition
    ("...: your shin", "..., and it is your shin") takes the previous clause's claim. A negation in the clause that
    governs neither a direction phrase nor the verdict leaves the direction unclear ("It is not true that your foot
    landed within the usual range"), and that is rejected too."""
    errs = []
    n_signs = len(status)
    out_lo = sum(st == "unusual" for st in status.values())          # signs that stand out
    out_hi = out_lo + sum(st == "raised" for st in status.values())  # ... counting borderline ones
    for sent in _sentences(text.lower()):
        # the engine's quoted hypotheticals ('the signs would read "not detected" at the fast end') claim nothing
        hyp = _mask(sent, _hypotheticals(sent, readings))
        sent = "".join(" " if hyp[i] else ch for i, ch in enumerate(sent))
        prev = []
        for c in _clauses(sent):
            q = _SIGN_COUNT.search(c) if status else None
            if status and not q:
                starts = {a for _, a, _ in _direction_claims(c)}
                q = next((m for m in _SIGN_COUNT_OF.finditer(c)
                          if (after := _AFTER_COUNT.match(c, m.end())) and after.end() in starts), None)
            named = [sid for sid, rx in SIGN_WORDS.items() if rx.search(c) and sid in status]
            both = None if named or q or not status else _SIGNS.search(c)            # "the signs stand out"
            cited_signs = [sid for sid in cited if sid in status]
            signs = named or (list(status) if both else [] if q else cited_signs)
            claims, governing = [], [q.span()] if q else []   # (claim after negation, phrase's own word, negated by q)
            if named and not q and prev and _APPOSITION.match(c) and not _direction_claims(c):
                claims = [(cl, cl, False) for cl in prev]    # "...: your shin" takes the previous clause's claim
            for word, a, _ in _direction_claims(c, count=(q or both).span() if q or both else None):
                lo = max(0, a - _DIR_WINDOW)                   # a bounded look back keeps this linear
                before = c[lo:a]
                if _OTHER_BEFORE.search(before):               # its subject is the knee, the step rate or the stride
                    continue
                affirm = _AFFIRM.search(before)
                subj = None if affirm else _DIR_NEG_SUBJECT.search(before)
                neg = None if affirm else (_NEITHER_NOR.search(before) or _DIR_NEG.search(before) or subj)
                for g in (affirm, neg):
                    if g:
                        governing.append((lo + g.start(), a))
                if subj and not named and not q and _ALL_SIGNS_SUBJECT.search(subj.group(0)):
                    signs = list(status)                       # "none of the signs / of it stands out": both
                by_q = bool(neg and q and q.start() <= lo + neg.start() < q.end())
                claims.append((_FLIP[word] if neg else word, word, by_q))
            # what an apposition after this clause names takes: the claim, or for a count of none, its opposite
            prev = ([] if named else [cl for cl, _, _ in claims] if not q else
                    ["raised" if _COUNT_OF[re.sub(r"\s+", " ", q.group(1))] else "usual"])
            if not claims or not (signs or q):
                continue
            governed = _mask(c, governing + [m.span() for m in NEG_GOVERNS.finditer(c)])
            if any(not any(governed[m.start():m.end()]) for m in NEGATION.finditer(c)):
                errs += [f"summary does not say clearly which way the {sid} sign goes" for sid in signs] or \
                        ["summary does not say clearly how many signs stand out"]
            if q:
                k = _COUNT_OF[re.sub(r"\s+", " ", q.group(1))]
                for claim, word, by_q in claims:
                    if claim != word and not by_q:             # "both signs did not stand out": not both, or neither?
                        errs.append("summary does not say clearly how many signs stand out")
                        continue
                    if word == "low":                          # k signs lower than most: at most n - k stand out
                        if out_lo > n_signs - k:
                            errs.append(f"summary says {k} of the {n_signs} signs are lower than most (the engine "
                                        f"found {out_lo} standing out)")
                        continue
                    said_out = k if word == "raised" else n_signs - k
                    if not out_lo <= said_out <= out_hi:
                        errs.append(f"summary says {said_out} of the {n_signs} signs stand out (the engine found "
                                    f"{out_lo})")
                    # "only one sign stands out", citing one sign: that one
                    if k == 1 and word == "raised" and not named and len(cited_signs) == 1 \
                            and status[cited_signs[0]] in ("usual", "low"):
                        errs.append(f"summary says the {cited_signs[0]} sign stands out, but it does not")
            said = {cl for cl, _, _ in claims}
            for sid in signs:
                if "raised" in said and status[sid] in ("usual", "low"):
                    errs.append(f"summary says the {sid} sign stands out, but it does not")
                if "usual" in said and status[sid] == "unusual":
                    errs.append(f"summary says the {sid} sign is usual, but it stands out")
                if "low" in said and status[sid] in ("unusual", "raised"):
                    errs.append(f"summary says the {sid} sign is lower than most, but it is not")
                if "not_low" in said and status[sid] == "low":
                    errs.append(f"summary says the {sid} sign is not lower than most, but it is")
    return errs


# A share of runners is a percentile said the other way: "higher than (at least) N% of reference runners" puts the
# value at or above the Nth percentile, "lower than N%" at or below the (100 - N)th, "in the top N%" at or above the
# (100 - N)th, "in the bottom N%" at or below the Nth. "only", "under" or "at most" before N bound it the other way.
_HIGHER = r"(?:higher|more|further|farther|greater|larger|bigger|steeper|longer|faster|quicker)"
_LOWER = r"(?:lower|less|smaller|shorter|closer|nearer|straighter|slower)"
_PCT = r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per\s+cent\b)"
SHARE = re.compile(r"\b(?:(" + _HIGHER + r")|(" + _LOWER + r"))\b((?:\s+[\w']+){0,6}?)\s+than\s+"
                   r"(?:(only|just|under|fewer\s+than|less\s+than|at\s+most)\s+|(?:at\s+least|over|more\s+than|nearly|"
                   r"almost|about|around|roughly|approximately|some)\s+)?" + _PCT + r"\s+of\b"
                   r"|\bin\s+the\s+(?:(top|highest)|(bottom|lowest))\s+" + _PCT, re.I)
SHARE_SUBJECTS = ("reach", "shin", "knee", "step_rate")       # facts with a percentile among reference runners
_SHARE_NAME = {"reach": "foot ahead of hip", "shin": "shin angle", "knee": "knee bend", "step_rate": "step rate"}


def _percentile_band(values: list) -> tuple[float, float] | None:
    """The interval a measurement's percentile may lie in: its computed values (best estimate, the ends of the speed
    range), widened to 0 or 100 where the engine clips it ("below the 5th", "above the 95th")."""
    xs = []
    _walk_numbers(values, xs)
    if not xs:
        return None
    lo, hi = min(xs), max(xs)
    return (0.0 if lo <= 5 else lo, 100.0 if hi >= 95 else hi)


def share_percentiles(findings: dict) -> dict[str, tuple[float, float]]:
    """Fact id -> the interval its percentile lies in, for the facts a share of runners can describe."""
    out = {}
    signs = {s["id"]: s for s in (findings.get("verdict") or {}).get("signs", [])}
    for e in (findings.get("advice") or {}).get("evidence", []):
        fid = EVIDENCE_FACT.get(e["id"])
        if fid not in SHARE_SUBJECTS:
            continue
        sg = signs.get(e["id"], {})
        band = _percentile_band([e.get("percentile"), e.get("percentile_range"), sg.get("percentile"),
                                 list((sg.get("percentile_at_speed_ends") or {}).values()), sg.get("percentile_range")])
        if band:
            out[fid] = band
    return out


def _share_errors(text: str, pcts: dict[str, tuple[float, float]], cited: list[str] = ()) -> list[str]:
    """Is every share of runners true of the measurement it describes? The measurement is the one its clause names,
    or, with none named, the ones its sentence cites. "more than 95% of runners" (a quantifier, with nothing
    between "more" and "than") is not a share of this kind."""
    errs = []
    for sent in _sentences(text.lower()):
        for c in _clauses(sent):
            for m in SHARE.finditer(c):
                if m.group(1) and m.group(1).lower() in ("more", "less") and not m.group(3):
                    continue
                named = [fid for fid in SHARE_SUBJECTS if fid in pcts and TOPIC[fid].search(c)]
                subjects = named or [fid for fid in cited if fid in pcts]
                if m.group(5) is not None:                         # higher / lower than N% of
                    n, high, upper = float(m.group(5)), bool(m.group(1)), bool(m.group(4))
                    word = f"{(m.group(1) or m.group(2)).lower()} than {m.group(5)}%"
                else:          # in the top N%: at or above the (100 - N)th; in the bottom N%: at or below the Nth
                    n, high, upper = 100.0 - float(m.group(8)), bool(m.group(6)), False
                    word = f"in the {(m.group(6) or m.group(7)).lower()} {m.group(8)}%"
                for fid in subjects:
                    lo, hi = pcts[fid]
                    if high:     # percentile >= n (or, with "only", <= n)
                        ok = lo <= n + 1 if upper else hi >= n - 1
                    else:        # percentile <= 100 - n (or, with "only", >= 100 - n)
                        ok = hi >= 100 - n - 1 if upper else lo <= 100 - n + 1
                    if not ok:
                        where = f"{lo:.0f}th" if round(lo) == round(hi) else f"{lo:.0f}th to {hi:.0f}th"
                        errs.append(f"summary says the {_SHARE_NAME[fid]} is {word} of reference runners, but it is "
                                    f"at the {where} percentile")
    return errs


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def _clauses(sentence: str) -> list[str]:
    # "anything but typical", "nothing but unusual", "all but usual": not a contrast, so not a clause break
    return [c for c in re.split(r",?\s+(?:(?<!\banything\s)(?<!\bnothing\s)(?<!\ball\s)but|while|whereas|although|"
                                r"though|yet)\s+|;|:\s+|,\s+(?:and|so)\s+", sentence) if c.strip()]


def validate(reply: dict, findings: dict, rule: dict) -> list[str]:
    """Reasons to reject a model reply; empty means it may be shown."""
    if not isinstance(reply, dict):
        return ["reply is not a JSON object"]
    summary = reply.get("summary")
    cue_ids = reply.get("cue_ids")
    if not isinstance(summary, str) or not summary.strip():
        return ["no summary"]
    if not isinstance(cue_ids, list):
        return ["cue_ids is not a list"]
    if len(summary) > SUMMARY_MAX_CHARS:                   # before any other work: the template is used anyway
        return ["summary too long"]
    if len(cue_ids) > MAX_CUE_IDS:
        return [f"too many cue ids (more than {MAX_CUE_IDS})"]
    errs = []
    for ch in _unreadable(summary):
        errs.append(f"uses characters the checker cannot read: {ch}")
    summary = _normalise(summary)
    level = findings["verdict"]["level"]
    adv = findings.get("advice") or advice(findings, rule)
    known = {c["id"]: c for c in rule["cues"]}
    available = available_cue_ids({**findings, "advice": adv}, rule)
    if len(set(map(str, cue_ids))) != len(cue_ids):
        errs.append("duplicate cue ids")
    for cid in cue_ids:
        if not isinstance(cid, str):                       # e.g. {"id": "cadence_up"}, a common JSON-mode shape
            errs.append(f"cue id is not a string: {cid!r}"[:80])
        elif cid not in known:
            errs.append(f"unknown cue id: {cid}")
        elif level not in known[cid]["when"]:
            errs.append(f"cue {cid} does not apply to verdict {level}")
        elif cid not in available:
            errs.append(f"cue {cid} does not apply to this clip")
    if available and not cue_ids:
        errs.append("no cue chosen")

    # numbers: written as digits or words, each must match a value of the same kind in the findings
    sets = grounded_values({**findings, "advice": adv}, rule)
    for num, unit in _numbers_with_units(summary):
        pool = sets[unit] if unit in STRICT_UNITS else sets["any"]
        if not _is_grounded(num, pool):
            errs.append(f"number not in findings: {num}" + (f" ({unit})" if unit else ""))
    for word in _unread_numbers(summary):
        errs.append(f"number the checker cannot read: {word}")
    low = summary.lower()
    for m in QUANT_WORDS.finditer(low):
        errs.append(f"unverifiable quantity: {m.group(0)}")
    checked = re.sub(r"not medical advice", "", low)
    for rx, what in ((BANNED, "diagnostic, outcome or health term"), (CERTAINTY, "states certainty"),
                     (CLEAN_BILL, "sounds like a clean bill of health"), (ADVICE, "gives advice beyond the chosen cues"),
                     (BENEFIT, "claims a benefit the findings do not contain"),
                     (CADENCE_FAULT, "treats step rate as a fault or target")):
        for m in rx.finditer(checked):
            errs.append(f"{what}: {m.group(0)}")
    if level != "inconclusive":
        for m in JUDGEMENT.finditer(checked):
            errs.append(f"judgemental wording: {m.group(0)}")

    # the verdict, in the same strength, in every sentence
    readings = _readings(findings)
    errs += _verdict_errors(low, level, readings=readings)

    # what each sign showed, and every share of runners
    errs += _direction_errors(low, _sign_statuses(findings), readings=readings)
    errs += _share_errors(low, share_percentiles({**findings, "advice": adv}))

    # confidence, in the same strength
    conf = (adv.get("confidence") or {}).get("level")
    stated, denied = _stated_confidence(low)
    if conf:
        if conf != "high" and OVERCONFIDENT.search(low):
            errs.append(f"summary overstates confidence (confidence is {conf})")
        for said in stated:
            if said != conf:
                errs.append(f"summary misstates confidence as {said} (it is {conf})")
        if conf in denied:
            errs.append(f"summary denies the confidence level (it is {conf})")
        if conf == "low" and not LOW_ACK.search(low) and "low" not in stated:
            errs.append("summary drops the low-confidence caveat")
    elif stated or denied or OVERCONFIDENT.search(low):
        errs.append("summary states a confidence level, but this clip was not judged")
    return list(dict.fromkeys(errs))


# ---------------------------------------------------------------- traced replies
#
# A model's reply is a list of sentences, each naming the facts it states. A fact is one computed result (a
# measurement with its reference values, the verdict, the confidence) or one of the engine's own sentences
# (a refusal reason, a note). Each sentence may only use numbers that belong to the facts it cites, must name
# the topic of at least one of them, and may not name a measured topic it does not cite. A topic this clip has
# no measurement for (a refused clip) may be named only by restating a cited engine sentence that names it.

STANDARD_PCT = [10.0, 25.0, 50.0, 75.0, 90.0]
EVIDENCE_FACT = {"reach_ic": "reach", "tibia_lr": "shin", "knee_flex_ic": "knee", "cadence": "step_rate"}
TOPIC = {
    "verdict": re.compile(r"overstrid|\bpossible\b|\blikely\b|\bsigns?\b|not detected|inconclusive|"
                          r"(?:could not|cannot|can't|couldn't) be judged", re.I),
    "reach": SIGN_WORDS["reach_ic"],
    "shin": SIGN_WORDS["tibia_lr"],
    "knee": re.compile(r"\bknees?\b", re.I),
    "step_rate": re.compile(r"\b(?:step rate|cadence|steps? (?:per|a|each) minute|spm\b)", re.I),
    "stride": re.compile(r"\b(?:stride|step length)", re.I),
    "speed": re.compile(r"\b(?:speed|pace|treadmill|m/s|km/h)", re.I),
    "confidence": re.compile(r"\b(?:confiden\w*|certain\w*|sure)\b", re.I),
}
TOPIC_NAME = {"verdict": "the verdict", "reach": "foot ahead of hip", "shin": "shin angle", "knee": "knee bend",
              "step_rate": "step rate", "stride": "stride length", "confidence": "confidence"}
STRICT_TOPICS = tuple(TOPIC_NAME)            # naming one of these needs its fact cited; speed is checked by number
_STOP = set("about above after again against along also among another around based because before being below "
            "between could during every further their there these those through under until where which while "
            "would should other others still since shows shown clip clips your yours this that with from have "
            "were been they them than then into only over more most some such very what when will also each just "
            "like much many well both here does done made make less same".split())


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP}


def _fact(about: str, **values) -> dict:
    vals: dict[str, list[float]] = {}
    for unit, xs in values.items():
        out: list[float] = []
        _walk_numbers(xs, out)
        vals[unit] = out
    for n, u in _numbers_with_units(about):
        vals.setdefault(u if u in STRICT_UNITS else "any", []).append(float(n))
    # A number written with no unit may be any value the fact states, but not one derived from it: the mirror of a
    # percentile and a length converted to cm count only in their own unit.
    stated = [x for k, xs in vals.items() if k not in COUNT_ONLY for x in xs]
    if "percentile" in vals:
        # the mirror (100 - p) is a share of runners ("lower than 77% of runners"), never a percentile
        vals["percent"] = vals.get("percent", []) + vals["percentile"] + [100.0 - p for p in vals["percentile"]]
    if "m" in vals:
        vals["cm"] = vals.get("cm", []) + [100.0 * x for x in vals["m"]]
    vals["any"] = stated
    return {"about": " ".join(about.split()), "values": vals}


def fact_table(findings: dict, rule: dict) -> dict[str, dict]:
    """Fact id -> {"about": the engine's sentence for it, "values": {unit kind: numbers}}. Only facts this clip has."""
    v = findings["verdict"]
    adv = findings.get("advice") or advice(findings, rule)
    q = findings.get("quality") or {}
    level = v["level"]
    facts = {"verdict": _fact(f"Verdict: {level}. {adv['headline']}", percentile=[v.get("possible_percentile"),
                                                                                   v.get("likely_percentile")],
                              signs=[1, 2], any=[1])}             # "one of the two signs", "this one clip"
    signs = {s["id"]: s for s in v.get("signs", []) + v.get("supporting", [])}
    for e in adv.get("evidence", []):
        fid = EVIDENCE_FACT.get(e["id"], e["id"])
        if e["role"] == "context":                                   # step rate
            sm = findings.get("summary") or {}
            recs = [r.get("target") or {} for r in adv.get("recommendation", [])]
            facts[fid] = _fact(e["text"], spm=[e.get("value"), e.get("reference"), sm.get("cadence_spm"),
                                               sm.get("cadence_reference"),
                                               (sm.get("cadence_context") or {}).get("reference"),
                                               [[t.get("measured_spm"), t.get("low_spm"), t.get("high_spm")] for t in recs]],
                               percentile=[e.get("percentile"), e.get("percentile_range"),
                                           [t.get("pct") for t in recs], STANDARD_PCT],
                               ratio=[t.get("pct") for t in recs])
            continue
        sg = signs.get(e["id"], {})
        unit = {"leg lengths": "ll", "degrees": "degrees"}.get(e.get("unit"), "any")
        facts[fid] = _fact(e["text"], **{unit: [e.get("value"), e.get("spread"), e.get("reference"), sg.get("median"),
                                                sg.get("q25"), sg.get("q75"), sg.get("reference"),
                                                [d.get("median") for d in (sg.get("by_leg") or {}).values()]],
                                         "percentile": [e.get("percentile"), e.get("percentile_range"),
                                                        sg.get("percentile"), sg.get("percentile_range"),
                                                        sg.get("percentile_at_speed_ends"),
                                                        sg.get("percentile_q25_q75"), STANDARD_PCT],
                                         "cm": [e.get("approx_cm")], "landings": [e.get("n")]})
    sp, si = findings.get("speed"), adv.get("speed") or {}
    if sp:
        facts["speed"] = _fact(f"Speed {_speed_text(si)}" if si else f"Speed {sp['ll_per_s']:.1f} leg lengths per second",
                               speed_ms=[sp.get("speed_ms"), si.get("ms"), si.get("range_ms")],
                               kmh=[si.get("kmh"), si.get("range_kmh")],
                               ll_per_s=[sp.get("ll_per_s"), sp.get("low"), sp.get("high"), si.get("ll_per_s")],
                               cm=[sp.get("height_cm"), si.get("height_cm_used")])
    st = (findings.get("summary") or {}).get("stride")
    if st:
        facts["stride"] = _fact(f"Stride length {st['stride_m']:.2f} m, or {st['stride_ll']:.2f} leg lengths; one "
                                "stride is two steps. Context only, not used in the verdict.",
                                m=[st["stride_m"], st["step_m"], st["range_m"]],
                                ll=[st["stride_ll"], st["step_ll"], st.get("range_ll")])
    conf = adv.get("confidence") or {}
    if conf:
        facts["confidence"] = _fact(" ".join([f"Confidence: {conf.get('level')}.", conf.get("text", "")]
                                             + [x["text"] for x in conf.get("factors", [])]))
    texts = [("observation", [adv.get("observation")]), ("interpretation", [adv.get("interpretation")]),
             ("refused", q.get("reasons") or []), ("note", (v.get("notes") or []) + (q.get("warnings") or [])),
             ("change", adv.get("what_would_change") or [])]
    for name, items in texts:
        items = [t for t in items if isinstance(t, str) and t.strip()]
        for i, t in enumerate(items, 1):
            facts[name if name in ("observation", "interpretation") else f"{name}.{i}"] = _fact(t)
    return facts


def _states(text: str, fid: str, fact: dict) -> bool:
    """Does the sentence say something about this fact: its topic word, or (engine sentences) a word it shares."""
    if fid in TOPIC:
        return bool(TOPIC[fid].search(text))
    return bool(_content(text) & _content(fact["about"]))


def _trace_sentence(n: int, text: str, ids: list[str], facts: dict, status: dict | None = None,
                    level: str | None = None, pcts: dict | None = None, readings: dict | None = None) -> list[str]:
    text = _normalise(text)
    if not ids:
        return [f"sentence {n} cites no facts"]
    errs = []
    unknown = [i for i in ids if i not in facts]
    if unknown:
        errs.append(f"sentence {n} cites unknown fact: {', '.join(unknown)}")
    ids = [i for i in ids if i in facts]
    for num, unit in _numbers_with_units(text):
        key = unit if unit in STRICT_UNITS else "any"
        pool = [x for i in ids for x in facts[i]["values"].get(key, [])]
        if not _is_grounded(num, pool):
            errs.append(f"sentence {n}: number not in the facts it cites: {num}" + (f" ({unit})" if unit else ""))
    for fid in STRICT_TOPICS:
        if not TOPIC[fid].search(text) or fid in ids:
            continue
        if fid in facts:
            errs.append(f"sentence {n} mentions {TOPIC_NAME[fid]} but does not cite {fid}")
        elif not any(TOPIC[fid].search(facts[i]["about"]) for i in ids):
            # no measurement of it (a refused clip): only an engine sentence that names it may be restated
            errs.append(f"sentence {n} mentions {TOPIC_NAME[fid]}, which this clip has no fact for")
    if ids and not any(_states(text, i, facts[i]) for i in ids):
        errs.append(f"sentence {n} does not state any fact it cites ({', '.join(ids)})")
    # a direction phrase with no sign named in its clause speaks of the signs this sentence cites
    errs += _direction_errors(text, status or {}, [SIGN_OF_FACT[i] for i in ids if i in SIGN_OF_FACT], readings)
    errs += _share_errors(text, pcts or {}, ids)
    if level and "verdict" in ids:                    # whatever words it uses, a sentence citing the verdict is about it
        errs += _verdict_errors(text.lower(), level, about=True, readings=readings)
    return errs


def trace(reply, findings: dict, rule: dict) -> list[str]:
    """Reasons to reject a traced reply ({"sentences": [{"text", "facts"}], "cue_ids"}); empty means it may be shown.

    Every check of validate() runs on the joined text as well."""
    if not isinstance(reply, dict):
        return ["reply is not a JSON object"]
    sents = reply.get("sentences")
    if not isinstance(sents, list) or not sents:
        return ["reply has no sentences list"]
    # size first, before any other work: a reply out of proportion is rejected at once
    if len(sents) > MAX_SENTENCES:
        return [f"too many sentences (more than {MAX_SENTENCES})"]
    if any(isinstance(s, dict) and isinstance(s.get("facts"), list) and len(s["facts"]) > MAX_FACTS_PER_SENTENCE
           for s in sents):
        return [f"a sentence cites too many facts (more than {MAX_FACTS_PER_SENTENCE})"]
    if isinstance(reply.get("cue_ids"), list) and len(reply["cue_ids"]) > MAX_CUE_IDS:
        return [f"too many cue ids (more than {MAX_CUE_IDS})"]
    if sum(len(s["text"]) + 1 for s in sents if isinstance(s, dict) and isinstance(s.get("text"), str)) \
            > SUMMARY_MAX_CHARS + 1:
        return ["summary too long"]
    facts = fact_table({**findings, "advice": findings.get("advice") or advice(findings, rule)}, rule)
    status = _sign_statuses(findings)
    pcts = share_percentiles({**findings, "advice": findings.get("advice") or advice(findings, rule)})
    errs, texts = [], []
    for n, s in enumerate(sents, 1):
        if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not s["text"].strip():
            errs.append(f"sentence {n} is empty")
            continue
        if not isinstance(s.get("facts"), list):
            errs.append(f"sentence {n}: facts is not a list")
            continue
        texts.append(s["text"].strip())
        errs += _trace_sentence(n, texts[-1], [str(i) for i in s["facts"]], facts, status, findings["verdict"]["level"],
                                pcts, _readings(findings))
    if texts:
        errs += validate({"summary": " ".join(texts), "cue_ids": reply.get("cue_ids")}, findings, rule)
    return list(dict.fromkeys(errs))


def auto_trace(text: str, findings: dict, rule: dict) -> list[dict]:
    """The engine's own text as traced sentences: each cites every fact it names or takes a number from.

    For text the engine wrote (the template), so it can be shown with its sources; a model must cite its own."""
    facts = fact_table({**findings, "advice": findings.get("advice") or advice(findings, rule)}, rule)
    out = []
    for sent in _sentences(text):
        read = _normalise(sent)                                   # matched as trace() will read it
        ids = [fid for fid, fc in facts.items() if fid in TOPIC and TOPIC[fid].search(read)]
        nums = [(num, unit if unit in STRICT_UNITS else "any") for num, unit in _numbers_with_units(read)]
        for num, key in nums:
            if not _is_grounded(num, [x for i in ids for x in facts[i]["values"].get(key, [])]):
                # a number several facts hold (a reference label such as "25th") goes to the fact that holds the
                # most of the sentence's numbers, so a shin sentence is not credited to the foot
                owners = [fid for fid, fc in facts.items() if _is_grounded(num, fc["values"].get(key, []))]
                if owners:
                    ids.append(max(owners, key=lambda fid: sum(_is_grounded(n, facts[fid]["values"].get(k, []))
                                                               for n, k in nums)))
        if not ids or not any(_states(read, i, facts[i]) for i in ids):
            best = max(facts, key=lambda fid: len(_content(read) & _content(facts[fid]["about"])))
            ids.append(best)
        out.append({"text": sent, "facts": list(dict.fromkeys(ids))})
    return out


# ---------------------------------------------------------------- language model


def _prompt(findings: dict, rule: dict) -> str:
    v = findings["verdict"]
    adv = findings.get("advice") or advice(findings, rule)
    avail = set(available_cue_ids({**findings, "advice": adv}, rule))
    cues = {}
    for r in adv["recommendation"]:
        if r["id"] in avail:
            cues[r["id"]] = r["text"] + (" " + r["target_text"] if r.get("target_text") else "")
    facts = fact_table({**findings, "advice": adv}, rule)
    table = "\n".join(f'"{fid}": {json.dumps(fc["about"])}' for fid, fc in facts.items())
    return (
        "You are writing a short note to a recreational runner about one video of their running.\n"
        f"The verdict is {v['level']!r}. The headline shown above your text is: {adv['headline']!r}\n"
        "Use ONLY the facts listed at the end, by id. Rules:\n"
        "- Write 2-4 plain sentences addressed to 'you'. Do not repeat the headline word for word.\n"
        "- For each sentence, list in \"facts\" the ids of the facts it states. Every number in a sentence must "
        "be copied, as written, from a fact it lists. A sentence that mentions the verdict or overstriding, foot "
        "position, shin angle, knee bend, step rate, stride length or confidence must list that fact.\n"
        "- Keep the verdict's strength: 'likely' means probably, never certainly; 'possible' means may be, not "
        "certain; 'not_detected' means no clear sign, and this check covers overstriding only; 'inconclusive' means "
        "nothing was judged, so only say why the clip could not be used.\n"
        "- Say which sign stands out and which does not, and state the confidence level as given (if it is low, "
        "say so).\n"
        "- Do not add any number, percentage or target that is not in the facts.\n"
        "- Do not give advice; advice is shown from the cue ids you choose.\n"
        "- No medical, injury, pain, risk or health claims, and no claims about what a change would do for the body.\n"
        "- Step rate is context only; never call it too low, too high or wrong.\n"
        "- Choose one or more cue ids from the cues below; do not invent new ones.\n"
        'Reply with JSON only: {"sentences": [{"text": "...", "facts": ["fact id", ...]}, ...], '
        '"cue_ids": ["..."]}\n\n'
        f"Cues:\n{json.dumps(cues, indent=1)}\n\nFacts:\n{table}\n"
    )


def llm_feedback(findings: dict, rule: dict, cfg, timeout: float = 120.0) -> dict:
    """Ask a language model (llm.LLMConfig: local Ollama or a hosted API) for the wording; fall back to the
    template if it cannot be trusted. The reply is shown only if trace() finds nothing wrong: every sentence
    cites its facts, takes its numbers from them, and passes validate()."""
    from . import llm

    if "advice" not in findings:
        findings = {**findings, "advice": advice(findings, rule)}
    fallback = template(findings, rule)
    messages = [{"role": "user", "content": _prompt(findings, rule)}]
    rejected = []
    for _attempt in range(2):
        try:
            content = llm.chat(cfg, messages, timeout=timeout)
            reply = llm.reply_json(content)
        except Exception as e:  # server down, bad JSON, timeout, refused key (never quoted: see describe_error)
            rejected.append([llm.describe_error(cfg, e)])
            break
        try:
            errs = trace(reply, findings, rule)
        except Exception as e:  # a reply shape the checker did not foresee is a rejection, never a crash
            errs = [f"reply could not be checked ({type(e).__name__})"]
        if not errs:
            sents = [{"text": x["text"].strip(), "facts": [str(i) for i in x["facts"]]} for x in reply["sentences"]]
            return {"summary": " ".join(x["text"] for x in sents), "cue_ids": reply["cue_ids"], "trace": sents,
                    "source": cfg.label, "rejected": rejected}
        rejected.append(errs)
        messages += [{"role": "assistant", "content": content[:MAX_REPLY_ECHO]},
                     {"role": "user", "content": "That reply was rejected for: " + "; ".join(errs) +
                      ". Rewrite it using only the facts given. JSON only."}]
    fallback["rejected"] = rejected
    return fallback


def ollama_feedback(findings: dict, rule: dict, model: str, timeout: float = 120.0) -> dict:
    """llm_feedback with a local Ollama model (kept for callers of the original API)."""
    from .llm import PROVIDERS, LLMConfig

    return llm_feedback(findings, rule, LLMConfig("ollama", model, PROVIDERS["ollama"]["base_url"]), timeout)


def feedback_block(out: dict, rule: dict) -> dict:
    """findings["feedback"] from a template or model reply (cue entries keep their original four keys)."""
    cues = {c["id"]: c for c in rule["cues"]}
    return {"summary": out["summary"], "source": out["source"], "rejected": out.get("rejected", []),
            "trace": out.get("trace", []),
            "cues": [{"id": i, "text": cues[i]["text"], "evidence_tier": cues[i]["evidence_tier"],
                      "citations": cues[i]["citations"]} for i in out["cue_ids"]]}
