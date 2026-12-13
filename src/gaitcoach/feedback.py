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


STATUS_TEXT = {
    "unusual": "stands out: higher than most reference runners at this speed",
    "raised": "somewhat higher than most reference runners at this speed",
    "usual": "within the usual range for reference runners at this speed",
    "low": "lower than most reference runners at this speed (not a sign of overstriding)",
}


def _sign_phrase(s: dict, status: str) -> str:
    """Clause for the summary: what the value says, with its number and percentile."""
    num = f"{_with_unit(s['median'], s['unit'])}, {_ordinal(s['percentile'])}"
    if s["id"] == "reach_ic":
        return {"unusual": f"your foot landed further ahead of your hips than most reference runners at a similar speed ({num})",
                "raised": f"your foot landed somewhat further ahead of your hips than most reference runners at a similar speed ({num})",
                "usual": f"your foot landed within the usual distance ahead of your hips ({num})",
                "low": f"your foot landed closer under your hips than most reference runners ({num})"}[status]
    if s["id"] == "tibia_lr":
        return {"unusual": f"your shin was more extended just after landing than most reference runners ({num})",
                "raised": f"your shin was somewhat more extended just after landing than most reference runners ({num})",
                "usual": f"your shin angle just after landing was within the usual range ({num})",
                "low": f"your shin angle just after landing was lower than most reference runners ({num})"}[status]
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
        return {"summary": adv["observation"], "cue_ids": cue_ids, "source": "template"}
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
    return {"summary": summary, "cue_ids": cue_ids, "source": "template"}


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


# unit name -> regex matched right after a number; "strict" units must match a value of that kind
_UNIT_RE = [
    ("percentile", r"(?:st|nd|rd|th)?\s*(?:(?:-|–|to|and)\s*\d+(?:st|nd|rd|th)?\s*)?(?:percentile|centile)"),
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
    ("inch", r"\s*(?:inch(?:es)?|\")"),
    ("feet", r"\s*(?:ft|feet)\b"),
    ("kg", r"\s*(?:kg|kilo)"),
    ("fps", r"\s*(?:fps|frames?)\b"),
    ("landings", r"\s*(?:landings?|footfalls?|foot ?strikes?|steps?)\b"),
    ("ms", r"\s*(?:ms|milliseconds?)\b"),
    ("seconds", r"\s*(?:s|secs?|seconds?)\b"),
    ("pixels", r"\s*(?:px|pixels?)\b"),
    ("years", r"\s*(?:years?|yrs?)\b"),
]
STRICT_UNITS = {"percentile", "percent", "spm", "degrees", "ll_per_s", "ll", "speed_ms", "kmh", "mph", "cm", "mm",
                "m", "inch", "feet", "kg", "years"}
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")


def _numbers_with_units(text: str) -> list[tuple[str, str | None]]:
    """[(number as written, unit or None)], with ranges ('5 to 10 percent') sharing the second unit."""
    text = _words_to_digits(text)
    found = []
    for m in _NUM.finditer(text):
        after = text[m.end():m.end() + 40]
        unit = None
        for name, rx in _UNIT_RE:
            if re.match(rx, after, re.I):
                unit = name
                break
        rng = re.match(r"\s*(?:-|–|to|and|or)\s*(?=\d)", after)
        found.append([m.group(1), unit, bool(rng) and unit is None])
    for i in range(len(found) - 2, -1, -1):          # a range takes the unit of its second number
        if found[i][2] and found[i + 1][1]:
            found[i][1] = found[i + 1][1]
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
    m = (findings.get("quality") or {}).get("metrics") or {}
    for k in ("tracked_frames", "valid_leg_frames"):
        if isinstance(m.get(k), (int, float)):
            pct.append(100.0 * m[k])
    pct += [100.0 - p for p in pct]
    sets["percent"] += pct
    sets["percentile"] += pct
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
    """num equals some value rounded to the precision it is written with (exact, no trailing-zero games)."""
    nd = len(num.split(".")[1]) if "." in num else 0
    x = float(num)
    tol = 0.5 * 10 ** (-nd) + 1e-9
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
                r"confirm(?:s|ed)?\b", "obviously", r"100 ?%")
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
QUANT_WORDS = re.compile(r"\b(?:twice|double[sd]?|triple[sd]?|quarter|halved?|(?:a|one|two) thirds?)\b", re.I)
NEGATION = re.compile(r"\b(?:no|not|nothing|neither|never|without|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
                      r"can't|cannot|couldn't)\b", re.I)
SOFT_NEG = re.compile(r"\b(?:not|isn't|doesn't|don't) (?:necessarily|certain|sure|definite|clear)", re.I)
CANT_JUDGE = re.compile(r"(?:can't|cannot|could not|couldn't|unable to|not possible to|wasn't possible to) "
                        r"(?:be )?(?:judge|assess|tell|see|check|measure)", re.I)
ASSERTS = re.compile(r"\b(?:you(?:'re| are| were)? (?:\w+ )?overstrid|overstriding (?:is|was|seems|looks|appears)"
                     r"(?: to be)? (?:\w+ )?(?:likely|probable|possible|present|clear|visible|evident|happening|"
                     r"detected|there)|signs? of overstriding|you overstride|points? (?:\w+ )?to overstriding)", re.I)
HEDGE_LIKELY = re.compile(r"\b(?:likely|probabl|signs?|suggest|points?|looks?|appears?|seems?|may|might|could|"
                          r"pattern|consistent with)\b", re.I)
HEDGE_POSSIBLE = re.compile(r"\b(?:possibl|may|might|could|perhaps|uncertain|unclear|mixed|some signs?|one sign|"
                            r"one of the|not (?:certain|clear|sure))", re.I)
ASSERT_LIKELY = re.compile(r"\b(?:is|are|was|looks|seems)\s+(?:very |quite |most |highly )?likely\b|\bprobabl", re.I)
OVERCONFIDENT = re.compile(r"\b(?:high|strong|good|great|full|complete) (?:confidence|certainty)\b|\bvery (?:confident|"
                           r"sure|reliable|accurate|precise)\b|\bhighly (?:reliable|accurate|precise)\b|\b(?:reliable|"
                           r"accurate|precise|robust) (?:result|measurement|reading|finding)s?\b|\bconfident\b", re.I)
LOW_ACK = re.compile(r"\b(?:low confidence|uncertain\w*|tentative|rough|approximate\w*|estimated|caution\w*|not (?:very )?"
                     r"sure|less sure|limited)\b", re.I)
STATED_LEVEL = re.compile(r"\b(low|moderate|medium|high) confidence\b|\bconfidence\b[^.]{0,25}\b(?:is|was)\s+"
                          r"(low|moderate|medium|high)\b", re.I)
SIGN_WORDS = {"reach_ic": re.compile(r"\b(?:foot|feet|reach\w*|ahead|in front)\b", re.I),
              "tibia_lr": re.compile(r"\b(?:shin|tibia|lower leg)\b", re.I)}
RAISED = re.compile(r"\b(?:unusual\w*|stands? out|higher than most|further ahead|more extended|well above|above most|"
                    r"larger than most)\b", re.I)
USUAL = re.compile(r"\b(?:usual|typical|normal|within)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def _clauses(sentence: str) -> list[str]:
    return [c for c in re.split(r",?\s+(?:but|while|whereas|although|though)\s+|;|,\s+and\s+", sentence) if c.strip()]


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
    errs = []
    if len(summary) > SUMMARY_MAX_CHARS:
        errs.append("summary too long")
    level = findings["verdict"]["level"]
    adv = findings.get("advice") or advice(findings, rule)
    known = {c["id"]: c for c in rule["cues"]}
    available = available_cue_ids({**findings, "advice": adv}, rule)
    if len(set(map(str, cue_ids))) != len(cue_ids):
        errs.append("duplicate cue ids")
    for cid in cue_ids:
        if cid not in known:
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
    low = summary.lower()
    for m in QUANT_WORDS.finditer(low):
        if not (m.group(0).startswith("half") and "middle half" in low):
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

    # the verdict, in the same strength
    for s in _sentences(low):
        if "overstrid" not in s:
            continue
        neg_m = NEGATION.search(s)
        neg = bool(neg_m) and neg_m.start() < s.index("overstrid")
        if level == "inconclusive":
            if (neg and not CANT_JUDGE.search(s)) or ASSERTS.search(s):
                errs.append("summary judges overstriding on a clip that could not be judged")
        elif level == "not_detected":
            if not neg and ASSERTS.search(s):
                errs.append("summary contradicts the verdict (implies overstriding)")
        else:
            if neg and not SOFT_NEG.search(s):
                errs.append("summary contradicts the verdict (says no overstriding)")
            elif level == "likely" and not neg and not HEDGE_LIKELY.search(s):
                errs.append("summary states overstriding as certain; the verdict is only likely")
            elif level == "possible" and not neg:
                if ASSERT_LIKELY.search(s):
                    errs.append("summary overstates the verdict (possible, not likely)")
                elif not HEDGE_POSSIBLE.search(s):
                    errs.append("summary drops the hedge; the verdict is only possible")

    # what each sign showed
    if level != "inconclusive":
        possible, likely = findings["verdict"]["possible_percentile"], findings["verdict"]["likely_percentile"]
        status = {s["id"]: sign_status(s, possible, likely) for s in findings["verdict"]["signs"]}
        for s in _sentences(low):
            for c in _clauses(s):
                hits = [sid for sid, rx in SIGN_WORDS.items() if rx.search(c) and sid in status]
                if len(hits) != 1 or NEGATION.search(c):
                    continue
                stt = status[hits[0]]
                if stt in ("usual", "low") and RAISED.search(c):
                    errs.append(f"summary says the {hits[0]} sign stands out, but it does not")
                if stt == "unusual" and USUAL.search(c):
                    errs.append(f"summary says the {hits[0]} sign is usual, but it stands out")

    # confidence, in the same strength
    conf = (adv.get("confidence") or {}).get("level")
    if conf:
        if conf != "high" and OVERCONFIDENT.search(low):
            errs.append(f"summary overstates confidence (confidence is {conf})")
        for m in STATED_LEVEL.finditer(low):
            stated = (m.group(1) or m.group(2)).replace("medium", "moderate")
            if stated != conf:
                errs.append(f"summary misstates confidence as {stated} (it is {conf})")
        if conf == "low" and not LOW_ACK.search(low) and not any(
                (m.group(1) or m.group(2)) == "low" for m in STATED_LEVEL.finditer(low)):
            errs.append("summary drops the low-confidence caveat")
    return list(dict.fromkeys(errs))


# ---------------------------------------------------------------- language model


def _prompt(findings: dict, rule: dict) -> str:
    v = findings["verdict"]
    adv = findings.get("advice") or advice(findings, rule)
    avail = set(available_cue_ids({**findings, "advice": adv}, rule))
    cues = []
    for r in adv["recommendation"]:
        if r["id"] in avail:
            cues.append({"id": r["id"], "text": r["text"] + (" " + r["target_text"] if r.get("target_text") else "")})
    facts = {
        "verdict": v["level"],
        "headline_shown_above_your_text": adv["headline"],
        "observation": adv["observation"],
        "evidence": [{"label": e["label"], "role": e["role"], "value": e["value"], "unit": e["unit"],
                      "percentile_among_reference_runners": e.get("percentile"),
                      "reading": e.get("reading") or e.get("text")} for e in adv["evidence"]],
        "interpretation": adv["interpretation"],
        "confidence": {"level": adv["confidence"]["level"], "text": adv["confidence"]["text"]},
        "what_would_change": adv["what_would_change"],
        "notes": v.get("notes", []) + findings["quality"]["warnings"],
        "why_the_clip_was_refused": findings["quality"]["reasons"] if v["level"] == "inconclusive" else [],
        "available_cues": cues,
    }
    return (
        "You are writing a short note to a recreational runner about one video of their running.\n"
        "Use ONLY the facts in the JSON below. Rules:\n"
        "- Write 2-4 plain sentences addressed to 'you' in \"summary\". The headline is shown above your text, so do "
        "not repeat it word for word.\n"
        "- Keep the verdict's strength: 'likely' means probably, never certainly; 'possible' means may be, not "
        "certain; 'not_detected' means no clear sign, and this check covers overstriding only; 'inconclusive' means "
        "nothing was judged, so only say why the clip could not be used.\n"
        "- Say which sign stands out and which does not, and state the confidence level as given (if it is low, "
        "say so).\n"
        "- Copy numbers exactly as digits from the facts. Do not add any other number, percentage or target.\n"
        "- Do not give advice in the summary; advice is shown from the cue ids you choose.\n"
        "- No medical, injury, pain, risk or health claims, and no claims about what a change would do for the body.\n"
        "- Step rate is context only; never call it too low, too high or wrong.\n"
        "- Choose one or more cue ids from available_cues; do not invent new ones.\n"
        'Reply with JSON only: {"summary": "...", "cue_ids": ["..."]}\n\n' + json.dumps(facts, indent=1)
    )


def llm_feedback(findings: dict, rule: dict, cfg, timeout: float = 120.0) -> dict:
    """Ask a language model (llm.LLMConfig: local Ollama or a hosted API) for the wording; fall back to the
    template if it cannot be trusted. The model's reply is shown only if validate() finds nothing wrong."""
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
        except Exception as e:  # server down, bad JSON, timeout, refused key (llm.chat strips the key)
            rejected.append([f"{type(e).__name__}: {e}"[:200]])
            break
        errs = validate(reply, findings, rule)
        if not errs:
            return {"summary": reply["summary"].strip(), "cue_ids": reply["cue_ids"], "source": cfg.label,
                    "rejected": rejected}
        rejected.append(errs)
        messages += [{"role": "assistant", "content": content},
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
            "cues": [{"id": i, "text": cues[i]["text"], "evidence_tier": cues[i]["evidence_tier"],
                      "citations": cues[i]["citations"]} for i in out["cue_ids"]]}
