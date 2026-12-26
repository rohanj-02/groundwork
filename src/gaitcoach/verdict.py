"""Turn per-landing measurements into a verdict for one rule."""
from __future__ import annotations

from importlib import resources

import numpy as np
import yaml

from . import reference
from .side import STANCE_SPEED_RATIO, SideAnalysis

LEG_TO_HEIGHT = 0.49      # hip-centre-to-ankle length as a fraction of stature (Winter segment proportions)
DEFAULT_HEIGHT_CM = 172.0
VIDEO_SPEED_SPREAD = 0.10   # relative uncertainty of the lowest-toe speed estimate on real video


def load_rule(rule_id: str) -> dict:
    return yaml.safe_load(resources.files("gaitcoach").joinpath(f"rules/{rule_id}.yaml").read_text())


def resolve_speed(side: SideAnalysis, speed_ms: float | None, height_cm: float | None) -> dict:
    """Running speed in leg lengths per second, with the range it could plausibly lie in."""
    leg_m = LEG_TO_HEIGHT * (height_cm or DEFAULT_HEIGHT_CM) / 100.0
    if speed_ms:
        v = speed_ms / leg_m
        spread = 0.03 if height_cm else 0.08
        return {"source": "entered" if height_cm else f"entered, height assumed {DEFAULT_HEIGHT_CM:.0f} cm",
                "speed_ms": speed_ms, "ll_per_s": v, "low": v * (1 - spread), "high": v * (1 + spread),
                "height_cm": height_cm, "leg_m": leg_m}
    toe = side.toe_speed
    if np.isfinite(toe) and toe > 0:
        # Lowest-toe speed reads belt speed directly in two mocap datasets (ratio 1.00,
        # 0.98-1.02); +-10% until it is confirmed on real video (see side.TOE_WINDOW).
        return {"source": "estimated from video", "method": "lowest toe", "speed_ms": None, "ll_per_s": toe,
                "low": toe * (1 - VIDEO_SPEED_SPREAD), "high": toe * (1 + VIDEO_SPEED_SPREAD),
                "height_cm": height_cm, "leg_m": leg_m}
    # Fallback when the toes are not tracked: the planted ankle relative to the hip
    # moves at 0.70 of belt speed in mocap (0.60-0.80), so the range is wide.
    raw = side.stance_foot_speed
    return {"source": "estimated from video", "method": "ankle relative to hip", "speed_ms": None,
            "ll_per_s": raw / STANCE_SPEED_RATIO, "low": raw, "high": raw / 0.60, "height_cm": height_cm, "leg_m": leg_m}


def _level(signs_pct: list[float], possible: float, likely: float) -> str:
    n_likely = sum(p >= likely for p in signs_pct)
    n_possible = sum(p >= possible for p in signs_pct)
    if n_likely == len(signs_pct):
        return "likely"
    if n_likely >= 1 or n_possible == len(signs_pct):
        return "possible"
    return "not_detected"


def _measure(side: SideAnalysis, sg: dict, speed: dict) -> dict:
    """Median, spread and percentiles of one measure across the clip's landings."""
    attr = sg["measure"]
    vals = np.array([getattr(s, attr) for s in side.steps], dtype=float)
    vals_ok = vals[np.isfinite(vals)]
    q25, med, q75 = (float(x) for x in np.percentile(vals_ok, [25, 50, 75]))
    by_leg = {}
    for leg in ("left", "right"):
        lv = np.array([getattr(s, attr) for s in side.steps if s.side == leg], dtype=float)
        lv = lv[np.isfinite(lv)]
        if len(lv) >= 3:
            by_leg[leg] = {"median": float(np.median(lv)), "n": int(len(lv))}
    v, extrap = reference.clamp_speed(speed["ll_per_s"])
    pct_by_speed = {k: reference.percentile(attr, med, reference.clamp_speed(speed[k])[0])
                    for k in ("low", "ll_per_s", "high")}
    return {
        "id": sg["id"], "label": sg["label"], "unit": sg["unit"], "definition": " ".join(sg["definition"].split()),
        "evidence_tier": sg["evidence_tier"], "median": med, "q25": q25, "q75": q75, "n": int(len(vals_ok)),
        "by_leg": by_leg,
        "percentile": pct_by_speed["ll_per_s"],
        "percentile_range": [min(pct_by_speed.values()), max(pct_by_speed.values())],
        "reference": {p: reference.expected(attr, v, float(p)) for p in ("10", "25", "50", "75", "90")},
        "speed_outside_reference": extrap,
        # added: where the value sits at the slow and fast ends of the speed range, and
        # where the middle half of landings sits at the best speed estimate
        "percentile_at_speed_ends": {"slow": pct_by_speed["low"], "fast": pct_by_speed["high"]},
        "percentile_q25_q75": [reference.percentile(attr, q25, v), reference.percentile(attr, q75, v)],
        "direction": sg.get("direction", "high"),
    }


def judge(side: SideAnalysis, rule: dict, speed: dict) -> dict:
    th = rule["thresholds"]
    possible, likely = th["possible_percentile"], th["likely_percentile"]
    signs = [_measure(side, sg, speed) for sg in rule["signs"]]
    supporting = []
    for sg in rule.get("supporting", []):
        m = _measure(side, sg, speed)
        m["used_in_verdict"] = False
        supporting.append(m)

    def at(key, i=None):
        return _level([s[key] if i is None else s[key][i] for s in signs], possible, likely)

    level = at("percentile")
    ends = {"slow": _level([s["percentile_at_speed_ends"]["slow"] for s in signs], possible, likely),
            "fast": _level([s["percentile_at_speed_ends"]["fast"] for s in signs], possible, likely)}
    uncapped = level
    notes = []
    # Judge at the best speed estimate and at each end of its range. If the ends
    # disagree, the speed is deciding the result, so "likely" is not claimed.
    if len(set(ends.values()) | {level}) > 1:
        if level == "likely":
            level = "possible"
        missing = [name for name, given in (("treadmill speed", speed.get("speed_ms")), ("height", speed.get("height_cm")))
                   if not given]
        notes.append("Your speed is uncertain in this clip and could change the reading, so the result is stated cautiously."
                     + (f" Enter your {' and '.join(missing)} to narrow this down." if missing else ""))
    # Speed read from video carries an unresolved calibration question (PROGRESS.md:
    # stance-foot speed is 0.70 of belt speed in mocap but 1.0 on the one real clip),
    # so a clip without an entered speed is never called "likely".
    if speed.get("speed_ms") is None and level == "likely":
        level = "possible"
        notes.append("Your speed was estimated from the video, so the result cannot go above \"possible\". "
                     "Enter your treadmill speed for a firmer answer.")
    if any(s["speed_outside_reference"] for s in signs):
        notes.append("Your speed is outside the range of the reference runners, so the percentiles are approximate.")
    return {"rule": rule["id"], "title": rule["title"], "level": level, "signs": signs, "notes": notes,
            "possible_percentile": possible, "likely_percentile": likely,
            # added keys (informational; the level above is the verdict)
            "uncapped_level": uncapped,
            "level_at_speed_ends": ends,
            "level_across_landings": {"q25": at("percentile_q25_q75", 0), "q75": at("percentile_q25_q75", 1)},
            "supporting": supporting}


def cadence_context(cadence_spm: float, speed: dict) -> dict:
    """Where a step rate sits among reference runners at this speed. Context only, never a fault."""
    v, extrap = reference.clamp_speed(speed["ll_per_s"])
    by_speed = {k: reference.percentile("cadence_spm", cadence_spm, reference.clamp_speed(speed[k])[0])
                for k in ("low", "ll_per_s", "high")}
    return {
        "percentile": by_speed["ll_per_s"],
        "percentile_range": [min(by_speed.values()), max(by_speed.values())],
        "reference": {p: reference.expected("cadence_spm", v, float(p)) for p in ("10", "25", "50", "75", "90")},
        "speed_outside_reference": extrap,
    }


def stride_length(cadence_spm: float, speed: dict | None) -> dict | None:
    """Stride length on a treadmill: belt speed times stride time (two steps). None without a step rate or speed.

    In metres it uses the entered speed, which needs nothing else, or else the video speed times the leg length
    from the runner's height (assumed when not entered). range_ll follows the speed's plausible range in leg
    lengths; range_m does too when the speed came from the video, and is a single value when it was entered."""
    if speed is None or not (np.isfinite(cadence_spm) and cadence_spm > 0):
        return None
    stride_s = 120.0 / cadence_spm
    stride_ll = speed["ll_per_s"] * stride_s
    range_ll = [speed["low"] * stride_s, speed["high"] * stride_s]
    if speed.get("speed_ms"):
        stride_m = speed["speed_ms"] * stride_s
        range_m = [stride_m, stride_m]
    else:
        stride_m = stride_ll * speed["leg_m"]
        range_m = [x * speed["leg_m"] for x in range_ll]
    return {"stride_m": stride_m, "step_m": stride_m / 2, "stride_ll": stride_ll, "step_ll": stride_ll / 2,
            "range_m": range_m, "range_ll": range_ll,
            "source": speed["source"], "height_assumed": not speed.get("height_cm")}
