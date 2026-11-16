"""Turn per-landing measurements into a verdict for one rule."""
from __future__ import annotations

from importlib import resources

import numpy as np
import yaml

from . import reference
from .side import STANCE_SPEED_RATIO, SideAnalysis

LEG_TO_HEIGHT = 0.49      # hip-centre-to-ankle length as a fraction of stature (Winter segment proportions)


def load_rule(rule_id: str) -> dict:
    return yaml.safe_load(resources.files("gaitcoach").joinpath(f"rules/{rule_id}.yaml").read_text())


def resolve_speed(side: SideAnalysis, speed_ms: float | None, height_cm: float | None) -> dict:
    """Running speed in leg lengths per second, with the range it could plausibly lie in."""
    if speed_ms:
        leg_m = LEG_TO_HEIGHT * (height_cm or 172.0) / 100.0
        v = speed_ms / leg_m
        spread = 0.03 if height_cm else 0.08
        return {"source": "entered" if height_cm else "entered, height assumed 172 cm",
                "speed_ms": speed_ms, "ll_per_s": v, "low": v * (1 - spread), "high": v * (1 + spread)}
    raw = side.stance_foot_speed
    return {"source": "estimated from video", "speed_ms": None, "ll_per_s": raw / STANCE_SPEED_RATIO,
            "low": raw, "high": raw / 0.60}


def _level(signs_pct: list[float], possible: float, likely: float) -> str:
    n_likely = sum(p >= likely for p in signs_pct)
    n_possible = sum(p >= possible for p in signs_pct)
    if n_likely == len(signs_pct):
        return "likely"
    if n_likely >= 1 or n_possible == len(signs_pct):
        return "possible"
    return "not_detected"


def judge(side: SideAnalysis, rule: dict, speed: dict) -> dict:
    th = rule["thresholds"]
    possible, likely = th["possible_percentile"], th["likely_percentile"]
    signs = []
    for sg in rule["signs"]:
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
        signs.append({
            "id": sg["id"], "label": sg["label"], "unit": sg["unit"], "definition": " ".join(sg["definition"].split()),
            "evidence_tier": sg["evidence_tier"], "median": med, "q25": q25, "q75": q75, "n": int(len(vals_ok)),
            "by_leg": by_leg,
            "percentile": pct_by_speed["ll_per_s"],
            "percentile_range": [min(pct_by_speed.values()), max(pct_by_speed.values())],
            "reference": {p: reference.expected(attr, v, float(p)) for p in ("10", "25", "50", "75", "90")},
            "speed_outside_reference": extrap,
        })
    # Judge at the best speed estimate and at each end of its range. If the ends
    # disagree, the speed is deciding the result, so "likely" is not claimed.
    level = _level([s["percentile"] for s in signs], possible, likely)
    ends = {_level([s["percentile_range"][i] for s in signs], possible, likely) for i in (0, 1)}
    notes = []
    if len(ends | {level}) > 1:
        if level == "likely":
            level = "possible"
        notes.append("The result depends on running speed, which is uncertain for this clip, so it is stated "
                     "cautiously. Entering the treadmill speed and your height removes this.")
    if any(s["speed_outside_reference"] for s in signs):
        notes.append("The speed is outside the range covered by the reference runners, so percentiles are approximate.")
    return {"rule": rule["id"], "title": rule["title"], "level": level, "signs": signs, "notes": notes,
            "possible_percentile": possible, "likely_percentile": likely}
