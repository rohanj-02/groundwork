"""Two plain answers beside the overstriding verdict: is the step rate low, and do the feet land too close together.

Limits, wording and sources are in rules/steps.yaml. Neither check uses a percentile, and neither changes the
overstriding verdict.
"""
from __future__ import annotations

from functools import lru_cache

from .extras import reference
from .verdict import load_rule


@lru_cache
def _rule() -> dict:
    return load_rule("steps")


def heel_width() -> float:
    """In leg lengths."""
    return _rule()["step_width"]["heel_width"]


def step_rate_target(spm: float) -> list[int] | None:
    """The step rate to aim for, or None when it is not low: 5 to 10% more, kept inside the goal once that is in reach."""
    r = _rule()["step_rate"]
    if round(spm) >= r["low_below"]:
        return None
    lo, hi = (round(spm * (1 + p / 100)) for p in r["first_step_pct"])
    goal_lo, goal_hi = r["goal"]
    return [lo, hi] if hi < goal_lo + 2 else [max(lo, goal_lo), min(hi, goal_hi)]


def step_rate_check(spm: float) -> dict:
    r = _rule()["step_rate"]
    target = step_rate_target(spm)
    result = "ok" if target is None else "low"
    advice = None
    if target:
        words = r["try_in_stages"] if target[0] < r["goal"][0] else r["try"]
        advice = words.format(low=target[0], high=target[1], goal_low=r["goal"][0], goal_high=r["goal"][1])
    return {"id": "step_rate", "label": "Step rate", "result": result, "answer": {"low": "low", "ok": "not low"}[result],
            "value": round(spm), "unit": "steps per minute", "target": target, "goal": r["goal"], "text": r["text"][result].format(spm=round(spm)),
            "why": r["why"] if target else None, "try": advice}


def narrow_steps_check(width: float) -> dict:
    """width: sideways distance between the middles of the left and right heels, in leg lengths; negative when crossed."""
    r = _rule()["step_width"]
    result = "yes" if width < r["narrow_below"] else "borderline" if width < r["clear_from"] else "no"
    words = r["text"]["crossed" if width <= -r["narrow_below"] else result]
    typical = reference()["measures"]["step_width"]["percentiles"]["50"]
    return {"id": "narrow_steps", "label": "Narrow steps", "result": result, "answer": result, "value": round(width, 3),
            "unit": "leg lengths", "heels": round(width / r["heel_width"], 1), "typical_heels": round(typical / r["heel_width"], 1),
            "text": words, "why": r["why"] if result == "yes" else None, "try": r["try"] if result == "yes" else None}
