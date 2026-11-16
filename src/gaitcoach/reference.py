"""Place a measurement among reference runners at the same speed."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np


@lru_cache
def load(name: str = "fukuchi2017") -> dict:
    return json.loads(resources.files("gaitcoach").joinpath(f"data/reference_{name}.json").read_text())


def expected(measure: str, speed_ll: float, pct: float = 50, name: str = "fukuchi2017") -> float:
    """Value at the given percentile of reference runners at this speed."""
    m = load(name)["measures"][measure]
    ps = sorted((float(k), v) for k, v in m["residual_percentiles"].items())
    resid = float(np.interp(pct, [p for p, _ in ps], [v for _, v in ps]))
    return m["intercept"] + m["slope"] * speed_ll + resid


def percentile(measure: str, value: float, speed_ll: float, name: str = "fukuchi2017") -> float:
    """Percentile (5-95, clipped) of a value among reference runners at this speed."""
    m = load(name)["measures"][measure]
    resid = value - (m["intercept"] + m["slope"] * speed_ll)
    ps = sorted((float(k), v) for k, v in m["residual_percentiles"].items())
    return float(np.interp(resid, [v for _, v in ps], [p for p, _ in ps]))


def clamp_speed(speed_ll: float, name: str = "fukuchi2017") -> tuple[float, bool]:
    lo, hi = load(name)["speed_ll_range"]
    return float(np.clip(speed_ll, lo, hi)), bool(speed_ll < lo or speed_ll > hi)
