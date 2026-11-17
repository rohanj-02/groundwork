"""Place a measurement among reference runners at the same speed.

Two reference sets, both built by this project from public treadmill motion
capture with the same joint-centre definitions and the same contact method:

- ``ric2024`` (main): Running Injury Clinic, Ferber et al. 2024. 327 healthy,
  mostly recreational runners at self-selected speeds (2.2-3.3 m/s, 5th-95th
  percentile). It matches the people this app is for, and its 5th and 95th
  percentiles rest on about 16 runners each.
- ``fukuchi2017``: 28 competitive runners, each filmed at imposed 2.5, 3.5 and
  4.5 m/s. Because the same runners change speed, it gives the cleanest
  estimate of how each measure changes with speed, and it reaches faster speeds.

How they are combined (the default, ``name=None``):

- Within the RIC speed range, RIC alone.
- Above it, the RIC distribution at its top speed, continued along the Fukuchi
  speed slope. The two populations sit at different levels (at matched speed
  RIC runners reach about 0.02 leg lengths further and their shins are about
  3 degrees more extended; docs/validation/ric.md), so switching or blending
  between them by speed would make expected values jump, or even move against
  the real speed trend, near the hand-over. Continuing along a slope keeps
  every measure continuous and moving the right way with speed.
- Foot inclination comes from Fukuchi only: RIC has no toe markers, so its
  heel and toe are virtual points.

Pass ``name="ric2024"`` or ``name="fukuchi2017"`` to use one set alone.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources

import numpy as np

PRIMARY = "ric2024"
FAST = "fukuchi2017"
AUTO = "auto"
FAST_ONLY = {"foot_incl_ic_deg"}


@lru_cache
def load(name: str = PRIMARY) -> dict:
    return json.loads(resources.files("gaitcoach").joinpath(f"data/reference_{name}.json").read_text())


def _plan(measure: str, speed_ll: float, name: str | None) -> tuple[str, float, float]:
    """(reference whose distribution is used, speed it is read at, extra shift along the Fukuchi slope)."""
    if name not in (None, AUTO):
        return name, speed_ll, 0.0
    if measure in FAST_ONLY:
        return FAST, speed_ll, 0.0
    hi = load(PRIMARY)["speed_ll_range"][1]
    if math.isfinite(speed_ll) and speed_ll > hi:
        return PRIMARY, hi, load(FAST)["measures"][measure]["slope"] * (speed_ll - hi)
    return PRIMARY, speed_ll, 0.0


def _quantiles(measure: str, speed_ll: float, name: str | None) -> tuple[np.ndarray, np.ndarray]:
    """(percentiles, values) of the reference distribution of a measure at this speed."""
    ref, at, shift = _plan(measure, speed_ll, name)
    m = load(ref)["measures"][measure]
    ps = sorted((float(k), v) for k, v in m["residual_percentiles"].items())
    pcts = np.array([k for k, _ in ps])
    return pcts, m["intercept"] + m["slope"] * at + shift + np.array([v for _, v in ps])


def expected(measure: str, speed_ll: float, pct: float = 50, name: str | None = None) -> float:
    """Value at the given percentile (clipped to the stored 5-95 range) of reference runners at this speed."""
    pcts, vals = _quantiles(measure, speed_ll, name)
    return float(np.interp(pct, pcts, vals))


def percentile(measure: str, value: float, speed_ll: float, name: str | None = None) -> float:
    """Percentile (clipped to the stored 5-95 range) of a value among reference runners at this speed."""
    pcts, vals = _quantiles(measure, speed_ll, name)
    return float(np.interp(value, vals, pcts))


def speed_range(name: str | None = None) -> tuple[float, float]:
    """Speeds (leg lengths per second) the reference has runners for."""
    if name not in (None, AUTO):
        return tuple(load(name)["speed_ll_range"])
    return load(PRIMARY)["speed_ll_range"][0], max(load(PRIMARY)["speed_ll_range"][1], load(FAST)["speed_ll_range"][1])


def clamp_speed(speed_ll: float, name: str | None = None) -> tuple[float, bool]:
    lo, hi = speed_range(name)
    return float(np.clip(speed_ll, lo, hi)), bool(speed_ll < lo or speed_ll > hi)


def describe(speed_ll: float, name: str | None = None) -> list[dict]:
    """The reference runners a comparison at this speed rests on, and what each contributes."""
    def meta(n: str) -> dict:
        return {"name": n, **{k: load(n)[k] for k in ("source", "population", "method")}}

    if name not in (None, AUTO):
        return [{**meta(name), "role": "comparison runners"}]
    above = math.isfinite(speed_ll) and speed_ll > load(PRIMARY)["speed_ll_range"][1]
    return [{**meta(PRIMARY), "role": "comparison runners"},
            {**meta(FAST), "role": "speed trend above the main reference's fastest runners" if above
             else "foot angle only"}]
