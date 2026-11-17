"""reference.py: percentile lookup against reference runners at matched speed.

The default combines RIC 2024 (main) with the Fukuchi 2017 speed slope above
RIC's fastest runners; see the reference module docstring.
"""
import numpy as np
import pytest

from gaitcoach import reference

MEASURES = sorted(reference.load()["measures"])
LO, HI = reference.speed_range()
RIC_HI = reference.load("ric2024")["speed_ll_range"][1]
SPEEDS = [LO, 3.0, 3.5, 4.5, 5.5, HI]


@pytest.mark.parametrize("name", ["ric2024", "fukuchi2017"])
def test_both_reference_files_share_one_schema(name):
    ref = reference.load(name)
    assert set(ref["measures"]) == set(reference.load("fukuchi2017")["measures"])
    for m in ref["measures"].values():
        assert sorted(map(float, m["residual_percentiles"])) == [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0]


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("pct", [5, 50, 95])
def test_default_is_continuous_across_the_hand_over(measure, pct):
    below = reference.expected(measure, RIC_HI - 1e-6, pct)
    above = reference.expected(measure, RIC_HI + 1e-6, pct)
    assert above == pytest.approx(below, abs=1e-4)


@pytest.mark.parametrize("measure", sorted(set(MEASURES) - reference.FAST_ONLY))
def test_default_follows_one_speed_direction_everywhere(measure):
    """The median moves the same way with speed below and above the hand-over (no reversal)."""
    vs = np.linspace(LO, HI, 60)
    med = np.array([reference.expected(measure, v, 50) for v in vs])
    d = np.diff(med)
    assert (d >= -1e-12).all() or (d <= 1e-12).all()


def test_default_uses_ric_inside_its_range():
    v = 3.2
    assert reference.expected("reach_ic", v, 50) == reference.expected("reach_ic", v, 50, name="ric2024")
    assert reference.expected("foot_incl_ic_deg", v, 50) == reference.expected("foot_incl_ic_deg", v, 50, name="fukuchi2017")


def test_describe_names_the_runners_compared_against():
    roles = {d["name"]: d["role"] for d in reference.describe(3.2)}
    assert roles["ric2024"] == "comparison runners" and roles["fukuchi2017"] == "foot angle only"
    assert "speed trend" in {d["name"]: d["role"] for d in reference.describe(RIC_HI + 0.5)}["fukuchi2017"]
    assert all(d["source"] and d["population"] for d in reference.describe(3.2))


def test_reference_file_is_complete():
    ref = reference.load()
    assert {"source", "population", "method", "speed_ll_range", "measures"} <= set(ref)
    assert LO < HI
    for m in ("reach_ic", "tibia_lr_deg", "cadence_spm"):
        assert m in ref["measures"]
    for name, m in ref["measures"].items():
        ps = sorted((float(k), v) for k, v in m["residual_percentiles"].items())
        assert [p for p, _ in ps] == [5, 10, 25, 50, 75, 90, 95], name
        vals = [v for _, v in ps]
        assert vals == sorted(vals), f"{name}: residual percentiles must increase"
        assert all(np.isfinite([m["slope"], m["intercept"]]))


def test_measures_used_by_the_rule_have_reference_data(rule):
    for sign in rule["signs"]:
        assert sign["measure"] in reference.load()["measures"]


def test_load_is_cached():
    assert reference.load() is reference.load()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("speed", SPEEDS)
def test_percentile_is_monotonic_in_value(measure, speed):
    lo = reference.expected(measure, speed, 1)
    hi = reference.expected(measure, speed, 99)
    vals = np.linspace(lo - abs(lo) - 1, hi + abs(hi) + 1, 60)
    ps = [reference.percentile(measure, v, speed) for v in vals]
    assert all(b >= a for a, b in zip(ps, ps[1:]))
    assert ps[0] == 5.0 and ps[-1] == 95.0           # clipped to the tabulated range


@pytest.mark.parametrize("measure", MEASURES)
def test_percentile_shifts_with_speed_by_the_slope_sign(measure):
    m = reference.load(reference.FAST if measure in reference.FAST_ONLY else reference.PRIMARY)["measures"][measure]
    v = reference.expected(measure, 3.5, 50)
    p_slow, p_fast = reference.percentile(measure, v, 3.0), reference.percentile(measure, v, 4.5)
    if m["slope"] > 0:
        assert p_slow >= p_fast        # the same value is more unusual at a slower speed
    else:
        assert p_slow <= p_fast


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("speed", SPEEDS)
@pytest.mark.parametrize("pct", [5, 10, 17.5, 25, 50, 62, 75, 90, 95])
def test_expected_and_percentile_are_inverses(measure, speed, pct):
    v = reference.expected(measure, speed, pct)
    assert reference.percentile(measure, v, speed) == pytest.approx(pct, abs=1e-6)


@pytest.mark.parametrize("measure", MEASURES)
def test_expected_increases_with_percentile(measure):
    vals = [reference.expected(measure, 4.0, p) for p in (5, 10, 25, 50, 75, 90, 95)]
    assert vals == sorted(vals)


def test_published_reach_ranges_from_progress_notes():
    """PROGRESS.md: reach at contact 0.20 (0.15-0.25) at 2.5 m/s ... in leg lengths. Converted at ~0.88 m legs."""
    ll = 3.5 / 0.88
    assert 0.22 < reference.expected("reach_ic", ll, 50) < 0.28


@pytest.mark.parametrize("speed,clamped,outside", [
    (LO - 1.0, LO, True), (LO, LO, False), (4.0, 4.0, False), (HI, HI, False), (HI + 0.01, HI, True), (0.0, LO, True),
])
def test_clamp_speed(speed, clamped, outside):
    v, out = reference.clamp_speed(speed)
    assert v == pytest.approx(clamped) and out is outside
    assert isinstance(v, float) and isinstance(out, bool)


def test_clamp_speed_with_nan_is_not_flagged_and_stays_nan():
    """Current behaviour: NaN passes through unflagged (callers must not pass NaN)."""
    v, out = reference.clamp_speed(float("nan"))
    assert np.isnan(v) and out is False


def test_percentile_outside_reference_speed_extrapolates_linearly():
    """percentile() itself does not clamp speed; judge() clamps before calling it."""
    v = 0.25
    assert reference.percentile("reach_ic", v, 10.0) <= reference.percentile("reach_ic", v, HI)


def test_unknown_measure_raises():
    with pytest.raises(KeyError):
        reference.percentile("stride_length", 1.0, 4.0)
