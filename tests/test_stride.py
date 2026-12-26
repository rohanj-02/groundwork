"""Stride length: belt speed over step rate, the treadmill definition (stride = two steps)."""
import json
import math

import pytest

from gaitcoach import feedback as fb
from gaitcoach.cli import report_md
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import PoseSeq
from gaitcoach.verdict import DEFAULT_HEIGHT_CM, LEG_TO_HEIGHT, resolve_speed, stride_length
from conftest import CACHE
from synth import make_runner


def test_stride_from_entered_speed():
    sp = resolve_speed(None, 3.0, 180.0)
    r = stride_length(180.0, sp)
    assert r["stride_m"] == pytest.approx(2.0)
    assert r["step_m"] == pytest.approx(1.0)
    assert r["stride_ll"] == pytest.approx(2.0 / (LEG_TO_HEIGHT * 1.80))
    assert r["step_ll"] == pytest.approx(r["stride_ll"] / 2)
    # metres come straight from the entered speed; only leg lengths depend on the height
    assert r["range_m"] == pytest.approx([2.0, 2.0])
    lo, hi = r["range_ll"]
    assert lo == pytest.approx(r["stride_ll"] * 0.97) and hi == pytest.approx(r["stride_ll"] * 1.03)
    assert r["source"] == "entered" and r["height_assumed"] is False


def test_entered_speed_without_height_keeps_metres_exact():
    r = stride_length(180.0, resolve_speed(None, 3.0, None))
    assert r["range_m"] == pytest.approx([2.0, 2.0])
    assert r["range_ll"][0] < r["stride_ll"] < r["range_ll"][1]


def test_stride_from_video_speed_uses_leg_length():
    leg_m = LEG_TO_HEIGHT * DEFAULT_HEIGHT_CM / 100
    sp = {"source": "estimated from video", "speed_ms": None, "ll_per_s": 3.0, "low": 2.7, "high": 3.3,
          "height_cm": None, "leg_m": leg_m}
    r = stride_length(170.0, sp)
    assert r["stride_ll"] == pytest.approx(3.0 * 120 / 170)
    assert r["stride_m"] == pytest.approx(r["stride_ll"] * leg_m)
    assert r["range_m"] == pytest.approx([2.7 * 120 / 170 * leg_m, 3.3 * 120 / 170 * leg_m])
    assert r["range_ll"] == pytest.approx([2.7 * 120 / 170, 3.3 * 120 / 170])
    assert r["source"] == "estimated from video" and r["height_assumed"] is True


@pytest.mark.parametrize("cadence", [float("nan"), 0.0, -170.0, float("inf")])
def test_stride_none_without_cadence(cadence):
    assert stride_length(cadence, resolve_speed(None, 3.0, 180.0)) is None


def test_stride_none_without_speed():
    assert stride_length(170.0, None) is None


def test_stride_in_findings_matches_speed_and_cadence():
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.33)[0], speed_ms=3.0, height_cm=175.0)
    st = f["summary"]["stride"]
    assert st["stride_m"] == pytest.approx(3.0 * 120 / f["summary"]["cadence_spm"])
    json.dumps(f, allow_nan=False)


def test_stride_absent_when_clip_refused():
    f, _ = build_findings(make_runner(gait="treadmill", seconds=2.5)[0])     # side view, too short
    assert not f["quality"]["ok"] and "stride" not in f["summary"]
    assert "Stride length" not in report_md(f)
    f, _ = build_findings(make_runner(view="front")[0])
    assert f["summary"] is None and "Stride length" not in report_md(f)


def test_s003_stride_matches_speed_and_cadence():
    f, _ = build_findings(PoseSeq.load(CACHE / "s003.npz"), speed_ms=3.0)
    st, cad = f["summary"]["stride"], f["summary"]["cadence_spm"]
    assert st["stride_m"] == pytest.approx(3.0 * 120 / cad)
    assert st["height_assumed"] is True
    assert math.isfinite(st["stride_ll"])


def test_report_lists_stride():
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.33)[0], speed_ms=3.0, height_cm=175.0)
    md = report_md(f)
    line = next(x for x in md.splitlines() if "Stride length" in x)
    assert f"{f['summary']['stride']['stride_m']:.2f} m," in line and " to " not in line.split(" or ")[0]
    est, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.33)[0])     # speed from video: a range
    line = next(x for x in report_md(est).splitlines() if "Stride length" in x)
    lo, hi = est["summary"]["stride"]["range_m"]
    assert f"({lo:.2f} to {hi:.2f} m)" in line and "assuming a height of 172 cm" in line


def test_validator_accepts_quoted_stride_and_rejects_a_wrong_one(rule):
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.33)[0], speed_ms=3.0, height_cm=175.0)
    base = fb.template(f, rule)
    ok = dict(base, summary=base["summary"] + f" Your stride was {f['summary']['stride']['stride_m']:.2f} m.")
    assert not [e for e in fb.validate(ok, f, rule) if "number" in e]
    bad = dict(base, summary=base["summary"] + f" Your stride was {f['summary']['stride']['stride_m'] + 0.3:.2f} m.")
    assert any("number not in findings" in e for e in fb.validate(bad, f, rule))
