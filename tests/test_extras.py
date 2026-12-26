"""extras.py: bounce and forward lean from the side view. Information only: they never touch the verdict."""
from __future__ import annotations

import numpy as np
import pytest
from synth import make_runner

from gaitcoach.extras import side_extras
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import LM
from gaitcoach.side import analyze_side


def _pose(lean_deg=0.0, bounce=0.0, facing="right"):
    """The synthetic side-view runner with a chosen trunk angle and hip travel (leg lengths, peak to peak)."""
    p = make_runner(facing=facing)[0]
    a = analyze_side(p)
    d = 1 if facing == "right" else -1
    t = np.arange(p.n_frames) / p.fps
    first = a.steps[0].t_contact
    y = bounce * a.leg_px / 2 * np.cos(2 * np.pi * (t - first) * a.cadence_spm / 60 - 1.9)
    hip = (p.pt("l_hip") + p.pt("r_hip")) / 2
    for s in "lr":
        p.xy[:, LM[f"{s}_shoulder"], 0] = hip[:, 0] + d * 200 * np.sin(np.radians(lean_deg))
        p.xy[:, LM[f"{s}_shoulder"], 1] = hip[:, 1] - 200 * np.cos(np.radians(lean_deg))
    base = hip[:, 1] - np.nanmedian(hip[:, 1])
    for j in range(p.xy.shape[1]):
        p.xy[:, j, 1] += y - base
    return p


@pytest.mark.parametrize("facing", ["right", "left"])
@pytest.mark.parametrize("lean", [-4.0, 0.0, 8.0])
def test_lean_of_a_known_runner(lean, facing):
    p = _pose(lean_deg=lean, facing=facing)
    e = {x["id"]: x for x in side_extras(p, analyze_side(p))}
    assert e["lean"]["value"] == pytest.approx(lean, abs=0.3)


@pytest.mark.parametrize("bounce", [0.06, 0.12])
def test_bounce_of_a_known_runner(bounce):
    p = _pose(bounce=bounce)
    e = {x["id"]: x for x in side_extras(p, analyze_side(p), height_cm=180)}
    assert e["bounce"]["value"] == pytest.approx(bounce, rel=0.06)
    assert e["bounce"]["cm"] == pytest.approx(bounce * 0.49 * 180, rel=0.07)
    assert e["bounce"]["typical"][0] < e["bounce"]["typical"][1]


def test_missing_shoulders_leave_out_the_lean_only():
    p = _pose(bounce=0.1)
    p.xy[:, [LM["l_shoulder"], LM["r_shoulder"]]] = np.nan
    assert [x["id"] for x in side_extras(p, analyze_side(p))] == ["bounce"]


def test_extras_are_reported_and_leave_the_verdict_alone():
    p = _pose(lean_deg=3.0, bounce=0.1)
    f, _ = build_findings(p, 3.0, 175.0)
    assert f["quality"]["ok"] and [x["id"] for x in f["extras"]] == ["bounce", "lean"]
    q = _pose(lean_deg=12.0, bounce=0.1)
    g, _ = build_findings(q, 3.0, 175.0)
    assert g["verdict"] == f["verdict"] and g["feedback"] == f["feedback"]


def test_the_report_shows_the_extras_in_centimetres_when_the_height_is_known():
    from gaitcoach.cli import report_md
    p = _pose(lean_deg=3.0, bounce=0.1)
    with_height, without = (report_md(build_findings(p, 3.0, h)[0]) for h in (175.0, None))
    assert "Bounce" in with_height and "Forward lean" in with_height and "about 9 cm" in with_height
    assert "Bounce" in without and "0.10 leg lengths" in without
