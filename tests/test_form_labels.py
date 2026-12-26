"""The new measurements against frame-by-frame labels of the author's four clips (tests/golden/form_labels.json).

Two AI models, Gemini and Claude Opus, labelled the clips without seeing each other's labels or the app's output. The clips themselves are not in
the repository; tests/fixtures/pose holds the tracked body points.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from gaitcoach.extras import MID_STANCE, side_extras
from gaitcoach.pose import PoseSeq
from gaitcoach.rear import WIDTH_ERROR, analyze_rear, rear_report
from gaitcoach.side import analyze_side

HERE = Path(__file__).parent
LABELS = json.loads((HERE / "golden" / "form_labels.json").read_text())["clips"]
REAR, SIDE = ["rear_high", "rear_low"], ["side_high", "side_low"]


def pose(name: str) -> PoseSeq:
    return PoseSeq.load(HERE / "fixtures" / "pose" / f"{name}.npz")


@pytest.mark.parametrize("name", REAR)
@pytest.mark.parametrize("rater", ["gemini", "opus"])
def test_every_labelled_step_is_found_on_the_right_foot(name, rater):
    steps = analyze_rear(pose(name)).steps
    for mid, side in LABELS[name]["steps_by_rater"][rater]:
        nearest = min(steps, key=lambda s: abs(s.frame - mid))
        assert abs(nearest.frame - mid) <= 2, mid
        assert nearest.side == side, mid


@pytest.mark.parametrize("name", REAR)
def test_step_width_matches_the_labels(name):
    assert analyze_rear(pose(name)).step_width == pytest.approx(LABELS[name]["step_width"], abs=WIDTH_ERROR)


@pytest.mark.parametrize("name", SIDE)
def test_landings_and_mid_stance_are_where_the_labels_put_them(name):
    p = pose(name)
    side = analyze_side(p)
    landings = np.array([s.t_contact for s in side.steps]) * p.fps
    mids = landings + MID_STANCE * 60.0 / side.cadence_spm * p.fps
    first, last = landings[0] - 2, landings[-1] + 2          # a label before the first full step has nothing to match
    for rater, frames in LABELS[name]["contacts_by_rater"].items():
        inside = [f for f in frames if first <= f <= last]
        assert len(inside) >= 8, rater
        off = [np.min(np.abs(landings - f)) for f in inside]
        assert np.median(off) <= 2 and max(off) <= 3, rater          # the raters are up to 3 frames apart themselves
    for f in LABELS[name]["mid_stance_opus"]:
        assert np.min(np.abs(mids - f)) <= 2, f


@pytest.mark.parametrize("name", SIDE)
def test_bounce_and_lean_match_the_labels(name):
    """The raters differ by up to 2.4 degrees on lean, so its tolerance is wide."""
    p = pose(name)
    got = {e["id"]: e["value"] for e in side_extras(p, analyze_side(p))}
    assert got["bounce"] == pytest.approx(LABELS[name]["bounce"], abs=0.015)
    assert got["lean"] == pytest.approx(LABELS[name]["lean_deg"], abs=1.5)


@pytest.mark.parametrize("name, ok", [("rear_high", True), ("rear_low", True), ("s004", True), ("s006", False)])
def test_rear_clips_are_accepted_or_refused(name, ok):
    """s004 is filmed from behind; in s006 a second person stands beside the treadmill and the tracker mixes their legs up."""
    assert rear_report(pose(name))["ok"] is ok
