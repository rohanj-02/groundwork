"""pose.extract with MediaPipe on the real clips: where the time goes, and that speed-ups change nothing.

The reference is the cached pose under tests/fixtures/pose (or data/cache), made by the code before any speed-up.
s006's cache predates a change to the runner locator and no longer matches any version of the code, so it is left out.
"""
import numpy as np
import pytest

from gaitcoach.pipeline import DEFAULT_MODEL, build_findings
from gaitcoach.pose import PoseSeq, extract
from conftest import CACHE, CLIPS, need

pytestmark = [pytest.mark.slow, pytest.mark.data]
CLIPS_CHECKED = ["s003", "s004", "s005"]


@pytest.fixture(scope="module")
def runs():
    need(DEFAULT_MODEL)
    out = {}
    for s in CLIPS_CHECKED:
        timings: dict = {}
        out[s] = extract(need(CLIPS / f"arellano2015_{s}.mov"), DEFAULT_MODEL, timings=timings), timings
    return out


def test_extract_reports_timings(runs):
    pose, t = runs["s003"]
    assert {"setup_s", "decode_s", "pass1_s", "pass2_s", "total_s", "frames", "pass1_frames"} <= set(t)
    assert t["frames"] == pose.n_frames
    assert 0 < t["pass1_frames"] < t["frames"]
    assert all(t[k] > 0 for k in ("setup_s", "decode_s", "pass1_s", "pass2_s"))
    assert pose.throughput_fps == pytest.approx(t["frames"] / t["total_s"])


def _summary(pose):
    f, _ = build_findings(pose, speed_ms=3.0)
    out = {"view": f["view"], "level": f["verdict"]["level"], "ok": f["quality"]["ok"], "steps": len(f["steps"])}
    if f["summary"]:
        out["cadence"] = f["summary"]["cadence_spm"]
    for s in f["verdict"]["signs"]:
        out[s["id"]] = s["median"]
    return out


@pytest.mark.parametrize("clip", CLIPS_CHECKED)
def test_extract_matches_reference_pose(runs, clip):
    pose, _ = runs[clip]
    ref = PoseSeq.load(CACHE / f"{clip}.npz")
    assert pose.xy.shape == ref.xy.shape
    tracked, tracked_ref = np.isfinite(pose.xy[:, 23, 0]).sum(), np.isfinite(ref.xy[:, 23, 0]).sum()
    assert abs(int(tracked) - int(tracked_ref)) <= 0.01 * pose.n_frames
    d = np.linalg.norm(pose.xy - ref.xy, axis=2)
    assert np.median(d[np.isfinite(d)]) <= 1.0
    got, want = _summary(pose), _summary(ref)
    for k in ("view", "level", "ok", "steps"):
        assert got[k] == want[k], k
    if "cadence" in want:
        assert got["cadence"] == pytest.approx(want["cadence"], abs=0.5)
    if "reach_ic" in want:
        assert got["reach_ic"] == pytest.approx(want["reach_ic"], abs=0.01)
    if "tibia_lr" in want:
        assert got["tibia_lr"] == pytest.approx(want["tibia_lr"], abs=0.5)
