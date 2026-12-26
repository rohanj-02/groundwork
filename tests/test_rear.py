"""rear.py: steps and step width from a camera behind the treadmill."""
from __future__ import annotations

import re

import numpy as np
import pytest

from gaitcoach.pose import LM, N_LANDMARKS, PoseSeq
from gaitcoach.rear import LEG_SEEN_FROM_BEHIND, analyze_rear, rear_report

LEG = 300.0


def rear_runner(width=0.08, spm=160.0, fps=60.0, seconds=10.0, shift=0.0, noise=0.0, view="rear", seed=0):
    """A runner seen from behind. width: distance between the two foot lines, in leg lengths (negative: crossed).
    shift moves both feet the same way in the picture, as a camera that is not straight behind does.
    A straight-looking stance leg is drawn as short as real ones look from behind."""
    n = int(fps * seconds)
    t = np.arange(n) / fps
    phase = t * spm / 60.0                                   # one unit per step; mid-stance at whole numbers
    xy = np.full((n, N_LANDMARKS, 2), np.nan)
    hip_y = 500 + 0.05 * LEG * np.cos(2 * np.pi * phase)     # lowest in the picture (largest y) at mid-stance
    for k, (s, sg) in enumerate((("l", -1), ("r", 1))):
        lift = np.clip(np.cos(np.pi * (phase - k)), -1, 1)   # 1 at this leg's mid-stance, -1 at its mid-swing
        up = 0.35 * LEG * (1 - lift) / 2
        foot_x = 360 + sg * width / 2 * LEG + shift * LEG
        for name, x, y in (("hip", 360 + sg * 32, hip_y), ("shoulder", 360 + sg * 60, hip_y - 200),
                           ("knee", 360 + sg * 25, hip_y + 0.5 * LEG), ("ankle", foot_x, 500 + (LEG_SEEN_FROM_BEHIND + 0.05) * LEG - up),
                           ("heel", foot_x, 500 + 1.05 * LEG - up), ("toe", foot_x, 500 + 1.05 * LEG - up)):
            xy[:, LM[f"{s}_{name}"]] = np.c_[np.broadcast_to(x, n), np.broadcast_to(y, n)]
    if view == "front":
        xy[:, :, 0] = 720 - xy[:, :, 0]
    if noise:
        xy += np.random.default_rng(seed).normal(0, noise, xy.shape)
    return PoseSeq(xy=xy, z=np.zeros((n, N_LANDMARKS)), vis=np.isfinite(xy).all(2).astype(float), fps=fps,
                   width=720, height=1280, source="synthetic")


@pytest.mark.parametrize("width", [-0.05, 0.0, 0.04, 0.12])
@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_step_width_and_rate_of_a_known_runner(width, fps):
    a = analyze_rear(rear_runner(width=width, fps=fps, noise=1.0))
    assert a.step_width == pytest.approx(width, abs=0.006)
    assert a.cadence_spm == pytest.approx(160, abs=1)
    assert all(x.side != y.side for x, y in zip(a.steps, a.steps[1:]))


def test_a_camera_off_to_one_side_does_not_change_the_step_width():
    straight, off = analyze_rear(rear_runner()), analyze_rear(rear_runner(shift=0.05))
    assert off.step_width == pytest.approx(straight.step_width, abs=0.002)
    moved = off.steps[3].heel_x * off.leg_px - straight.steps[3].heel_x * straight.leg_px
    assert moved == pytest.approx(0.05 * LEG, abs=1)              # the feet did move in the picture


def test_each_step_is_measured_from_the_line_of_the_other_foot():
    r = rear_report(rear_runner(width=0.08))
    gaps = [s["gap"] for s in r["steps"]]
    assert gaps[0] is None and gaps[-1] is None                  # no step on one side of them
    assert all(g == pytest.approx(0.08, abs=0.01) for g in gaps[1:-1])


@pytest.mark.parametrize("width", [0.0, 0.084, 0.168])
def test_each_landing_has_its_place_on_the_belt_in_heel_widths(width):
    steps = rear_report(rear_runner(width=width, shift=0.05))["steps"]      # the middle line does not depend on the camera
    for s in steps:
        assert s["x"] == pytest.approx((1 if s["side"] == "right" else -1) * width / 0.084 / 2, abs=0.03)


def test_landings_that_vary_are_not_averaged_away():
    p = rear_runner(width=0.084)
    n = [s.frame for s in analyze_rear(p).steps]
    for name in ("heel", "ankle", "toe"):                        # one left landing half a heel width further out
        side = analyze_rear(p).steps[4].side[0]
        p.xy[n[4] - 5:n[4] + 6, LM[f"{side}_{name}"], 0] += (1 if side == "r" else -1) * 0.042 * LEG
    x = [abs(s["x"]) for s in rear_report(p)["steps"]]
    assert x[4] == pytest.approx(1.0, abs=0.03) and x[2] == pytest.approx(0.5, abs=0.03)


def test_the_typical_runner_is_a_real_one_from_the_middle_of_the_reference_runners():
    r = rear_report(rear_runner())
    x = {side: np.array([s["x"] for s in r["typical_steps"] if s["side"] == side]) for side in ("left", "right")}
    assert len(x["left"]) == len(x["right"]) == 16
    typical = next(c for c in r["checks"] if c["id"] == "narrow_steps")["typical_heels"]
    assert np.median(x["right"]) - np.median(x["left"]) == pytest.approx(typical, abs=0.15)
    assert 0.24 < (x["left"].std() + x["right"].std()) / 2 < 0.35       # the middle half of the 327 runners


def test_swapped_left_and_right_labels_do_not_change_the_result():
    p = rear_runner(noise=1.0)
    want = analyze_rear(p)
    for f in np.random.default_rng(1).choice(p.n_frames, p.n_frames // 5, replace=False):
        for j in ("hip", "knee", "ankle", "heel", "toe", "shoulder"):
            a, b = LM[f"l_{j}"], LM[f"r_{j}"]
            p.xy[f, [a, b]] = p.xy[f, [b, a]]
    got = analyze_rear(p)
    assert got.step_width == pytest.approx(want.step_width, abs=0.002)
    assert [s.side for s in got.steps] == [s.side for s in want.steps]


def test_a_front_view_is_refused():
    r = rear_report(rear_runner(view="front"))
    assert not r["ok"] and any("from behind" in x for x in r["reasons"]) and r["items"] == []


def test_short_or_slow_motion_clips_are_refused():
    assert not rear_report(rear_runner(seconds=1.5))["ok"]
    assert not rear_report(rear_runner(spm=60))["ok"]
    assert not rear_report(rear_runner(fps=20.0))["ok"]


def test_steps_that_do_not_alternate_are_refused():
    p = rear_runner()
    p.xy[:, [LM["l_heel"], LM["l_ankle"], LM["l_toe"]], 1] = 400.0    # one foot never comes down
    r = rear_report(p)
    assert not r["ok"] and any("each foot" in x for x in r["reasons"])


def test_nobody_tracked():
    p = rear_runner()
    p.xy[:] = np.nan
    assert not rear_report(p)["ok"]


def test_report_gives_the_numbers():
    r = rear_report(rear_runner(width=0.08), height_cm=175)
    assert r["ok"] and [i["id"] for i in r["items"]] == ["step_rate", "step_width"]
    w = r["items"][1]
    assert w["value"] == pytest.approx(0.08, abs=0.006) and w["cm"] == pytest.approx(0.08 * 0.49 * 175, abs=0.6)
    assert w["typical"][0] < w["typical"][1]
    text = " ".join(i["text"] for i in r["items"]).lower()
    assert "overstrid" not in text and "injur" not in text
    assert "cm" in w and rear_report(rear_runner())["items"][1]["cm"] is None      # no height, no centimetres


@pytest.mark.parametrize("width,words", [(0.0, "almost the same line"), (0.06, "a little"), (0.12, "space between"), (-0.08, "cross")])
def test_step_width_in_words(width, words):
    assert words in rear_report(rear_runner(width=width))["checks"][0]["text"]


# ---------------------------------------------------------------- through the pipeline and the report

def test_a_rear_clip_gets_a_rear_report_and_no_overstriding_verdict():
    from gaitcoach.cli import report_md
    from gaitcoach.pipeline import build_findings
    f, side = build_findings(rear_runner(width=0.0), height_cm=175)
    assert side is None and f["view"] == "front_back" and f["rear"]["ok"]
    assert f["verdict"]["level"] == "inconclusive"               # overstriding still needs a side view
    md = report_md(f)
    assert "Step width" in md and "almost the same line" in md and "Overstriding" in md
    assert "could not be judged" not in md and not re.search(r"\bnan\b", md.lower())


def test_an_unusable_rear_clip_says_why():
    from gaitcoach.cli import report_md
    from gaitcoach.pipeline import build_findings
    f, _ = build_findings(rear_runner(view="front"))
    assert not f["rear"]["ok"]
    assert "front view" in report_md(f)


def test_side_clips_have_no_rear_report():
    from synth import make_runner

    from gaitcoach.pipeline import build_findings
    assert "rear" not in build_findings(make_runner()[0])[0]


def test_rear_frames_show_both_feet(tmp_path):
    import cv2

    from gaitcoach.pipeline import rear_frames
    p = rear_runner(fps=30.0)
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (720, 1280))
    for _ in range(p.n_frames):
        w.write(np.full((1280, 720, 3), 90, np.uint8))
    w.release()
    r = rear_report(p)
    out = rear_frames(video, p, r, tmp_path)
    assert len(out) == 6 and {o["side"] for o in out} == {"left", "right"}
    assert all((tmp_path / o["file"]).stat().st_size > 1000 for o in out)
    assert [o["t"] for o in out] == sorted(o["t"] for o in out)
