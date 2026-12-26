"""pipeline.py: build_findings schema and JSON safety, _clean, analyze_video plumbing, key_frames.

MediaPipe is never run: analyze_video is driven from a pose cache or a patched `extract`.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gaitcoach import pipeline
from gaitcoach.pipeline import _clean, analyze_video, build_findings, key_frames
from gaitcoach.pose import PoseSeq
from gaitcoach.side import Step
from synth import empty_pose, make_runner

TOP_KEYS = {"video", "view", "quality", "frame", "summary", "steps", "speed", "verdict", "rule", "feedback"}
VERDICT_KEYS = {"rule", "title", "level", "signs", "notes"}
SIGN_KEYS = {"id", "label", "unit", "median", "q25", "q75", "n", "by_leg", "percentile", "percentile_range",
             "reference", "evidence_tier", "speed_outside_reference"}
SUMMARY_KEYS = {"cadence_spm", "steps", "facing", "rhythm_scatter_ms", "sides_resolved", "leg_px"}
SPEED_KEYS = {"source", "speed_ms", "ll_per_s", "low", "high"}
FEEDBACK_KEYS = {"summary", "source", "rejected", "cues"}
CUE_KEYS = {"id", "text", "evidence_tier", "citations"}


# ---------------------------------------------------------------- _clean

def test_clean_replaces_non_finite_numbers_with_none():
    x = {"a": float("nan"), "b": [1.0, float("inf"), -float("inf")], "c": (np.float64("nan"), np.float32(2.5)),
         "d": {"e": np.int64(3), "f": np.bool_(True), "g": "text", "h": None, "i": True, "j": 7}}
    y = _clean(x)
    assert y == {"a": None, "b": [1.0, None, None], "c": [None, 2.5],
                 "d": {"e": 3, "f": True, "g": "text", "h": None, "i": True, "j": 7}}
    assert type(y["d"]["e"]) is int and type(y["d"]["f"]) is bool and type(y["c"][1]) is float
    json.dumps(y, allow_nan=False)


def test_clean_does_not_modify_its_input():
    x = {"a": [float("nan")]}
    _clean(x)
    assert math.isnan(x["a"][0])


def test_clean_leaves_arrays_alone():
    """Current behaviour: numpy arrays are not converted (build_findings never puts one in findings)."""
    arr = np.array([1.0, np.nan])
    assert _clean({"a": arr})["a"] is arr


# ---------------------------------------------------------------- build_findings schema

@pytest.fixture(scope="module")
def ok_findings():
    f, side = build_findings(make_runner(gait="treadmill", reach_ic=0.33, source="clips/run 1.mp4")[0],
                             speed_ms=3.0, height_cm=175.0)
    return f, side


@pytest.fixture(scope="module")
def refused_findings():
    return build_findings(make_runner(view="front", source="/abs/path/rear.mov")[0])


def test_ok_findings_schema(ok_findings, rule):
    f, side = ok_findings
    assert TOP_KEYS <= set(f)
    assert f["quality"]["ok"] and f["view"] == "side"
    assert f["video"] == "run 1.mp4"
    assert set(f["frame"]) == {"width", "height", "fps"}
    assert VERDICT_KEYS <= set(f["verdict"])
    assert f["verdict"]["rule"] == rule["id"] == "overstride"
    assert [s["id"] for s in f["verdict"]["signs"]] == [s["id"] for s in rule["signs"]]
    for s in f["verdict"]["signs"]:
        assert SIGN_KEYS <= set(s)
        assert set(s["reference"]) >= {"25", "50", "75"}
    assert SUMMARY_KEYS | {"cadence_reference"} <= set(f["summary"])
    assert SPEED_KEYS <= set(f["speed"])
    assert FEEDBACK_KEYS <= set(f["feedback"])
    for c in f["feedback"]["cues"]:
        assert CUE_KEYS <= set(c)
    assert {"thresholds_note", "signs", "citations", "reference"} <= set(f["rule"])
    refs = f["rule"]["reference"]
    refs = refs if isinstance(refs, list) else [refs]
    assert refs and all({"source", "population", "method"} <= set(r) for r in refs)
    assert side is not None and len(f["steps"]) == len(side.steps)
    step_fields = {fl.name for fl in dataclasses.fields(Step)}
    assert all(set(s) == step_fields for s in f["steps"])
    json.dumps(f, allow_nan=False)


def test_refused_findings_schema(refused_findings):
    f, side = refused_findings
    assert TOP_KEYS <= set(f)
    assert side is None
    assert f["view"] == "front_back" and not f["quality"]["ok"]
    assert f["video"] == "rear.mov"
    assert f["summary"] is None and f["steps"] == [] and f["speed"] is None
    assert f["verdict"]["level"] == "inconclusive" and f["verdict"]["signs"] == []
    assert FEEDBACK_KEYS <= set(f["feedback"])
    assert [c["id"] for c in f["feedback"]["cues"]] == ["refilm"]
    json.dumps(f, allow_nan=False)


def test_refused_side_view_keeps_partial_summary():
    """A side clip refused for length still reports what was measured."""
    f, side = build_findings(make_runner(gait="treadmill", seconds=2.5)[0])
    assert not f["quality"]["ok"] and side is not None
    assert SUMMARY_KEYS <= set(f["summary"]) and "cadence_reference" not in f["summary"]
    assert len(f["steps"]) == f["summary"]["steps"] > 0
    json.dumps(f, allow_nan=False)


@pytest.mark.parametrize("pose", [empty_pose(), empty_pose(n=0), empty_pose(n=1, fps=60.0)],
                         ids=["nobody", "no_frames", "one_frame"])
def test_degenerate_poses_give_strict_json(pose):
    f, side = build_findings(pose)
    assert f["verdict"]["level"] == "inconclusive"
    assert f["view"] == "unknown" and side is None
    json.dumps(f, allow_nan=False)


def test_quality_metrics_become_null_not_nan():
    f, _ = build_findings(make_runner(gait="treadmill", seconds=1.5)[0])
    assert f["quality"]["metrics"]["cadence_spm"] is None
    json.dumps(f, allow_nan=False)


def test_build_findings_does_not_modify_the_pose():
    pose = make_runner(gait="treadmill", drop_frac=0.1)[0]
    before = pose.xy.copy()
    build_findings(pose, speed_ms=3.0)
    np.testing.assert_array_equal(pose.xy, before)


def test_llm_wording_is_plumbed_through(monkeypatch, rule):
    seen = {}

    def fake(findings, rule_, model):
        seen["model"] = model
        seen["has_verdict"] = "verdict" in findings and "feedback" not in findings
        return {"summary": "Short note.", "cue_ids": ["cadence_up"], "source": f"ollama:{model}", "rejected": [["x"]]}
    monkeypatch.setattr(pipeline.fb, "ollama_feedback", fake)
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.45)[0], speed_ms=3.0, llm_model="m:1")
    assert seen == {"model": "m:1", "has_verdict": True}
    assert f["feedback"]["source"] == "ollama:m:1" and f["feedback"]["summary"] == "Short note."
    assert f["feedback"]["rejected"] == [["x"]]
    cue = {c["id"]: c for c in rule["cues"]}["cadence_up"]
    assert f["feedback"]["cues"] == [{"id": "cadence_up", "text": cue["text"], "evidence_tier": cue["evidence_tier"],
                                      "citations": cue["citations"]}]


# ---------------------------------------------------------------- analyze_video without MediaPipe

def _no_extract(*a, **k):
    raise AssertionError("MediaPipe extraction must not run in this test")


def test_analyze_video_from_pose_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "extract", _no_extract)
    cache = tmp_path / "cache" / "clip.npz"
    cache.parent.mkdir()
    make_runner(gait="treadmill", source="old/name.mov")[0].save(cache)
    stages = []
    f = analyze_video(tmp_path / "videos" / "clip.mp4", tmp_path / "out", speed_ms=3.0, height_cm=180.0,
                      pose_cache=cache, progress=stages.append)
    assert (tmp_path / "out").is_dir()
    assert f["video"] == "clip.mp4"                      # source replaced by the video being analysed
    assert f["quality"]["ok"] and f["speed"]["speed_ms"] == 3.0
    assert f["key_frames"] == []                         # the video file does not exist, so no frames are cut
    assert stages[0].lower().startswith("loading") and len(stages) >= 2
    json.dumps(f, allow_nan=False)


def test_analyze_video_capture_fps_overrides_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "extract", _no_extract)
    cache = tmp_path / "slowmo.npz"
    make_runner(gait="treadmill", fps=240.0, stored_fps=30.0)[0].save(cache)
    refused = analyze_video(tmp_path / "slowmo.mov", tmp_path / "o1", pose_cache=cache)
    assert not refused["quality"]["ok"]
    fixed = analyze_video(tmp_path / "slowmo.mov", tmp_path / "o2", pose_cache=cache, capture_fps=240.0)
    assert fixed["quality"]["ok"] and fixed["frame"]["fps"] == 240.0
    assert abs(fixed["summary"]["cadence_spm"] - 170.0) < 1.0


def test_analyze_video_extracts_once_then_uses_the_cache(tmp_path, monkeypatch):
    calls = []

    def fake_extract(video, model, capture_fps=None):
        calls.append((Path(video).name, capture_fps))
        return make_runner(gait="treadmill", source=str(video))[0]
    monkeypatch.setattr(pipeline, "extract", fake_extract)
    cache = tmp_path / "c" / "x.npz"
    f1 = analyze_video(tmp_path / "x.mp4", tmp_path / "out", pose_cache=cache, capture_fps=60.0)
    assert calls == [("x.mp4", 60.0)] and cache.exists()
    f2 = analyze_video(tmp_path / "x.mp4", tmp_path / "out", pose_cache=cache)
    assert len(calls) == 1
    assert f1["verdict"]["level"] == f2["verdict"]["level"]


def test_analyze_video_llm_path_replaces_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "extract", lambda v, m, c=None: make_runner(gait="treadmill", reach_ic=0.4)[0])
    monkeypatch.setattr(pipeline.fb, "ollama_feedback",
                        lambda f, r, m: {"summary": "Note.", "cue_ids": ["land_under"], "source": "ollama:" + m})
    stages = []
    f = analyze_video(tmp_path / "v.mp4", tmp_path / "o", speed_ms=3.0, llm_model="tiny", progress=stages.append)
    assert f["feedback"]["source"] == "ollama:tiny" and [c["id"] for c in f["feedback"]["cues"]] == ["land_under"]
    assert f["feedback"]["rejected"] == []
    assert any("feedback" in s.lower() for s in stages)


# ---------------------------------------------------------------- key_frames on a generated video

def _write_video(path: Path, pose: PoseSeq) -> Path:
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), pose.fps, (pose.width, pose.height))
    if not w.isOpened():
        pytest.skip("OpenCV cannot write mp4v here")
    for i in range(pose.n_frames):
        w.write(np.full((pose.height, pose.width, 3), 40 + (i % 50), np.uint8))
    w.release()
    return path


def test_key_frames_cut_annotated_landings(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pose, _ = make_runner(gait="treadmill", fps=30.0, leg_px=150.0)
    side = build_findings(pose)[1]
    video = _write_video(tmp_path / "clip.mp4", pose)
    out = key_frames(video, pose, side, tmp_path, n=4)
    assert 1 <= len(out) <= 4
    assert [k["t"] for k in out] == sorted(k["t"] for k in out)
    for k in out:
        assert set(k) == {"file", "t", "side", "reach_ic", "step"}
        img = cv2.imread(str(tmp_path / k["file"]))
        assert img is not None and img.size > 0
    json.dumps(_clean(out), allow_nan=False)


def test_key_frames_nothing_to_cut(tmp_path):
    pose, _ = make_runner(gait="treadmill")
    side = build_findings(pose)[1]
    side.steps = [dataclasses.replace(s, reach_ic=float("nan")) for s in side.steps]
    assert key_frames(tmp_path / "missing.mp4", pose, side, tmp_path) == []


def test_analyze_video_end_to_end_with_frames(tmp_path, monkeypatch):
    pose, _ = make_runner(gait="treadmill", fps=30.0, leg_px=150.0)
    video = _write_video(tmp_path / "clip.mp4", pose)
    cache = tmp_path / "clip.npz"
    pose.save(cache)
    monkeypatch.setattr(pipeline, "extract", _no_extract)
    f = analyze_video(video, tmp_path / "out", pose_cache=cache)
    assert f["key_frames"] and all((tmp_path / "out" / k["file"]).is_file() for k in f["key_frames"])
    json.dumps(f, allow_nan=False)
