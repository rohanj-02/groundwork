"""cli.py: report_md renders every kind of findings; `main` runs analyze/serve without MediaPipe or a port.

report wording belongs to another agent, so these tests check structure: the report renders,
mentions the clip, carries reasons / cues / sources, has no NaN, and has no disclaimer line.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from gaitcoach import cli, pipeline
from gaitcoach import limits as cli_limits
from gaitcoach.pipeline import build_findings
from synth import empty_pose, make_runner

ENTERED = dict(speed_ms=3.0, height_cm=175.0)
CASES = {
    "likely": (dict(gait="treadmill", reach_ic=0.45), ENTERED),
    "possible": (dict(gait="treadmill", reach_ic=0.35), {}),
    "not_detected": (dict(gait="treadmill", reach_ic=0.15), ENTERED),
    "unresolved_sides": (dict(gait="treadmill", swap_blocks=True), {}),
    "refused_front": (dict(view="front"), {}),
    "refused_short": (dict(gait="treadmill", seconds=2.5), {}),
    "refused_slowmo": (dict(gait="treadmill", fps=240.0, stored_fps=30.0), {}),
    "refused_nobody": (None, {}),
}


def _findings(name):
    spec, kw = CASES[name]
    pose = empty_pose() if spec is None else make_runner(source=f"{name}.mp4", **spec)[0]
    return build_findings(pose, **kw)[0]


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    return request.param, _findings(request.param)


def test_report_renders_for_every_kind_of_clip(case):
    name, f = case
    md = cli.report_md(f)
    assert isinstance(md, str) and md.startswith("# ")
    assert f["video"] in md.splitlines()[0]
    assert "medical" not in md.lower()
    assert not re.search(r"\b(nan|inf|None|null)\b", md, flags=re.I)
    assert f["feedback"]["summary"] in md


def test_report_after_json_round_trip(case):
    """The web app and findings.json carry JSON, so the report must render from it too."""
    _, f = case
    g = json.loads(json.dumps(f, allow_nan=False))
    assert cli.report_md(g) == cli.report_md(f)


def test_report_lists_reasons_cues_and_sources(case):
    name, f = case
    md = cli.report_md(f)
    for r in f["quality"]["reasons"]:
        assert r in md
    for c in f["feedback"]["cues"]:
        assert c["text"] in md
    for cit in f["rule"]["citations"].values():
        assert cit in md
    if f["verdict"]["signs"]:
        for s in f["verdict"]["signs"]:
            assert s["label"] in md
        assert "|" in md                                     # measurements table
    else:
        assert not any(line.startswith("|") for line in md.splitlines())


def test_judged_report_states_cadence_and_speed_source():
    f = _findings("possible")
    md = cli.report_md(f)
    assert f"{f['summary']['cadence_spm']:.0f}" in md
    assert f["speed"]["source"] in md


# ---------------------------------------------------------------- main

@pytest.fixture
def fake_extract(monkeypatch):
    calls = []

    def fake(video, model, capture_fps=None):
        calls.append({"video": Path(video), "capture_fps": capture_fps})
        stored = 30.0 if "slowmo" in Path(video).name else None
        return make_runner(gait="treadmill", reach_ic=0.33, fps=240.0 if stored else 60.0, stored_fps=stored,
                           source=str(video))[0]
    monkeypatch.setattr(pipeline, "extract", fake)
    return calls


def test_main_analyze_writes_findings_and_report(tmp_path, fake_extract, capsys):
    stat_before = os.fstat(2)
    rc = cli.main(["analyze", str(tmp_path / "a.mp4"), str(tmp_path / "b.mov"), "--out", str(tmp_path / "out"),
                   "--speed", "3.0", "--height", "180"])
    assert rc == 0
    assert [c["video"].name for c in fake_extract] == ["a.mp4", "b.mov"]
    for stem in ("a", "b"):
        d = tmp_path / "out" / stem
        f = json.loads((d / "findings.json").read_text())
        assert f["quality"]["ok"] and f["speed"]["speed_ms"] == 3.0
        report = (d / "report.md").read_text()
        assert f["feedback"]["summary"] in report and "medical" not in report.lower()
    out = capsys.readouterr().out
    assert "[a.mp4]" in out and "[b.mov]" in out and "report.md" in out
    # stderr is silenced during extraction and must be restored afterwards
    assert os.fstat(2).st_ino == stat_before.st_ino


def test_main_findings_json_is_strict(tmp_path, fake_extract):
    cli.main(["analyze", str(tmp_path / "c.mp4"), "--out", str(tmp_path / "o")])
    text = (tmp_path / "o" / "c" / "findings.json").read_text()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_main_forwards_capture_fps(tmp_path, fake_extract):
    cli.main(["analyze", str(tmp_path / "slowmo.mov"), "--capture-fps", "240", "--out", str(tmp_path / "o")])
    assert fake_extract[0]["capture_fps"] == 240.0


def test_main_requires_a_command():
    with pytest.raises(SystemExit):
        cli.main([])
    with pytest.raises(SystemExit):
        cli.main(["analyze"])


def test_main_serve_hands_options_to_the_web_server(monkeypatch):
    seen = []
    import gaitcoach.web as web
    monkeypatch.setattr(web, "serve", lambda host, port, llm: seen.append((host, port, llm)))
    assert cli.main(["serve", "--port", "9999", "--llm", "llama3.1:8b"]) == 0
    assert [(h, p, c.label) for h, p, c in seen] == [("127.0.0.1", 9999, "ollama:llama3.1:8b")]
    cli.main(["serve"])
    assert seen[-1] == ("127.0.0.1", 8642, None)


@pytest.mark.parametrize("flag,value", [
    ("--speed", "0"), ("--speed", "-3"), ("--speed", "50"), ("--speed", "nan"),
    ("--height", "1.72"), ("--height", "0"), ("--height", "-170"),
    ("--capture-fps", "0"), ("--capture-fps", "5"),
])
def test_main_rejects_implausible_numbers(tmp_path, fake_extract, capsys, flag, value):
    """Height in metres, a negative speed or a zero frame rate must stop with a message, not give a verdict."""
    with pytest.raises(SystemExit) as e:
        cli.main(["analyze", str(tmp_path / "a.mp4"), flag, value, "--out", str(tmp_path / "o")])
    assert e.value.code == 2
    assert fake_extract == []
    assert flag in capsys.readouterr().err


def test_main_accepts_the_same_ranges_as_the_web_app(tmp_path, fake_extract):
    for speed, height, fps in (("1", "120", "24"), ("8", "220", "1000")):
        assert cli.main(["analyze", str(tmp_path / "a.mp4"), "--speed", speed, "--height", height,
                         "--capture-fps", fps, "--out", str(tmp_path / "o")]) == 0
    assert web_ranges() == (cli_limits.SPEED_MS, cli_limits.HEIGHT_CM, cli_limits.CAPTURE_FPS)


def web_ranges():
    from gaitcoach import web
    h = web.Handler.__new__(web.Handler)
    lo = h._params({"speed": ["1"], "height": ["120"], "fps": ["24"]})
    hi = h._params({"speed": ["8"], "height": ["220"], "fps": ["1000"]})
    out = h._params({"speed": ["0.99"], "height": ["119"], "fps": ["23"]})
    assert None not in lo.values() and None not in hi.values() and set(out.values()) == {None}
    return ((lo["speed_ms"], hi["speed_ms"]), (lo["height_cm"], hi["height_cm"]),
            (lo["capture_fps"], hi["capture_fps"]))


def test_main_reports_unusable_input_in_one_line_and_carries_on(tmp_path, monkeypatch, capsys):
    from gaitcoach.pose import InputError

    def fake(video, model, capture_fps=None):
        if Path(video).name == "bad.mov":
            raise InputError("this file could not be read as a video")
        return make_runner(gait="treadmill", source=str(video))[0]
    monkeypatch.setattr(pipeline, "extract", fake)
    rc = cli.main(["analyze", str(tmp_path / "bad.mov"), str(tmp_path / "good.mov"), "--out", str(tmp_path / "o")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "bad.mov: this file could not be read as a video" in err and "Traceback" not in err
    assert (tmp_path / "o" / "good" / "report.md").is_file()


def test_cli_says_where_it_looked_for_a_missing_pose_model(tmp_path, monkeypatch, capsys):
    from gaitcoach import pose
    missing = tmp_path / "models" / "pose_landmarker_heavy.task"
    monkeypatch.setattr(pipeline, "extract", lambda video, model, capture_fps=None: pose.extract(video, missing))
    (tmp_path / "a.mov").write_bytes(b"x")
    rc = cli.main(["analyze", str(tmp_path / "a.mov"), "--out", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc == 1 and "pose model not found" in err and str(missing) in err and "Traceback" not in err


def test_report_is_written_even_if_a_summary_holds_a_lone_surrogate(tmp_path, monkeypatch):
    """Defence in depth: the checker rejects such text, but the report write must not crash the run if one slips by."""
    real = pipeline.analyze_video

    def with_surrogate(*a, **k):
        f = real(*a, **k)
        f["feedback"]["summary"] += " \ud83d"
        return f
    monkeypatch.setattr(pipeline, "analyze_video", with_surrogate)
    monkeypatch.setattr(pipeline, "extract", lambda video, model, capture_fps=None:
                        make_runner(gait="treadmill", source=str(video))[0])
    (tmp_path / "a.mov").write_bytes(b"x")
    assert cli.main(["analyze", str(tmp_path / "a.mov"), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "a" / "report.md").is_file()
