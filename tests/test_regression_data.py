"""Regression tests on the real cached clips (Arellano 2015) against golden numbers.

Golden values live in tests/golden/arellano2015.json, each with a tolerance.
To refresh them after an intentional change to the engine:

    .venv/bin/python tests/test_regression_data.py            # show current vs golden
    .venv/bin/python tests/test_regression_data.py --update   # rewrite measured values

--update rewrites the measured "value" fields and landing counts but keeps the
tolerances and the expected verdict sets, which are judgement calls; edit those
by hand (and say why in PROGRESS.md) if a verdict is meant to change.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import CACHE, CLIPS, GOLDEN, need  # noqa: E402

GOLDEN_FILE = GOLDEN / "arellano2015.json"
CLIP_IDS = ["s003", "s004", "s005", "s006"]


def _golden() -> dict:
    return json.loads(GOLDEN_FILE.read_text())


def measure(clip: str, **kw) -> dict:
    """The quantities pinned by the golden file, for one cached clip."""
    from gaitcoach.pipeline import build_findings
    from gaitcoach.pose import PoseSeq

    f, side = build_findings(PoseSeq.load(CACHE / f"{clip}.npz"), **kw)
    out = {"view": f["view"], "gate_ok": f["quality"]["ok"], "level": f["verdict"]["level"],
           "tracked_frames": f["quality"]["metrics"]["tracked_frames"], "n_reasons": len(f["quality"]["reasons"]),
           "cues": sorted(c["id"] for c in f["feedback"]["cues"])}
    if f["summary"]:
        out.update(cadence_spm=f["summary"]["cadence_spm"], landings=f["summary"]["steps"],
                   facing=f["summary"]["facing"], sides_resolved=f["summary"]["sides_resolved"],
                   leg_px=f["summary"]["leg_px"])
    for s in f["verdict"]["signs"]:
        out[f"{s['id']}_median"] = s["median"]
        out[f"{s['id']}_percentile"] = s["percentile"]
    out["_findings"] = f
    return out


def _close(name, got, spec):
    assert got is not None, f"{name}: not measured"
    assert abs(got - spec["value"]) <= spec["tol"], f"{name}: {got:.4g} vs golden {spec['value']} +- {spec['tol']}"


@pytest.fixture(scope="module")
def golden():
    return _golden()


@pytest.fixture(scope="module")
def measured():
    cache = {}

    def get(clip, **kw):
        key = (clip, tuple(sorted(kw.items())))
        if key not in cache:
            need(CACHE / f"{clip}.npz")
            cache[key] = measure(clip, **kw)
        return cache[key]
    return get


pytestmark = pytest.mark.data


def test_golden_file_covers_every_clip(golden):
    assert set(golden["clips"]) == set(CLIP_IDS)


def test_s003_side_view_is_judged(golden, measured):
    g, m = golden["clips"]["s003"], measured("s003")
    assert m["view"] == g["view"] == "side"
    assert m["gate_ok"] is True
    assert m["facing"] == g["facing"] and m["sides_resolved"] == g["sides_resolved"]
    _close("cadence_spm", m["cadence_spm"], g["cadence_spm"])
    assert m["landings"] >= g["landings_min"]
    _close("tracked_frames", m["tracked_frames"], g["tracked_frames"])
    _close("leg_px", m["leg_px"], g["leg_px"])
    _close("reach_ic median", m["reach_ic_median"], g["reach_ic_median"])
    _close("tibia_lr median", m["tibia_lr_median"], g["tibia_lr_median"])
    assert m["reach_ic_percentile"] >= g["reach_ic_percentile_min"]


def test_s003_verdict_with_speed_estimated(golden, measured):
    m = measured("s003")
    assert m["level"] in golden["clips"]["s003"]["levels"]["estimated"]
    assert m["_findings"]["speed"]["speed_ms"] is None
    assert m["level"] != "likely"                      # speed from video is uncertain


def test_s003_verdict_with_treadmill_speed_entered(golden, measured):
    """Arellano 2015 states 3.0 m/s for this clip; height is not published (172 cm assumed)."""
    m = measured("s003", speed_ms=3.0)
    assert m["gate_ok"]
    assert m["level"] in golden["clips"]["s003"]["levels"]["entered_3.0ms"]
    assert m["reach_ic_percentile"] >= golden["clips"]["s003"]["reach_ic_percentile_min"]


@pytest.mark.parametrize("clip", ["s004", "s006"])
def test_rear_views_are_classified_and_refused(golden, measured, clip):
    g, m = golden["clips"][clip], measured(clip)
    assert m["view"] == g["view"] == "front_back"
    assert m["gate_ok"] is False and m["level"] == "inconclusive"
    assert m["cues"] == ["refilm"]
    assert any("side view" in r for r in m["_findings"]["quality"]["reasons"])
    _close("tracked_frames", m["tracked_frames"], g["tracked_frames"])


def test_s005_sprint_is_refused_for_poor_tracking(golden, measured):
    g, m = golden["clips"]["s005"], measured("s005")
    assert m["view"] == g["view"]
    assert m["gate_ok"] is False and m["level"] == "inconclusive"
    assert m["cues"] == ["refilm"]
    _close("tracked_frames", m["tracked_frames"], g["tracked_frames"])
    assert m["tracked_frames"] < 0.80
    assert any("only tracked in" in r for r in m["_findings"]["quality"]["reasons"])


@pytest.mark.parametrize("clip", CLIP_IDS)
def test_real_findings_are_strict_json(measured, clip):
    json.dumps(measured(clip)["_findings"], allow_nan=False)


@pytest.mark.parametrize("clip", CLIP_IDS)
def test_real_reports_render(measured, clip):
    from gaitcoach.cli import report_md
    md = report_md(measured(clip)["_findings"])
    assert md.startswith("# ") and "medical" not in md.lower()


def test_s003_with_frame_rate_overstated_is_refused(measured):
    """Telling the engine the clip is 60 fps (it is 30) doubles every rate, which the gate must catch."""
    from gaitcoach.pipeline import build_findings
    from gaitcoach.pose import PoseSeq

    p = PoseSeq.load(need(CACHE / "s003.npz"))
    p.fps = 2 * p.fps
    f, _ = build_findings(p)
    assert not f["quality"]["ok"], (f["summary"]["cadence_spm"], f["verdict"]["level"])


@pytest.mark.slow
def test_s003_full_video_run_with_key_frames(tmp_path, golden):
    """analyze_video on the real clip using the pose cache: decodes the .mov and cuts landing frames."""
    pytest.importorskip("cv2")
    from gaitcoach import pipeline

    video = need(CLIPS / "arellano2015_s003.mov")
    cache = need(CACHE / "s003.npz")
    f = pipeline.analyze_video(video, tmp_path, pose_cache=cache)
    assert f["video"] == video.name and f["quality"]["ok"]
    _close("cadence_spm", f["summary"]["cadence_spm"], golden["clips"]["s003"]["cadence_spm"])
    assert 1 <= len(f["key_frames"]) <= 6
    for k in f["key_frames"]:
        assert (tmp_path / k["file"]).stat().st_size > 1000
    json.dumps(f, allow_nan=False)


# ---------------------------------------------------------------- golden maintenance

def _update(write: bool) -> None:
    g = _golden()
    for clip in CLIP_IDS:
        if not (CACHE / f"{clip}.npz").exists():
            print(f"{clip}: cache missing, skipped")
            continue
        m = measure(clip)
        entry = g["clips"][clip]
        for key, val in m.items():
            if key.startswith("_"):
                continue
            spec_key = {"reach_ic_median": "reach_ic_median", "tibia_lr_median": "tibia_lr_median"}.get(key, key)
            spec = entry.get(spec_key)
            if isinstance(spec, dict) and "value" in spec:
                print(f"{clip} {spec_key:22s} golden {spec['value']!s:>10}  now {val:.4f}")
                spec["value"] = round(float(val), 4)
            elif key in ("landings",) and key in entry:
                print(f"{clip} {key:22s} golden {entry[key]!s:>10}  now {val}")
                entry[key] = int(val)
            elif key in ("view", "facing", "sides_resolved", "gate_ok") and key in entry and entry[key] != val:
                print(f"{clip} {key:22s} CHANGED {entry[key]} -> {val}  (review!)")
                entry[key] = val
            elif key == "level":
                print(f"{clip} level (estimated speed) now {val}; expected set is kept as is")
    if write:
        GOLDEN_FILE.write_text(json.dumps(g, indent=2) + "\n")
        print(f"wrote {GOLDEN_FILE}")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    _update(write="--update" in sys.argv)
