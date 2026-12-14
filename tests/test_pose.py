"""pose.py: the PoseSeq container, its .npz round trip and the runner locator. MediaPipe is never run."""
import numpy as np
import pytest

from gaitcoach.pose import LM, N_LANDMARKS, InputError, PoseSeq, _hip, _span, extract, locate_runner
from synth import empty_pose, make_runner


def test_landmark_table_matches_mediapipe_indices():
    assert N_LANDMARKS == 33
    assert LM["nose"] == 0
    assert (LM["l_hip"], LM["r_hip"], LM["l_ankle"], LM["r_ankle"], LM["l_toe"], LM["r_toe"]) == (23, 24, 27, 28, 31, 32)
    assert all(0 <= i < N_LANDMARKS for i in LM.values())
    assert len(set(LM.values())) == len(LM)


def test_n_frames_t_pt_and_v():
    p, _ = make_runner(fps=50.0, seconds=2.0)
    assert p.n_frames == 100 == p.xy.shape[0]
    assert p.t[0] == 0.0 and p.t[-1] == pytest.approx(99 / 50.0)
    assert np.all(np.diff(p.t) > 0)
    ank = p.pt("l_ankle")
    assert ank.shape == (100, 2)
    assert np.array_equal(ank, p.xy[:, 27, :])
    assert p.v("r_toe").shape == (100,)
    with pytest.raises(KeyError):
        p.pt("tail")


def test_pt_returns_a_view_into_xy():
    """Engine code relies on pt() reflecting edits to xy (the tests do too)."""
    p, _ = make_runner(seconds=1.0)
    p.xy[:, LM["l_hip"], 0] += 5.0
    assert np.allclose(p.pt("l_hip")[:, 0], p.xy[:, LM["l_hip"], 0])


@pytest.mark.parametrize("kw", [
    {},
    {"drop_frac": 0.2, "gap_len": 3},          # NaN rows must survive the round trip
    {"fps": 29.97002997},                       # non-integer frame rates
])
def test_save_load_round_trip(tmp_path, kw):
    p, _ = make_runner(seconds=2.0, **kw)
    p.source = "data/clips/some clip ünïcode.mov"
    p.throughput_fps = 31.5
    path = tmp_path / "pose.npz"
    p.save(path)
    q = PoseSeq.load(path)
    np.testing.assert_array_equal(q.xy, p.xy)
    np.testing.assert_array_equal(q.z, p.z)
    np.testing.assert_array_equal(q.vis, p.vis)
    assert q.fps == p.fps and isinstance(q.fps, float)
    assert (q.width, q.height) == (p.width, p.height) and isinstance(q.width, int)
    assert q.source == p.source and isinstance(q.source, str)
    assert q.throughput_fps == pytest.approx(31.5)
    assert q.n_frames == p.n_frames


def test_load_does_not_need_pickle(tmp_path):
    """Pose caches are loaded with allow_pickle=False, so a cache cannot run code."""
    p = empty_pose(n=5)
    path = tmp_path / "e.npz"
    p.save(path)
    q = PoseSeq.load(path)
    assert q.n_frames == 5 and np.isnan(q.xy).all()


def test_save_appends_npz_suffix_like_numpy(tmp_path):
    """np.savez adds .npz when missing; callers (pipeline cache) always pass .npz paths."""
    p = empty_pose(n=3)
    p.save(tmp_path / "noext")
    assert (tmp_path / "noext.npz").exists()


def _person(hip_x, hip_y, span, ankle_dy=0.0, vis=1.0):
    xy = np.full((N_LANDMARKS, 2), np.nan)
    xy[:, 0] = hip_x + np.linspace(-20, 20, N_LANDMARKS)
    xy[:, 1] = hip_y
    xy[LM["nose"], 1] = hip_y - 0.5 * span
    for s in "lr":
        xy[LM[f"{s}_hip"]] = [hip_x, hip_y]
        xy[LM[f"{s}_ankle"]] = [hip_x, hip_y + 0.5 * span + (ankle_dy if s == "l" else -ankle_dy)]
    return xy, np.zeros(N_LANDMARKS), np.full(N_LANDMARKS, vis)


def test_locate_runner_prefers_moving_legs_over_a_bystander():
    samples = []
    for i in range(12):
        runner = _person(300, 200, 200, ankle_dy=30 * np.sin(i))      # legs move
        bystander = _person(650, 220, 260)                              # bigger but still
        samples.append([bystander, runner])
    box, hip, span = locate_runner(samples, 853, 480)
    assert abs(hip[0] - 300) < 1 and abs(hip[1] - 200) < 1
    x0, y0, x1, y1 = box
    assert x0 <= 300 <= x1 and 0 <= x0 < x1 <= 853 and 0 <= y0 < y1 <= 480
    assert x1 < 650                                                     # the bystander is outside the box


def test_locate_runner_none_when_nobody_or_too_few_sightings():
    assert locate_runner([[] for _ in range(10)], 640, 480) is None
    two = [[_person(300, 200, 200, ankle_dy=20)], [_person(300, 200, 200, ankle_dy=-20)]] + [[] for _ in range(8)]
    assert locate_runner(two, 640, 480) is None


def test_hip_and_span_helpers():
    xy, _, _ = _person(100, 50, 80)
    assert np.allclose(_hip(xy), [100, 50])
    assert _span(xy) == pytest.approx(80.0)


# ---------------------------------------------------------------- extract: input problems, before MediaPipe runs

def test_extract_names_a_missing_model(tmp_path):
    video = tmp_path / "clip.mov"
    video.write_bytes(b"x")
    with pytest.raises(InputError, match="pose model not found.*README"):
        extract(video, tmp_path / "missing.task")


def test_extract_says_when_the_video_does_not_exist(tmp_path):
    model = tmp_path / "pose.task"
    model.write_bytes(b"x")
    with pytest.raises(InputError, match="no such file"):
        extract(tmp_path / "nope.mov", model)


def test_extract_says_when_a_file_is_not_a_readable_video(tmp_path):
    model, video = tmp_path / "pose.task", tmp_path / "notes.mov"
    model.write_bytes(b"x")
    video.write_text("not a video")
    with pytest.raises(InputError, match="could not be read as a video") as e:
        extract(video, model)
    assert str(tmp_path) not in str(e.value)          # the web app shows this text; no server paths in it


# ---------------------------------------------------------------- pass-1 back-pressure (cycle-1 review, finding 8)

def test_back_pressure_waits_without_spinning(monkeypatch):
    """Waiting for room in the queue blocks on unfinished work only: finished futures used to make wait() return at
    once, so the loop spun on one core for the whole of pass 1."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from gaitcoach import pose
    calls = []
    real_wait = pose.wait

    def counted(fs, **kw):
        calls.append(len(fs))
        return real_wait(fs, **kw)
    monkeypatch.setattr(pose, "wait", counted)
    workers, n, limit = 4, 60, 8
    inflight: set = set()
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(n):
            inflight.add(pool.submit(time.sleep, 0.01))
            inflight = pose._keep_at_most(inflight, limit)
            assert len(inflight) <= limit
            assert sum(not f.done() for f in inflight) <= limit
    assert len(calls) <= n                     # at most one wait per submission (the spinning loop made thousands)


# ---------------------------------------------------------------- the missing-model message (finding 9)

def test_a_missing_model_is_named_without_its_absolute_path(tmp_path):
    video = tmp_path / "clip.mov"
    video.write_bytes(b"x")
    missing = tmp_path / "home" / "someuser" / "groundwork" / "models" / "pose_landmarker_heavy.task"
    with pytest.raises(InputError, match="pose model not found.*README") as e:
        extract(video, missing)
    assert str(tmp_path) not in str(e.value) and "someuser" not in str(e.value)  # the web app shows this text
    assert "pose_landmarker_heavy.task" in str(e.value)
    assert e.value.where == str(missing)                                         # for the CLI to show


def test_the_default_model_is_named_relative_to_the_repo():
    from gaitcoach.pipeline import DEFAULT_MODEL
    from gaitcoach.pose import _shown_path
    assert _shown_path(DEFAULT_MODEL) == "models/pose_landmarker_heavy.task"
