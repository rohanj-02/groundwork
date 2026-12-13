"""web.py: the HTTP handler and job runner, driven through a fake socket.

Binding a port is blocked in the sandbox, so each request is parsed by the real
BaseHTTPRequestHandler from an in-memory socket. Jobs run on the module's
worker thread; MediaPipe is replaced by a pose cache or a patched `extract`.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from gaitcoach import pipeline, web
from synth import make_runner


class FakeSocket:
    def __init__(self, raw: bytes):
        self._in = io.BytesIO(raw)
        self.sent = bytearray()

    def makefile(self, mode, bufsize=-1):
        assert "r" in mode
        return self._in

    def sendall(self, b):
        self.sent += bytes(b)


class Response:
    def __init__(self, raw: bytes):
        head, _, self.body = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        self.status = int(lines[0].split()[1])
        self.headers = {k.lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:])}

    def json(self):
        return json.loads(self.body, parse_constant=lambda c: pytest.fail(f"non-standard JSON {c}"))


def request(method: str, path: str, body: bytes = b"", headers: dict | None = None) -> Response:
    h = {"Host": "localhost", "Connection": "close"}
    if body or method == "POST":
        h["Content-Length"] = str(len(body))
    h.update(headers or {})
    raw = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n"
    sock = FakeSocket(raw.encode() + body)
    web.Handler(sock, ("127.0.0.1", 50000), None)
    return Response(bytes(sock.sent))


def wait_for_jobs():
    """The pool has one worker, so a no-op submitted now finishes after every earlier job."""
    web._pool.submit(lambda: None).result(timeout=60)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Point the server at a temporary repo layout with one sample clip and its pose cache."""
    jobs, clips, cache = tmp_path / "out" / "web", tmp_path / "clips", tmp_path / "cache"
    for d in (jobs, clips, cache):
        d.mkdir(parents=True)
    monkeypatch.setattr(web, "JOBS_DIR", jobs)
    monkeypatch.setattr(web, "CLIPS_DIR", clips)
    monkeypatch.setattr(web, "CACHE_DIR", cache)
    monkeypatch.setattr(web, "_jobs", {})
    monkeypatch.setattr(web, "_llm", None)
    (clips / "demo_s123.mov").write_bytes(b"not really a video")
    (clips / "notes.txt").write_text("ignore me")
    make_runner(gait="treadmill", reach_ic=0.33)[0].save(cache / "s123.npz")

    def no_extract(*a, **k):
        raise AssertionError("MediaPipe must not run")
    monkeypatch.setattr(pipeline, "extract", no_extract)
    yield tmp_path
    wait_for_jobs()


# ---------------------------------------------------------------- helpers

@pytest.mark.parametrize("raw,expected", [("3.5", 3.5), ("1", 1.0), ("8", 8.0), ("0.5", None), ("9", None),
                                          ("abc", None), ("", None), ("nan", None), ("inf", None)])
def test_num_parses_and_bounds(raw, expected):
    assert web._num({"speed": [raw]}, "speed", 1.0, 8.0) == expected


def test_num_missing_key():
    assert web._num({}, "speed", 1.0, 8.0) is None


def test_params_ranges():
    h = web.Handler.__new__(web.Handler)
    assert h._params({"speed": ["3"], "height": ["175"], "fps": ["240"]}) == \
        {"speed_ms": 3.0, "height_cm": 175.0, "capture_fps": 240.0}
    assert h._params({"speed": ["30"], "height": ["50"], "fps": ["10"]}) == \
        {"speed_ms": None, "height_cm": None, "capture_fps": None}


# ---------------------------------------------------------------- GET

def test_index_page(site):
    r = request("GET", "/")
    assert r.status == 200 and r.headers["content-type"].startswith("text/html")
    assert b"<html" in r.body.lower() and int(r.headers["content-length"]) == len(r.body)
    assert r.headers["cache-control"] == "no-store"


def test_samples_lists_only_videos(site):
    r = request("GET", "/api/samples")
    assert r.status == 200 and r.json() == {"samples": ["demo_s123.mov"], "llm": None, "llm_hosted": False}


def test_samples_without_clips_dir(site, monkeypatch):
    monkeypatch.setattr(web, "CLIPS_DIR", site / "nowhere")
    assert request("GET", "/api/samples").json()["samples"] == []


@pytest.mark.parametrize("path", ["/nothing", "/api", "/api/jobs", "/api/jobs/x/y", "/jobs/abc/landing_0.png",
                                  "/jobs/abc/missing.jpg", "/jobs/a b/x.jpg"])
def test_unknown_paths_are_404(site, path):
    r = request("GET", path.replace(" ", "%20"))
    assert r.status == 404


def test_unknown_job_is_404_with_empty_object(site):
    r = request("GET", "/api/jobs/doesnotexist")
    assert r.status == 404 and r.json() == {}


def test_landing_frames_are_served(site):
    d = web.JOBS_DIR / "abc123"
    d.mkdir()
    (d / "landing_0.jpg").write_bytes(b"\xff\xd8jpeg")
    r = request("GET", "/jobs/abc123/landing_0.jpg")
    assert r.status == 200 and r.headers["content-type"] == "image/jpeg" and r.body == b"\xff\xd8jpeg"


@pytest.mark.parametrize("path", ["/jobs/../private.jpg", "/jobs/%2E%2E/private.jpg", "/jobs/./private.jpg"])
def test_jpeg_route_does_not_escape_the_jobs_directory(site, path):
    (web.JOBS_DIR.parent / "private.jpg").write_bytes(b"secret")
    r = request("GET", path)
    assert r.status == 404


def test_sample_route_rejects_parent_directory(site):
    r = request("POST", "/api/analyze_sample?clip=..")
    assert r.status == 404


# ---------------------------------------------------------------- POST: samples

def test_analyze_sample_runs_from_the_pose_cache(site):
    r = request("POST", "/api/analyze_sample?clip=demo_s123.mov&speed=3.0&height=175")
    assert r.status == 200
    job = r.json()["job"]
    assert len(job) == 12
    wait_for_jobs()
    j = request("GET", f"/api/jobs/{job}")
    assert j.status == 200
    body = j.json()
    assert body["status"] == "done", body.get("error")
    assert body["video"] == "demo_s123.mov"
    f = body["findings"]
    assert f["quality"]["ok"] and f["speed"]["speed_ms"] == 3.0
    saved = json.loads((web.JOBS_DIR / job / "findings.json").read_text())
    assert saved["verdict"]["level"] == f["verdict"]["level"]


@pytest.mark.parametrize("clip", ["nope.mov", "../clips/demo_s123.mov", "", "notes.txt/.."])
def test_analyze_sample_rejects_unknown_or_unsafe_names(site, clip):
    r = request("POST", f"/api/analyze_sample?clip={clip}")
    assert r.status == 404 and r.json() == {"error": "unknown sample"}


def test_sample_without_cache_runs_extraction(site, monkeypatch):
    (web.CLIPS_DIR / "other.mp4").write_bytes(b"x")
    seen = []

    def fake(video, model, capture_fps=None):
        seen.append((Path(video).name, capture_fps))
        return make_runner(gait="treadmill", source=str(video))[0]
    monkeypatch.setattr(pipeline, "extract", fake)
    job = request("POST", "/api/analyze_sample?clip=other.mp4&fps=60").json()["job"]
    wait_for_jobs()
    assert seen == [("other.mp4", 60.0)]
    assert request("GET", f"/api/jobs/{job}").json()["status"] == "done"


def test_failed_job_reports_the_error(site, monkeypatch, capsys):
    (web.CLIPS_DIR / "broken.mp4").write_bytes(b"x")

    def boom(*a, **k):
        raise ValueError("no runner found")
    monkeypatch.setattr(pipeline, "extract", boom)
    job = request("POST", "/api/analyze_sample?clip=broken.mp4").json()["job"]
    wait_for_jobs()
    body = request("GET", f"/api/jobs/{job}").json()
    assert body["status"] == "error" and "ValueError: no runner found" in body["error"]


# ---------------------------------------------------------------- POST: uploads

def test_upload_is_saved_and_analysed(site, monkeypatch):
    seen = []

    def fake(video, model, capture_fps=None):
        seen.append(Path(video).read_bytes())
        return make_runner(gait="treadmill", source=str(video))[0]
    monkeypatch.setattr(pipeline, "extract", fake)
    payload = bytes(range(256)) * 5000                    # > 1 MiB: read in several chunks
    r = request("POST", "/api/analyze?name=My%20Run.MOV&speed=3.2", body=payload)
    assert r.status == 200
    job = r.json()["job"]
    wait_for_jobs()
    assert seen == [payload]
    assert (web.JOBS_DIR / job / "upload.mov").read_bytes() == payload
    body = request("GET", f"/api/jobs/{job}").json()
    assert body["status"] == "done" and body["findings"]["speed"]["speed_ms"] == 3.2


def test_upload_rejections(site, monkeypatch):
    assert request("POST", "/api/analyze?name=a.mp4", body=b"").status == 400
    r = request("POST", "/api/analyze?name=a.txt", body=b"abc")
    assert r.status == 400 and ".txt" in r.json()["error"]
    r = request("POST", "/api/analyze", body=b"abc", headers={"Content-Length": str(web.MAX_UPLOAD + 1)})
    assert r.status == 413
    r = request("POST", "/api/analyze?name=a.mp4", body=b"abc", headers={"Content-Length": "100"})
    assert r.status == 400 and "cut off" in r.json()["error"]
    assert web._jobs == {}                                # nothing was queued


def test_upload_without_name_defaults_to_mp4(site, monkeypatch):
    monkeypatch.setattr(pipeline, "extract", lambda v, m, c=None: make_runner(gait="treadmill", source=str(v))[0])
    job = request("POST", "/api/analyze", body=b"data").json()["job"]
    wait_for_jobs()
    assert (web.JOBS_DIR / job / "upload.mp4").is_file()


def test_unknown_post_path(site):
    assert request("POST", "/api/other", body=b"x").status == 404


def test_job_ids_are_unique(site):
    ids = {request("POST", "/api/analyze_sample?clip=demo_s123.mov").json()["job"] for _ in range(5)}
    wait_for_jobs()
    assert len(ids) == 5
    assert all(request("GET", f"/api/jobs/{i}").json()["status"] == "done" for i in ids)


def test_input_problem_is_reported_in_plain_words(site, monkeypatch):
    from gaitcoach.pose import InputError

    def unreadable(*a, **k):
        raise InputError("this file could not be read as a video")
    monkeypatch.setattr(pipeline, "extract", unreadable)
    job = request("POST", "/api/analyze?name=a.mov", body=b"abc").json()["job"]
    wait_for_jobs()
    body = request("GET", f"/api/jobs/{job}").json()
    assert body["status"] == "error" and body["error"] == "This file could not be read as a video."


def test_finished_job_is_still_served_after_a_restart(site):
    """The page keeps #job=<id> in its address; after the server restarts, a finished report must still load."""
    job = request("POST", "/api/analyze_sample?clip=demo_s123.mov&speed=3").json()["job"]
    wait_for_jobs()
    before = request("GET", f"/api/jobs/{job}").json()
    web._jobs.clear()                                       # what a restart leaves
    r = request("GET", f"/api/jobs/{job}")
    assert r.status == 200
    assert r.json()["status"] == "done" and r.json()["findings"] == before["findings"]


@pytest.mark.parametrize("job", ["..", ".hidden", "doesnotexist"])
def test_unknown_or_unsafe_job_ids_stay_404_after_a_restart(site, job):
    r = request("GET", f"/api/jobs/{job}")
    assert r.status == 404 and r.json() == {}
