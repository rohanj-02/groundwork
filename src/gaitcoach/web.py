"""Local web interface: upload a clip, get the report. Standard library only.

Everything runs on this machine; uploads are stored under out/web/ and never
leave it.

Only the server's own page may start a job. A browser request whose Origin is another site, or that arrives under
a host name the server does not answer to (DNS rebinding), is refused; requests without an Origin (curl, scripts)
are accepted. See _refusal.
"""
from __future__ import annotations

import ipaddress
import json
import re
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlsplit

from . import limits

REPO = Path(__file__).resolve().parents[2]
JOBS_DIR = REPO / "out" / "web"
CLIPS_DIR = REPO / "data" / "clips"
CACHE_DIR = REPO / "data" / "cache"
APP_DIR = Path(__file__).resolve().parent / "webui" / "app"   # the React build (frontend/), if built
MAX_UPLOAD = 600 * 1024 * 1024
_ASSET_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                ".png": "image/png", ".woff2": "font/woff2", ".map": "application/json"}
_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv"}
# A single path component that cannot be "." or ".." or a hidden file.
_SAFE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def _inside(base: Path, *parts: str) -> Path | None:
    """base/parts if every part is a safe name and the result stays inside base, else None."""
    if not all(_SAFE.match(p) for p in parts):
        return None
    f = base.joinpath(*parts).resolve()
    return f if f.is_relative_to(base.resolve()) else None

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)     # pose tracking is heavy; one clip at a time
_llm = None                                    # llm.LLMConfig, an Ollama model name, or None
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_names: set[str] = set()                       # the name given to --host, when it is a name and not 0.0.0.0


def _host_port(value: str, scheme: str = "http") -> tuple[str, int] | None:
    """("localhost", 8642) from "localhost:8642" or "http://localhost:8642"; None if it does not parse."""
    try:
        u = urlsplit(value if "://" in value else f"{scheme}://{value}")
        port = u.port or {"http": 80, "https": 443}.get(u.scheme)
    except ValueError:
        return None
    return (u.hostname, port) if u.hostname and port else None


def _known_host(name: str) -> bool:
    """A host name the server answers to: loopback, an IP address, or the name it was started with (--host).

    A page that rebinds its own domain name to this machine sends that name, so it is refused; an IP address
    cannot be rebound."""
    if name in _LOOPBACK or name in _names:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def _refusal(method: str, headers) -> str | None:
    """Why a request must be refused, or None. Every request needs a Host the server answers to; a POST from a
    browser must come from the server's own page (Origin equal to Host). A request without an Origin, as curl
    sends it, is accepted: a browser always sends one with a POST."""
    host = headers.get("Host")
    here = _host_port(host) if host else None
    if host and (here is None or not _known_host(here[0])):
        return ("Unexpected Host header. Open the page at http://127.0.0.1 or http://localhost with the server's "
                "port, or start the server with --host set to the name you use.")
    if method != "POST":
        return None
    origin = headers.get("Origin")
    if origin is not None and (here is None or _host_port(origin) != here):
        return "Refused: this request came from another site. Start the analysis from the gaitcoach page itself."
    if headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
        return "Refused: this request came from another site. Start the analysis from the gaitcoach page itself."
    return None


def _num(q: dict, key: str, lo: float, hi: float) -> float | None:
    try:
        v = float(q.get(key, [""])[0])
    except ValueError:
        return None
    return v if lo <= v <= hi else None


def _run(job_id: str, video: Path, params: dict, pose_cache: Path | None):
    from .pipeline import analyze_video
    from .pose import InputError

    def progress(msg: str):
        with _lock:
            _jobs[job_id]["stage"] = msg
    try:
        findings = analyze_video(video, JOBS_DIR / job_id, llm_model=_llm, progress=progress,
                                 pose_cache=pose_cache, pose_out=JOBS_DIR / job_id / "pose.npz", **params)
        (JOBS_DIR / job_id / "findings.json").write_text(json.dumps(findings, indent=1))
        with _lock:
            _jobs[job_id].update(status="done", findings=findings)
    except InputError as e:                                       # the clip or setup, not a bug
        msg = str(e)
        with _lock:
            _jobs[job_id].update(status="error", error=msg[:1].upper() + msg[1:] + ".")
    except Exception as e:
        traceback.print_exc()
        with _lock:
            _jobs[job_id].update(status="error", error=f"{type(e).__name__}: {e}")


def _saved_job(job_id: str) -> dict:
    """A job finished by an earlier run of the server: its findings.json is still on disk."""
    f = _inside(JOBS_DIR, job_id, "findings.json")
    if f is None or not f.is_file():
        return {}
    try:
        findings = json.loads(f.read_text())
    except ValueError:                                            # cut off mid-write
        return {}
    return {"status": "done", "video": findings.get("video"), "findings": findings}


def pose_json(pose, findings: dict) -> dict:
    """The tracked pose for playback: per frame, per landmark [x px, y px, z (MediaPipe relative depth), visibility],
    or null where the landmark was not tracked; plus the landings the analysis found."""
    import numpy as np
    from .pose import LM

    names = list(LM)
    frames = []
    for t in range(pose.n_frames):
        row = []
        for n in names:
            i = LM[n]
            x, y = pose.xy[t, i]
            if not (np.isfinite(x) and np.isfinite(y)):
                row.append(None)
                continue
            z = pose.z[t, i]
            row.append([round(float(x), 1), round(float(y), 1), round(float(z), 4) if np.isfinite(z) else 0.0,
                        round(float(pose.vis[t, i]), 2)])
        frames.append(row)
    summary = findings.get("summary") or {}
    return {"fps": float(pose.fps), "width": int(pose.width), "height": int(pose.height), "names": names,
            "frames": frames, "facing": summary.get("facing"), "leg_px": summary.get("leg_px"),
            "contacts": [{"t": s["t_contact"], "side": s["side"], "index": s["index"], "reach_ic": s["reach_ic"]}
                         for s in findings.get("steps") or []]}


def _submit(video: Path, params: dict, job_id: str, pose_cache: Path | None = None) -> str:
    with _lock:
        _jobs[job_id] = {"status": "running", "stage": "Waiting to start", "video": video.name}
    _pool.submit(_run, job_id, video, params, pose_cache)
    return job_id


class Handler(BaseHTTPRequestHandler):
    server_version = "gaitcoach"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _params(self, q: dict) -> dict:
        return {"speed_ms": _num(q, "speed", *limits.SPEED_MS), "height_cm": _num(q, "height", *limits.HEIGHT_CM),
                "capture_fps": _num(q, "fps", *limits.CAPTURE_FPS)}

    def do_GET(self):
        refused = _refusal("GET", self.headers)
        if refused:
            return self._json({"error": refused}, 403)
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        classic = resources.files("gaitcoach").joinpath("webui/index.html")
        if not parts:                       # the React app when it has been built, else the classic page
            app = APP_DIR / "index.html"
            html = app.read_bytes() if app.is_file() else classic.read_bytes()
            return self._send(200, html, "text/html; charset=utf-8")
        if parts == ["classic"]:
            return self._send(200, classic.read_bytes(), "text/html; charset=utf-8")
        if len(parts) == 2 and parts[0] == "assets":
            f = _inside(APP_DIR / "assets", parts[1])
            if f is not None and f.is_file() and f.suffix in _ASSET_TYPES:
                return self._send(200, f.read_bytes(), _ASSET_TYPES[f.suffix])
            return self._json({"error": "not found"}, 404)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "pose":
            f = _inside(JOBS_DIR, parts[2], "pose.npz")
            if f is None or not f.is_file():
                return self._json({"error": "no body tracking was saved for this analysis"}, 404)
            from .pose import PoseSeq
            with _lock:
                job = dict(_jobs.get(parts[2], {}))
            findings = (job or _saved_job(parts[2])).get("findings") or {}
            return self._json(pose_json(PoseSeq.load(f), findings))
        if parts == ["api", "samples"]:
            clips = sorted(p.name for p in CLIPS_DIR.glob("*") if p.suffix.lower() in _VIDEO_EXT) if CLIPS_DIR.exists() else []
            return self._json({"samples": clips, "llm": getattr(_llm, "label", _llm),
                               "llm_hosted": bool(getattr(_llm, "hosted", False))})
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            with _lock:
                job = dict(_jobs.get(parts[2], {}))
            job = job or _saved_job(parts[2])
            return self._json(job, 200 if job else 404)
        if len(parts) == 3 and parts[0] == "jobs" and parts[2].endswith(".jpg"):
            f = _inside(JOBS_DIR, parts[1], parts[2])
            if f is not None and f.is_file():
                return self._send(200, f.read_bytes(), "image/jpeg")
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        refused = _refusal("POST", self.headers)                 # before reading any upload
        if refused:
            self.close_connection = True
            return self._json({"error": refused}, 403)
        url = urlparse(self.path)
        q = parse_qs(url.query)
        job_id = uuid.uuid4().hex[:12]
        if url.path == "/api/analyze_sample":
            name = q.get("clip", [""])[0]
            video = _inside(CLIPS_DIR, name)
            if video is None or not video.is_file():
                return self._json({"error": "unknown sample"}, 404)
            m = re.search(r"(s\d{3})", name)
            cache = CACHE_DIR / f"{m.group(1)}.npz" if m else None
            return self._json({"job": _submit(video, self._params(q), job_id, cache)})
        if url.path == "/api/analyze":
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._json({"error": "empty upload"}, 400)
            if length > MAX_UPLOAD:
                return self._json({"error": "file is larger than 600 MB"}, 413)
            ext = Path(q.get("name", ["clip.mp4"])[0]).suffix.lower()
            if ext not in _VIDEO_EXT:
                return self._json({"error": f"unsupported file type {ext or '(none)'}"}, 400)
            d = JOBS_DIR / job_id
            d.mkdir(parents=True, exist_ok=True)
            video = d / f"upload{ext}"
            with open(video, "wb") as fh:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            if left:
                return self._json({"error": "upload was cut off"}, 400)
            return self._json({"job": _submit(video, self._params(q), job_id)})
        self._json({"error": "not found"}, 404)


def serve(host: str = "127.0.0.1", port: int = 8642, llm=None):
    global _llm
    _llm = llm
    name = host.strip("[]").lower()
    if name and not _known_host(name):
        _names.add(name)                       # --host mymac.local: answer to that name as well
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"gaitcoach is running at http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
