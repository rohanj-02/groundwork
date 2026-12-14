"""Video -> per-frame 2D keypoints.

MediaPipe is confined to `extract`. Everything downstream consumes `PoseSeq`,
so another pose model can be swapped in by producing the same structure.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# MediaPipe Pose landmark indices used by the engine.
LM = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_toe": 31, "r_toe": 32,
}
N_LANDMARKS = 33
_LOWER = [LM[k] for k in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]


@dataclass
class PoseSeq:
    """Keypoints for one runner across a clip.

    xy is in pixels with the image origin at top-left (y grows downward).
    Frames with no detection are NaN with visibility 0.
    """

    xy: np.ndarray        # (T, 33, 2)
    z: np.ndarray         # (T, 33) MediaPipe relative depth, smaller = nearer camera
    vis: np.ndarray       # (T, 33) in [0, 1]
    fps: float            # capture rate: real-time frames per second
    width: int
    height: int
    source: str = ""
    throughput_fps: float = 0.0   # pose inference speed on this machine

    @property
    def n_frames(self) -> int:
        return self.xy.shape[0]

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.fps

    def pt(self, name: str) -> np.ndarray:
        """(T, 2) trajectory of one named landmark."""
        return self.xy[:, LM[name], :]

    def v(self, name: str) -> np.ndarray:
        return self.vis[:, LM[name]]

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, xy=self.xy, z=self.z, vis=self.vis, fps=self.fps, width=self.width,
            height=self.height, source=self.source, throughput_fps=self.throughput_fps,
        )

    @classmethod
    def load(cls, path: Path) -> "PoseSeq":
        d = np.load(path, allow_pickle=False)
        return cls(
            xy=d["xy"], z=d["z"], vis=d["vis"], fps=float(d["fps"]), width=int(d["width"]),
            height=int(d["height"]), source=str(d["source"]),
            throughput_fps=float(d["throughput_fps"]),
        )


def _people(result, width: int, height: int, x0: int = 0, y0: int = 0):
    """MediaPipe result -> list of (xy, z, vis) per detected person, in full-frame pixels."""
    out = []
    for person in result.pose_landmarks:
        xy = np.array([[p.x * width + x0, p.y * height + y0] for p in person])
        z = np.array([p.z for p in person])
        vis = np.array([p.visibility for p in person])
        out.append((xy, z, vis))
    return out


def _span(xy: np.ndarray) -> float:
    return float(np.nanmax(xy[:, 1]) - np.nanmin(xy[:, 1]))


def _hip(xy: np.ndarray) -> np.ndarray:
    return xy[[LM["l_hip"], LM["r_hip"]]].mean(axis=0)


def locate_runner(samples: list[list[tuple]], width: int, height: int, pad: float = 0.25):
    """Find the runner's region from sparse whole-frame detections.

    People are grouped by where their hips sit in the frame (a treadmill runner
    stays put). The runner is the group whose ankles move most relative to the
    hips: a bystander or a mirror reflection of one stands still. Returns
    (box, hip, span): the padded bounding box (x0, y0, x1, y1) of that group,
    its mean hip position and its body height in pixels. None if nobody was
    found.
    """
    tracks: list[dict] = []
    for people in samples:
        for xy, _z, vis in people:
            hip, span = _hip(xy), _span(xy)
            home = None
            for tr in tracks:
                if np.linalg.norm(hip - tr["hip"]) < 0.5 * max(span, tr["span"]):
                    home = tr
                    break
            if home is None:
                home = {"hip": hip, "span": span, "xy": [], "vis": []}
                tracks.append(home)
            home["xy"].append(xy)
            home["vis"].append(vis)
            n = len(home["xy"])
            home["hip"] = home["hip"] + (hip - home["hip"]) / n
            home["span"] = home["span"] + (span - home["span"]) / n
    best, best_score = None, 0.0
    for tr in tracks:
        if len(tr["xy"]) < 3:
            continue
        xy = np.array(tr["xy"])
        hip_y = xy[:, [LM["l_hip"], LM["r_hip"]], 1].mean(axis=1)
        motion = sum(
            float(np.std((xy[:, LM[a], 1] - hip_y) / tr["span"])) for a in ("l_ankle", "r_ankle")
        )
        coverage = len(tr["xy"]) / len(samples)
        leg_vis = float(np.array(tr["vis"])[:, _LOWER].mean())
        score = motion * coverage * leg_vis
        if score > best_score:
            best, best_score = tr, score
    if best is None:
        return None
    xy = np.array(best["xy"]).reshape(-1, 2)
    x0, y0 = np.percentile(xy, 1, axis=0)
    x1, y1 = np.percentile(xy, 99, axis=0)
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    box = (
        int(max(0, x0 - px)), int(max(0, y0 - py)),
        int(min(width, x1 + px)), int(min(height, y1 + py)),
    )
    return box, best["hip"], best["span"]


class InputError(ValueError):
    """A problem with the clip or the setup that one plain sentence explains (shown as is to the user).

    The sentence names no absolute path: the web app shows it to whoever uses the page. `where`, if set, is the
    local path concerned, for the command line to add."""

    def __init__(self, message: str, where: str | None = None):
        super().__init__(message)
        self.where = where


_REPO = Path(__file__).resolve().parents[2]


def _shown_path(path: Path) -> str:
    """A path as a message may show it: relative to the repository, or the file name alone."""
    p = Path(path).resolve()
    return p.relative_to(_REPO).as_posix() if p.is_relative_to(_REPO) else p.name


def _keep_at_most(inflight: set, limit: int) -> set:
    """Block until at most `limit` of these futures are unfinished; return the unfinished ones.

    wait() is given only unfinished futures, so it blocks until one completes (given finished ones too, it would
    return at once and the caller would spin)."""
    while len(inflight) > limit:
        _, inflight = wait(inflight, return_when=FIRST_COMPLETED)
    return inflight


def default_workers() -> int:
    """Pose inference threads: half the cores, at most four (more stops paying off for one clip)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def extract(video: Path, model: Path, capture_fps: float | None = None, timings: dict | None = None,
            workers: int | None = None) -> PoseSeq:
    """Run MediaPipe PoseLandmarker over a video in two passes.

    Pass 1 samples a few frames per second across the whole image to decide
    which person is the runner. Pass 2 tracks every frame inside that person's
    region only, which keeps bystanders out and makes the runner larger for the
    detector.

    capture_fps overrides the container frame rate. Phone slow-motion files are
    often stored at 30 fps while having been filmed at 120 or 240; without the
    override every timing metric would be wrong by that factor.

    workers is how many pose models run at once (default_workers() if not given; 1 is the original
    single-threaded pass). timings, if given, is filled with where the time went: pass1_s and pass2_s
    (wall time of each pass, decoding included), total_s, frames, pass1_frames, workers and chunks.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    # Messages name no absolute paths: the web app shows them as they are.
    if not Path(model).is_file():
        raise InputError(f"pose model not found ({_shown_path(model)}); download it as shown in the README "
                         "(\"From a video\")", where=str(model))
    if not Path(video).is_file():
        raise InputError("no such file")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise InputError("this file could not be read as a video")
    container_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if container_fps <= 0:
        raise InputError("the video reports no frame rate")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def options(mode, num_poses):
        return vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=mode,
            num_poses=num_poses,
            min_pose_detection_confidence=0.3,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )

    def as_image(frame):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    workers = max(1, int(workers or default_workers()))
    t0 = time.perf_counter()

    # Pass 1: who is the runner? Sampled frames are independent, so workers share them. MediaPipe
    # releases the GIL while it infers, and IMAGE mode keeps no state, so the result does not
    # depend on how many workers there are.
    every = max(1, int(round(container_fps / 6.0)))
    local = threading.local()
    made: list = []

    def detect(img):
        if not hasattr(local, "lm"):
            local.lm = vision.PoseLandmarker.create_from_options(options(vision.RunningMode.IMAGE, 4))
            made.append(local.lm)
        return _people(local.lm.detect(img), width, height)

    pending: list = []                               # every sample, in frame order
    inflight: set = set()                            # the ones not finished yet
    with ThreadPoolExecutor(workers) as pool:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every == 0:
                pending.append(pool.submit(detect, as_image(frame)))
                inflight.add(pending[-1])
                inflight = _keep_at_most(inflight, 2 * workers)   # keep few decoded frames waiting
            i += 1
        samples = [f.result() for f in pending]
    for lm in made:
        lm.close()
    cap.release()
    n_total = i
    t1 = time.perf_counter()
    if n_total == 0:
        raise InputError("the video has no frames")
    located = locate_runner(samples, width, height)
    if located is None:
        raise InputError("no runner was found: nobody with moving legs was detected")
    (bx0, by0, bx1, by1), home_hip, home_span = located

    # Pass 2: track the runner inside their region. Tracking carries state from frame to frame, so
    # the clip is cut into consecutive chunks, one per worker, each with its own decoder and
    # tracker. A chunk starts tracking one second early and keeps only its own frames, so the
    # tracker has settled where its results begin, as it has in a single pass.
    xy_all = np.full((n_total, N_LANDMARKS, 2), np.nan)
    z_all = np.full((n_total, N_LANDMARKS), np.nan)
    vis_all = np.zeros((n_total, N_LANDMARKS))
    warmup = int(round(container_fps))
    n_chunks = max(1, min(workers, n_total // (2 * warmup) if warmup else 1))
    bounds = np.linspace(0, n_total, n_chunks + 1).round().astype(int)

    def track(a: int, b: int):
        cap2 = cv2.VideoCapture(str(video))
        first = max(0, a - warmup)
        for _ in range(first):                       # decode up to the warm-up; seeking is not frame-exact
            cap2.grab()
        prev_hip = home_hip
        with vision.PoseLandmarker.create_from_options(options(vision.RunningMode.VIDEO, 2)) as lm:
            for i in range(first, b):
                ok, frame = cap2.read()
                if not ok:
                    break
                crop = np.ascontiguousarray(frame[by0:by1, bx0:bx1])
                # Timestamps only need to be increasing; the container rate is fine here.
                result = lm.detect_for_video(as_image(crop), int(round(i * 1000.0 / container_fps)))
                best, best_score = None, -np.inf
                for xy, z, vis in _people(result, bx1 - bx0, by1 - by0, bx0, by0):
                    hip = _hip(xy)
                    # A treadmill runner stays in place. Anyone whose hips are far
                    # from the runner's home position is somebody else; an empty
                    # frame is better than a bystander's skeleton.
                    if np.linalg.norm(hip - home_hip) > 0.5 * home_span:
                        continue
                    score = float(vis[_LOWER].mean()) - 2.0 * float(np.linalg.norm(hip - prev_hip)) / home_span
                    if score > best_score:
                        best, best_score = (xy, z, vis), score
                if best is None:
                    continue
                if i >= a:
                    xy_all[i], z_all[i], vis_all[i] = best
                prev_hip = _hip(best[0])
        cap2.release()

    with ThreadPoolExecutor(n_chunks) as pool:
        for f in [pool.submit(track, int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]:
            f.result()
    t2 = time.perf_counter()
    elapsed = t2 - t0
    if timings is not None:
        timings.update(pass1_s=t1 - t0, pass2_s=t2 - t1, total_s=elapsed, frames=n_total,
                       pass1_frames=len(samples), workers=workers, chunks=n_chunks)
    return PoseSeq(
        xy=xy_all, z=z_all, vis=vis_all,
        fps=float(capture_fps or container_fps), width=width, height=height,
        source=str(video), throughput_fps=n_total / elapsed if elapsed > 0 else 0.0,
    )
