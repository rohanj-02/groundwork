"""Export the saved analyses as the static files the demo page loads (demo/public/clips/).

    python demo/export.py path/to/out/web path/to/rear/clips

The first argument is the folder where `gaitcoach serve` keeps its jobs, the second holds the clips filmed from behind. For each clip this writes the video, the landing
photos, the report data and the tracked pose. The report is built again from the saved tracking, so its sentences are
the current ones; the export stops if any number differs from the saved result. Everything written is meant to be public:

- The personal clips are cropped below the runner's chin, with one crop for the whole clip. In the low-speed clip the
  part of the background where another person sits is averaged into a few flat patches, for the whole clip.
- The clips from behind are cropped below the neck, and everything around the runner is blurred: the window behind the
  treadmill shows a building that could be recognised.
- Videos have no audio track and no metadata; images are re-encoded without any.
- The report data is a fixed list of fields. The runner's height, the values that give it away, and file names are
  left out.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                      # noqa: E402
from PIL import Image                                   # noqa: E402

from gaitcoach.pipeline import DEFAULT_MODEL, build_findings, key_frames, rear_frames      # noqa: E402
from gaitcoach.pose import LM, PoseSeq                  # noqa: E402
from gaitcoach.web import pose_json                     # noqa: E402

OUT = Path(__file__).resolve().parent / "public" / "clips"
INDEX = Path(__file__).resolve().parent / "src" / "clips.json"

# crop: x, y, width, height in source pixels. blur: x, y, width, height of the area that must be unrecognisable.
CLIPS = [
    {"slug": "yt-overstriding", "job": "e978d62a5617", "name": "YT video: overstriding"},
    {"slug": "yt-perfect-form", "job": "57dca4cf995e", "name": "YT video: perfect form"},
    {"slug": "personal-high-speed", "job": "6fd3c4c3c860", "name": "Personal: high speed (overstriding)",
     "crop": (0, 656, 720, 624)},
    {"slug": "personal-low-speed", "job": "19fb27624c4b", "name": "Personal: low speed (imperfect form)",
     "crop": (0, 656, 720, 624), "blur": (136, 800, 140, 168)},
]
# Filmed from behind. crop as above; below `floor` (source pixels) the picture stays sharp: belt and feet only.
REAR = [
    {"slug": "personal-rear-high-speed", "file": "rear_7.5mph_a.mp4", "name": "Personal: high speed (from behind)", "mph": 7.5,
     "crop": (184, 548, 456, 592), "floor": 1050},
    {"slug": "personal-rear-low-speed", "file": "rear_5.5mph_b.mp4", "name": "Personal: low speed (from behind)", "mph": 5.5,
     "crop": (184, 548, 456, 592), "floor": 1050},
]
BACKGROUND_BLUR = 17            # Gaussian sigma, pixels
FEATHER = 14                    # the blur fades out over this many pixels, outside the blurred area
PATCHES = (3, 4)                # the blurred area is averaged into this many patches, across and down
CHIN_MARGIN = 40                # smallest allowed gap between the lowest tracked mouth point and the crop, pixels
PHOTO_WIDTH = 560
CRF = 26


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def check_crop(pose: PoseSeq, crop) -> None:
    """The crop must start below the mouth in every frame. Where the tracker put the runner upside down (shoulders
    below the hips) the face points mean nothing; the exported frames still have to be looked at."""
    ok = pose.xy[:, [LM["l_shoulder"], LM["r_shoulder"]], 1].max(axis=1) < pose.xy[:, [LM["l_hip"], LM["r_hip"]], 1].min(axis=1)
    lowest = float(np.nanmax(pose.xy[ok][:, 0:11, 1]))
    if crop[1] < lowest + CHIN_MARGIN:
        raise SystemExit(f"crop at y={crop[1]} is too close to the face, which reaches y={lowest:.0f}")
    print(f"  crop at y={crop[1]}; lowest face point y={lowest:.0f}; {int((~ok).sum())} mistracked frame(s)")


def clean_filter(clip: dict) -> str:
    steps = []
    src = "0:v"
    if "blur" in clip:
        x, y, w, h = clip["blur"]
        x, y, w, h = x - FEATHER, y - FEATHER, w + 2 * FEATHER, h + 2 * FEATHER
        edge = f"255*clip(min(min(X,W-1-X),min(Y,H-1-Y))/{FEATHER},0,1)"
        steps.append(f"[0:v]split[a][b];[b]crop={w}:{h}:{x}:{y},scale={PATCHES[0]}:{PATCHES[1]}:flags=area,"
                     f"scale={w}:{h}:flags=bicubic,gblur=sigma=18,format=yuva444p,"
                     f"geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='{edge}'[p];[a][p]overlay={x}:{y}:format=auto[m]")
        src = "m"
    crop = "crop={2}:{3}:{0}:{1},".format(*clip["crop"]) if "crop" in clip else ""
    steps.append(f"[{src}]{crop}scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]")
    return ";".join(steps)


def blur_around_runner(video: Path, clip: dict, master: Path) -> None:
    """The cropped clip with only the runner and the belt sharp, using the pose model's outline of the runner."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    x, y, w, h = clip["crop"]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-qp", "0", "-g", "1",
                            "-preset", "veryfast", str(master)], stdin=subprocess.PIPE)
    sharp_floor = np.clip((np.arange(y, y + h) - clip["floor"]) / FEATHER, 0, 1)[:, None].astype(np.float32)
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(DEFAULT_MODEL)),
                                           running_mode=vision.RunningMode.VIDEO, output_segmentation_masks=True)
    with vision.PoseLandmarker.create_from_options(options) as model:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                         int(i * 1000 / fps))
            if not res.segmentation_masks:
                raise SystemExit(f"{clip['slug']}: no runner outline in frame {i}")
            mask = np.squeeze(res.segmentation_masks[0].numpy_view())[y:y + h, x:x + w]
            keep = cv2.dilate((mask > 0.4).astype(np.float32), np.ones((5, 5)))
            keep = np.maximum(cv2.GaussianBlur(keep, (0, 0), 2.0), sharp_floor)[..., None]
            picture = frame[y:y + h, x:x + w]
            around = cv2.GaussianBlur(picture, (0, 0), BACKGROUND_BLUR)
            out.stdin.write((picture * keep + around * (1 - keep)).round().astype(np.uint8).tobytes())
            i += 1
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg could not write the blurred clip")


def encode(video: Path, clip: dict, work: Path, dest: Path) -> Path:
    """The cleaned clip twice: a lossless copy for cutting photos from, and the published mp4."""
    master = work / f"{clip['slug']}.mkv"
    if "floor" in clip:
        blur_around_runner(video, clip, master)
    else:
        ffmpeg("-i", video, "-filter_complex", clean_filter(clip), "-map", "[v]", "-an", "-map_metadata", "-1",
               "-fps_mode", "passthrough", "-c:v", "libx264", "-qp", "0", "-g", "1", "-preset", "veryfast", master)
    ffmpeg("-i", master, "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
           "-c:v", "libx264", "-preset", "veryslow", "-crf", CRF, "-g", "15", "-pix_fmt", "yuv420p",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-bsf:v", "filter_units=remove_types=6", work / "video.mp4")
    ffmpeg("-i", work / "video.mp4", "-c", "copy", "-map_metadata", "-1", "-metadata:s:v:0", "encoder=", "-fflags", "+bitexact",
           "-empty_hdlr_name", "1", "-movflags", "+faststart", dest / "video.mp4")
    return master


def save_photo(src: Path, dest: Path, width: int = PHOTO_WIDTH) -> None:
    img = Image.open(src).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    clean = Image.new("RGB", img.size)
    clean.paste(img)
    clean.save(dest, "JPEG", quality=80, optimize=True, progressive=True)


def photos(master: Path, pose: PoseSeq, findings: dict, work: Path, dest: Path) -> list[dict]:
    """The app's own landing photos, drawn again on the cleaned frames."""
    steps = [SimpleNamespace(**s) for s in findings["steps"]]
    side = SimpleNamespace(steps=steps, facing=findings["summary"]["facing"], leg_px=findings["summary"]["leg_px"])
    frames = key_frames(master, pose, side, work)
    if [f["step"] for f in frames] != [f["step"] for f in findings["key_frames"]]:
        raise SystemExit("the photos do not show the same landings as the saved report")
    for f in frames:
        save_photo(work / f["file"], dest / f["file"])
    return frames


def pick(d: dict, *keys) -> dict:
    return {k: d[k] for k in keys if k in d}


def same_numbers(a, b) -> bool:
    """Whether two results agree in everything but their wording."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_numbers(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        words = [x for x in a + b if isinstance(x, str)]
        return bool(words) or (len(a) == len(b) and all(map(same_numbers, a, b)))
    return isinstance(a, str) and isinstance(b, str) or a == b


def rebuild(saved: dict, pose: PoseSeq) -> dict:
    """The saved result with the app's current wording: the same tracking and entries, analysed again. The numbers must
    not have moved, since the landing photos and the author's notes go with the saved ones."""
    findings, _ = build_findings(pose, saved["speed"]["speed_ms"], saved["speed"]["height_cm"])
    for part in ("verdict", "summary", "steps", "speed"):
        if not same_numbers(findings[part], saved[part]):
            raise SystemExit(f"{part} differs from the saved result")
    if findings["verdict"]["level"] != saved["verdict"]["level"]:
        raise SystemExit("the verdict differs from the saved result")
    findings["key_frames"] = saved["key_frames"]
    return findings


def public_findings(f: dict, clip: dict, frames: list[dict]) -> dict:
    """Only what the page shows. Lengths that would give the runner's height (centimetres, metres per leg length) are
    left out: the personal clips were analysed with the real height."""
    a, v = f["advice"], f["verdict"]
    return {
        "video": clip["name"],
        "quality": {"ok": f["quality"]["ok"],
                    "metrics": pick(f["quality"]["metrics"], "tracked_frames", "valid_leg_frames", "frames", "duration_s", "fps")},
        "summary": pick(f["summary"], "cadence_spm", "steps"),
        "speed": {"speed_ms": f["speed"]["speed_ms"], "ll_per_s": round(f["speed"]["ll_per_s"], 1)},
        "steps": [pick(s, "index", "side", "t_contact", "reach_ic", "tibia_lr_deg") for s in f["steps"]],
        "verdict": {**pick(v, "level", "possible_percentile", "likely_percentile"),
                    "signs": [pick(s, "id", "label", "unit", "definition", "evidence_tier", "median", "q25", "q75", "n", "by_leg",
                                   "percentile", "reference") for s in v["signs"]]},
        "rule": {**pick(f["rule"], "citations", "tiers"), "signs": pick(f["rule"]["signs"], *(s["id"] for s in v["signs"]))},
        "advice": {
            "evidence": [pick(e, "id", "reading", "placeable", "reference") for e in a["evidence"] if e["id"] != "knee_flex_ic"],
            "recommendation": [pick(r, "id", "target_text") for r in a["recommendation"]],
            "confidence": pick(a["confidence"], "level"),
        },
        "feedback": pick(f["feedback"], "summary", "source", "trace", "cues"),
        "checks": f["checks"],
        "extras": [without_cm(e) for e in f["extras"]],
        "key_frames": frames,
    }


def without_cm(item: dict) -> dict:
    return {**item, "cm": None}


def export_rear(clip: dict, folder: Path) -> dict:
    """A clip from behind: the measurements, their photos and the tracking, all in the cropped picture."""
    dest = OUT / clip["slug"]
    dest.mkdir(parents=True, exist_ok=True)
    x, y, w, h = clip["crop"]
    pose = PoseSeq.load(folder.parent / f"pose_{Path(clip['file']).stem}.npz")
    check_crop(pose, clip["crop"])
    pose.xy = pose.xy - np.array([x, y], dtype=pose.xy.dtype)
    pose.width, pose.height = w, h
    rear = build_findings(pose)[0]["rear"]
    if not rear["ok"]:
        raise SystemExit(f"{clip['slug']}: {rear['reasons']}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        master = encode(folder / clip["file"], clip, work, dest)
        rear["frames"] = rear_frames(master, pose, rear, work)
        for f in rear["frames"]:
            save_photo(work / f["file"], dest / f["file"])
        ffmpeg("-i", dest / "video.mp4", "-frames:v", "1", "-update", "1", work / "poster.png")
        save_photo(work / "poster.png", dest / "poster.jpg", 960)
    rear["items"] = [without_cm(e) for e in rear["items"]]
    data = pose_json(pose, {}) | {"leg_px": rear["leg_px"]}
    data["contacts"] = [{"t": s["t"], "side": s["side"], "index": i, "reach_ic": s["gap"]} for i, s in enumerate(rear["steps"])]
    texts = [write_json(dest / "pose.json", data), write_json(dest / "findings.json", {"video": clip["name"], "rear": rear})]
    if any(bad in t for t in texts for bad in ("/Users/", ".mov", "height_cm")):
        raise SystemExit(f"{clip['slug']}: private details in the exported data")
    return {"slug": clip["slug"], "name": clip["name"], "view": "rear", "narrow": rear["checks"][0]["answer"],
            "speed_ms": round(clip["mph"] * 0.44704, 3)}


def rounded(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return x


def write_json(path: Path, obj) -> str:
    text = json.dumps(rounded(obj), separators=(",", ":"), ensure_ascii=False)
    path.write_text(text + "\n")
    return text


def main(jobs: Path, rear: Path) -> None:
    index = []
    for clip in CLIPS:
        print(clip["slug"])
        job, dest = jobs / clip["job"], OUT / clip["slug"]
        dest.mkdir(parents=True, exist_ok=True)
        pose = PoseSeq.load(job / "pose.npz")
        findings = rebuild(json.loads((job / "findings.json").read_text()), pose)
        height = findings["speed"].get("height_cm")
        if "crop" in clip:                                        # the pose moves into the cropped picture
            x, y, w, h = clip["crop"]
            check_crop(pose, clip["crop"])
            pose.xy = pose.xy - np.array([x, y], dtype=pose.xy.dtype)
            pose.width, pose.height = w, h
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            video = next(job.glob("upload.*"))
            master = encode(video, clip, work, dest)
            frames = photos(master, pose, findings, work, dest)
            ffmpeg("-i", dest / "video.mp4", "-frames:v", "1", "-update", "1", work / "poster.png")
            save_photo(work / "poster.png", dest / "poster.jpg", 960)
        texts = [write_json(dest / "pose.json", pose_json(pose, findings)),
                 write_json(dest / "findings.json", public_findings(findings, clip, frames))]
        for bad in ["/Users/", "upload.", "height_cm", "leg_m", "cm tall", *([f"{height:.0f} cm", f":{height:.0f}"] if height else [])]:
            if any(bad in t for t in texts):
                raise SystemExit(f"{clip['slug']}: {bad!r} is still in the exported data")
        index.append({"slug": clip["slug"], "name": clip["name"], "level": findings["verdict"]["level"],
                      "speed_ms": findings["speed"]["speed_ms"]})
    for clip in REAR:
        print(clip["slug"])
        index.append(export_rear(clip, rear))
    INDEX.write_text("[\n" + ",\n".join(" " + json.dumps(c) for c in index) + "\n]\n")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{total / 1e6:.1f} MB of clips in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
