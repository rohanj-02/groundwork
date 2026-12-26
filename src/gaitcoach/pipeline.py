"""Video in, findings out. Shared by the CLI and the web app."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Callable

import numpy as np

from . import feedback as fb
from . import quality, reference
from .checks import step_rate_check
from .extras import side_extras
from .pose import PoseSeq, extract
from .rear import rear_report
from .side import SideAnalysis, analyze_side
from .verdict import cadence_context, judge, load_rule, resolve_speed, stride_length

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_heavy.task"


def _clean(x):
    """JSON-safe copy: NaN and infinity become None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def build_findings(pose: PoseSeq, speed_ms: float | None = None, height_cm: float | None = None,
                   llm_model: str | None = None) -> tuple[dict, SideAnalysis | None]:
    rule = load_rule("overstride")
    view = quality.classify_view(pose)
    side = analyze_side(pose) if view == "side" else None
    q = quality.gate(pose, view, side)
    findings = {
        "video": Path(pose.source).name, "view": view, "quality": q,
        "frame": {"width": pose.width, "height": pose.height, "fps": pose.fps},
        "summary": None, "steps": [], "speed": None,
        "verdict": {"rule": rule["id"], "title": rule["title"], "level": "inconclusive", "signs": [], "notes": []},
    }
    if side is not None and side.steps:
        findings["steps"] = [dataclasses.asdict(s) for s in side.steps]
        findings["summary"] = {
            "cadence_spm": side.cadence_spm, "steps": len(side.steps), "facing": side.facing,
            "rhythm_scatter_ms": side.contact_scatter_ms, "sides_resolved": side.sides_resolved, "leg_px": side.leg_px,
        }
    speed = None
    if q["ok"]:
        speed = resolve_speed(side, speed_ms, height_cm)
        findings["speed"] = speed
        findings["verdict"] = judge(side, rule, speed)
        stride = stride_length(side.cadence_spm, speed)
        if stride is not None:
            findings["summary"]["stride"] = stride
        cc = cadence_context(side.cadence_spm, speed)
        findings["summary"]["cadence_reference"] = {p: cc["reference"][p] for p in ("10", "50", "90")}
        findings["summary"]["cadence_context"] = cc
        findings["checks"] = [step_rate_check(side.cadence_spm)]    # the verdict is already made; this never changes it
        findings["extras"] = side_extras(pose, side, height_cm)     # information
    if view == "front_back":
        findings["rear"] = rear_report(pose, height_cm)
    findings["rule"] = {
        "thresholds_note": " ".join(rule["thresholds"]["note"].split()),
        "signs": {s["id"]: {"evidence_note": " ".join(s["evidence_note"].split()), "citations": s["citations"]}
                  for s in rule["signs"] + rule.get("supporting", [])},
        "citations": rule["citations"],
        "reference": reference.describe(speed["ll_per_s"] if speed else float("nan")),
        "tiers": rule.get("tiers", {}),
        "cadence_note": " ".join(rule.get("cadence_note", "").split()),
        "summary": " ".join(rule["summary"].split()),
    }
    findings = _clean(findings)
    findings["advice"] = _clean(fb.advice(findings, rule))
    attach_feedback(findings, rule, llm_model)
    return findings, side


def attach_feedback(findings: dict, rule: dict, llm_model: str | None = None) -> dict:
    """Set findings["feedback"]: the fixed template, or a local model's wording that passed the validator.

    The single place feedback is assembled (build_findings uses it for the template, analyze_video
    again for the model after the landing frames are saved)."""
    base = {k: v for k, v in findings.items() if k != "feedback"}
    if not llm_model:
        out = fb.template(base, rule)
    elif isinstance(llm_model, str):                              # an Ollama model name, as before
        out = fb.ollama_feedback(base, rule, llm_model)
    else:                                                         # llm.LLMConfig: Ollama or a hosted API
        out = fb.llm_feedback(base, rule, llm_model)
    findings["feedback"] = fb.feedback_block(out, rule)
    return findings


def key_frames(video: Path, pose: PoseSeq, side: SideAnalysis, out_dir: Path, n: int = 6) -> list[dict]:
    """Save annotated landing frames: hip plumb line, landing leg, and the reach being measured."""
    import cv2

    steps = [s for s in side.steps if np.isfinite(s.reach_ic)]
    if not steps:
        return []
    med = float(np.median([s.reach_ic for s in steps]))
    chosen = sorted(sorted(steps, key=lambda s: abs(s.reach_ic - med))[:n], key=lambda s: s.t_contact)
    cap = cv2.VideoCapture(str(video))
    out = []
    amber, white, teal = (40, 170, 255), (255, 255, 255), (190, 200, 60)
    for k, s in enumerate(chosen):
        fr = int(round(s.t_contact * pose.fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            continue
        hip = (pose.pt("l_hip")[fr] + pose.pt("r_hip")[fr]) / 2
        d = 1 if side.facing == "right" else -1
        legs = []
        for p in "lr":
            pts = [pose.pt(f"{p}_{j}")[fr] for j in ("hip", "knee", "ankle")]
            if all(np.isfinite(q).all() for q in pts):
                legs.append(pts)
        if not legs or not np.isfinite(hip).all():
            continue
        lead = max(legs, key=lambda pts: d * pts[2][0])
        P = lambda q: (int(round(q[0])), int(round(q[1])))
        ankle = lead[2]
        cv2.line(img, (int(hip[0]), int(hip[1] - 0.3 * side.leg_px)), (int(hip[0]), int(ankle[1] + 12)), white, 2, cv2.LINE_AA)
        cv2.line(img, P(lead[0]), P(lead[1]), teal, 3, cv2.LINE_AA)
        cv2.line(img, P(lead[1]), P(lead[2]), teal, 3, cv2.LINE_AA)
        for q in lead:
            cv2.circle(img, P(q), 5, teal, -1, cv2.LINE_AA)
        y = int(ankle[1] + 12)
        cv2.arrowedLine(img, (int(hip[0]), y), (int(ankle[0]), y), amber, 3, cv2.LINE_AA, tipLength=0.15)
        half = int(1.6 * side.leg_px)
        x0 = int(np.clip(hip[0] - half, 0, max(0, pose.width - 2 * half)))
        y0 = int(np.clip(hip[1] - 1.5 * side.leg_px, 0, pose.height))
        y1 = int(np.clip(ankle[1] + 0.35 * side.leg_px, 0, pose.height))
        crop = img[y0:y1, x0:x0 + 2 * half]
        name = f"landing_{k}.jpg"
        cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append({"file": name, "t": s.t_contact, "side": s.side, "reach_ic": s.reach_ic, "step": s.index})
    cap.release()
    return out


def rear_frames(video: Path, pose: PoseSeq, rear: dict, out_dir: Path, n: int = 6) -> list[dict]:
    """Save mid-stance frames from behind: the heel on the belt, and a vertical line where the other foot lands."""
    import cv2

    by_side = {s: [x for x in rear["steps"] if x["side"] == s and x["gap"] is not None] for s in ("left", "right")}
    chosen = []
    for s, steps in by_side.items():
        med = float(np.median([x["gap"] for x in steps]))
        chosen += sorted(steps, key=lambda x: abs(x["gap"] - med))[:n // 2]
    cap, out = cv2.VideoCapture(str(video)), []
    amber, white = (40, 170, 255), (255, 255, 255)
    for k, x in enumerate(sorted(chosen, key=lambda x: x["t"])):
        fr = int(round(x["t"] * pose.fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        hips, heels = ([pose.pt(f"{s}_{j}")[fr] for s in "lr"] for j in ("hip", "heel"))
        if not ok or not np.isfinite(np.array(hips + heels)).all():
            continue
        hip, heel = (hips[0] + hips[1]) / 2, max(heels, key=lambda q: q[1])
        leg = float(heel[1] - hip[1])
        P = lambda q: (int(round(q[0])), int(round(q[1])))      # noqa: E731
        other = heel[0] - (1 if x["side"] == "right" else -1) * x["gap"] * rear["leg_px"]
        cv2.line(img, P((other, heel[1] - 0.45 * leg)), P((other, heel[1] + 0.06 * leg)), white, 2, cv2.LINE_AA)
        cv2.circle(img, P(heel), 7, amber, -1, cv2.LINE_AA)
        half = int(0.62 * leg)
        x0 = int(np.clip(hip[0] - half, 0, max(0, pose.width - 2 * half)))
        y0, y1 = int(np.clip(hip[1] - 0.25 * leg, 0, pose.height)), int(np.clip(heel[1] + 0.15 * leg, 0, pose.height))
        name = f"rear_{k}.jpg"
        cv2.imwrite(str(out_dir / name), img[y0:y1, x0:x0 + 2 * half], [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append({"file": name, "t": x["t"], "side": x["side"], "gap": x["gap"]})
    cap.release()
    return out


def analyze_video(video: Path, out_dir: Path, speed_ms: float | None = None, height_cm: float | None = None,
                  capture_fps: float | None = None, llm_model: str | None = None,
                  model: Path = DEFAULT_MODEL, progress: Callable[[str], None] = lambda s: None,
                  pose_cache: Path | None = None, pose_out: Path | None = None) -> dict:
    """pose_out, if given, receives the tracked pose (.npz) for playback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if pose_cache and pose_cache.exists():
        progress("Loading saved body tracking")
        pose = PoseSeq.load(pose_cache)
        pose.source = str(video)
        if capture_fps:
            pose.fps = float(capture_fps)
    else:
        progress("Tracking the runner in every frame")
        pose = extract(video, model, capture_fps)
        if pose_cache:
            pose_cache.parent.mkdir(parents=True, exist_ok=True)
            pose.save(pose_cache)
    if pose_out:
        pose.save(pose_out)
    progress("Finding landings and measuring them")
    findings, side = build_findings(pose, speed_ms, height_cm, llm_model=None)
    if side is not None and side.steps:
        progress("Saving landing frames")
        findings["key_frames"] = _clean(key_frames(video, pose, side, out_dir))
    else:
        findings["key_frames"] = []
    if findings.get("rear", {}).get("ok"):
        progress("Saving landing frames")
        findings["rear"]["frames"] = _clean(rear_frames(video, pose, findings["rear"], out_dir))
    if llm_model and not findings.get("rear", {}).get("ok"):
        progress("Writing feedback")
        attach_feedback(findings, load_rule("overstride"), llm_model)
    return findings
