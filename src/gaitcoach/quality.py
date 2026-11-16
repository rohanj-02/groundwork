"""Decide whether a clip can be judged at all, and say why not."""
from __future__ import annotations

import numpy as np

from .pose import PoseSeq
from .side import SideAnalysis

MIN_TRACKED = 0.80
MIN_VALID_LEG = 0.70
MIN_LEG_PX = 100
MIN_STEPS = 8
MIN_FPS = 24
CADENCE_RANGE = (120, 230)


def classify_view(pose: PoseSeq) -> str:
    """"side" or "front_back", from how far apart the hips appear relative to the torso."""
    hips = np.abs(pose.pt("l_hip")[:, 0] - pose.pt("r_hip")[:, 0])
    torso = np.linalg.norm(
        (pose.pt("l_shoulder") + pose.pt("r_shoulder")) / 2 - (pose.pt("l_hip") + pose.pt("r_hip")) / 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = hips / torso
    if not np.isfinite(r).any():
        return "unknown"
    return "side" if float(np.nanmedian(r)) < 0.2 else "front_back"


def tracked_fraction(pose: PoseSeq) -> float:
    return float(np.isfinite(pose.pt("l_hip")[:, 0]).mean()) if pose.n_frames else 0.0


def gate(pose: PoseSeq, view: str, side: SideAnalysis | None) -> dict:
    """{"ok": bool, "reasons": [...], "warnings": [...], "metrics": {...}}"""
    reasons, warnings = [], []
    tracked = tracked_fraction(pose)
    metrics = {"tracked_frames": tracked, "fps": pose.fps, "frames": pose.n_frames,
               "duration_s": pose.n_frames / pose.fps if pose.fps else 0.0, "view": view}
    if tracked < MIN_TRACKED:
        reasons.append(f"The runner was tracked in only {tracked:.0%} of frames; at least {MIN_TRACKED:.0%} is needed. "
                       "Motion blur, poor light or a partly hidden body are the usual causes.")
    if pose.fps < MIN_FPS:
        reasons.append(f"The frame rate is {pose.fps:.0f} per second; at least {MIN_FPS} is needed.")
    elif pose.fps < 50:
        warnings.append(f"Filmed at {pose.fps:.0f} frames per second. Landing is located to about 10 ms on average "
                        "at this rate; 60 or more gives steadier per-step values.")
    if view != "side":
        reasons.append("This does not look like a side view. Overstriding can only be judged from the side.")
    if side is not None:
        metrics.update(leg_px=side.leg_px, valid_leg_frames=side.valid_leg_frac, steps=len(side.steps),
                       cadence_spm=side.cadence_spm)
        reasons += [p[0].upper() + p[1:] + "." for p in side.problems]
        if np.isfinite(side.leg_px) and side.leg_px < MIN_LEG_PX:
            reasons.append(f"The runner is small in the frame (leg about {side.leg_px:.0f} pixels; "
                           f"{MIN_LEG_PX} or more is needed). Move the camera closer or film at higher resolution.")
        if side.valid_leg_frac < MIN_VALID_LEG:
            reasons.append(f"The legs were measurable in only {side.valid_leg_frac:.0%} of frames.")
        if not side.problems and len(side.steps) < MIN_STEPS:
            reasons.append(f"Only {len(side.steps)} landings were measured; at least {MIN_STEPS} are needed. "
                           "Film for 10 seconds or longer.")
        if np.isfinite(side.cadence_spm) and not CADENCE_RANGE[0] <= side.cadence_spm <= CADENCE_RANGE[1]:
            reasons.append(f"The step rate came out at {side.cadence_spm:.0f} per minute, which is outside the "
                           "plausible range for running. If this is a slow-motion clip, enter the real capture frame rate.")
        if not side.sides_resolved and side.steps:
            warnings.append("Left and right legs could not be told apart reliably, so results are not split by leg.")
    return {"ok": not reasons, "reasons": reasons, "warnings": warnings, "metrics": metrics}
