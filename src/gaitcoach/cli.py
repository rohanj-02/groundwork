"""gaitcoach analyze VIDEO [VIDEO...]  |  gaitcoach serve"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .feedback import LEVEL_TEXT


def report_md(f: dict) -> str:
    v = f["verdict"]
    lines = [f"# Running form report: {f['video']}", "", f"**{LEVEL_TEXT[v['level']]}**", "", f["feedback"]["summary"], ""]
    if f["quality"]["reasons"]:
        lines += ["## Why this clip could not be judged", ""] + [f"- {r}" for r in f["quality"]["reasons"]] + [""]
    if v["signs"]:
        lines += ["## Measurements", "", "| Sign | Your median (middle half of landings) | Typical at this speed (25th-75th) | Percentile | Evidence |",
                  "|---|---|---|---|---|"]
        for s in v["signs"]:
            nd = 2 if s["unit"] == "leg lengths" else 0
            lines.append(f"| {s['label']} | {s['median']:.{nd}f} ({s['q25']:.{nd}f} to {s['q75']:.{nd}f}) {s['unit']} | "
                         f"{s['reference']['25']:.{nd}f} to {s['reference']['75']:.{nd}f} | {s['percentile']:.0f} | tier {s['evidence_tier']} |")
        sm, sp = f["summary"], f["speed"]
        lines += ["", f"Step rate {sm['cadence_spm']:.0f} per minute over {sm['steps']} landings. "
                      f"Speed {sp['ll_per_s']:.1f} leg lengths per second ({sp['source']}).", ""]
    for n in v["notes"] + f["quality"]["warnings"]:
        lines.append(f"- Note: {n}")
    if f["feedback"]["cues"]:
        lines += ["", "## What to try", ""] + [f"- {c['text']} (evidence tier {c['evidence_tier']})" for c in f["feedback"]["cues"]]
    lines += ["", "## Sources", ""] + [f"- {c}" for c in f["rule"]["citations"].values()]
    lines += ["", f"_{f['rule']['thresholds_note']} This is not medical advice._", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gaitcoach")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse one or more videos")
    a.add_argument("videos", nargs="+", type=Path)
    a.add_argument("--speed", type=float, help="treadmill speed in m/s")
    a.add_argument("--height", type=float, help="runner height in cm")
    a.add_argument("--capture-fps", type=float, help="real capture rate for slow-motion files")
    a.add_argument("--llm", help="Ollama model for the wording, e.g. llama3.1:8b (default: fixed template)")
    a.add_argument("--out", type=Path, default=Path("out"))
    s = sub.add_parser("serve", help="start the web interface")
    s.add_argument("--port", type=int, default=8642)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--llm", help="Ollama model for the wording")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        from .web import serve
        serve(args.host, args.port, args.llm)
        return 0

    from .pipeline import analyze_video
    for video in args.videos:
        out_dir = args.out / video.stem
        # MediaPipe writes a great deal to stderr at the C level; silence it during extraction.
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        try:
            f = analyze_video(video, out_dir, args.speed, args.height, args.capture_fps, args.llm,
                              progress=lambda m: print(f"[{video.name}] {m}", flush=True))
        finally:
            os.dup2(saved, 2)
            os.close(devnull)
        (out_dir / "findings.json").write_text(json.dumps(f, indent=1))
        (out_dir / "report.md").write_text(report_md(f))
        print(f"[{video.name}] {LEVEL_TEXT[f['verdict']['level']]}  ->  {out_dir}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
