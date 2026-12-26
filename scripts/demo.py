"""No-download demo: analyse a public sample clip from its cached pose and write the report.

    uv run python scripts/demo.py                         # s003, speed estimated from the video
    uv run python scripts/demo.py --speed 3.0 --height 172

It skips the MediaPipe step (the pose for Arellano et al. 2015's clips S3-S6 is committed under
tests/fixtures/pose/), so it needs no model, no video and no network, and runs in a couple of seconds.
The full path from a video is `gaitcoach analyze VIDEO` (see README).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gaitcoach.cli import report_md  # noqa: E402
from gaitcoach.feedback import LEVEL_TEXT  # noqa: E402
from gaitcoach.pipeline import build_findings  # noqa: E402
from gaitcoach.pose import PoseSeq  # noqa: E402

DEFAULT_POSE = REPO / "tests" / "fixtures" / "pose" / "s003.npz"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pose", type=Path, default=DEFAULT_POSE, help="cached pose (.npz) to analyse")
    ap.add_argument("--speed", type=float, help="treadmill speed in m/s (Arellano 2015 states 3.0 for s003)")
    ap.add_argument("--height", type=float, help="runner height in cm (not published for s003)")
    ap.add_argument("--out", type=Path, default=REPO / "out" / "demo")
    args = ap.parse_args(argv)

    pose = PoseSeq.load(args.pose)
    pose.source = f"arellano2015_{args.pose.stem}.mov"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # all-NaN medians on untracked frames are expected
        findings, _ = build_findings(pose, args.speed, args.height)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "findings.json").write_text(json.dumps(findings, indent=1, allow_nan=False))
    (args.out / "report.md").write_text(report_md(findings))
    print(f"{LEVEL_TEXT[findings['verdict']['level']]}  ->  {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
