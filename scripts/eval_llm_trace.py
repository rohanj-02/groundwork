"""How often a local model's wording passes the traced checker, and why replies are rejected.

Runs feedback.llm_feedback (two attempts, then the template) on five clips that cover every verdict level:
synthetic runners with known answers, the cached pose of sample clip s003, and a refused front view.
Needs a running Ollama with the models named.

    uv run python scripts/eval_llm_trace.py --models llama3.1:8b qwen3:8b --runs 4
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from gaitcoach import feedback as fb  # noqa: E402
from gaitcoach.llm import PROVIDERS, LLMConfig  # noqa: E402
from gaitcoach.pipeline import build_findings  # noqa: E402
from gaitcoach.pose import PoseSeq  # noqa: E402
from gaitcoach.verdict import load_rule  # noqa: E402
from synth import make_runner  # noqa: E402

ENTERED = dict(speed_ms=3.0, height_cm=175.0)


def cases() -> dict[str, dict]:
    pose = REPO / "tests/fixtures/pose/s003.npz"
    out = {
        "likely (synthetic)": build_findings(make_runner(gait="treadmill", reach_ic=0.45)[0], **ENTERED)[0],
        "possible (synthetic)": build_findings(make_runner(gait="treadmill", reach_ic=0.35)[0], **ENTERED)[0],
        "not detected (synthetic)": build_findings(make_runner(gait="treadmill", reach_ic=0.12)[0], **ENTERED)[0],
        "s003, speed entered": build_findings(PoseSeq.load(pose), speed_ms=3.0)[0],
        "refused (front view)": build_findings(make_runner(view="front")[0])[0],
    }
    return out


def kind(reason: str) -> str:
    """A rejection reason without its sentence number and quoted text, for counting."""
    r = re.sub(r"^sentence \d+:? ", "", reason)
    return re.split(r": |\(| but ", r)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama3.1:8b"])
    ap.add_argument("--runs", type=int, default=4)
    args = ap.parse_args()
    rule = load_rule("overstride")
    cs = cases()
    print("| model | clip (verdict) | runs | shown on 1st try | shown after retry | template used |")
    print("|---|---|---|---|---|---|")
    reasons: dict[str, collections.Counter] = {}
    for model in args.models:
        cfg = LLMConfig("ollama", model, PROVIDERS["ollama"]["base_url"])
        reasons[model] = collections.Counter()
        for name, f in cs.items():
            first = retry = fell = 0
            t0 = time.perf_counter()
            for _ in range(args.runs):
                out = fb.llm_feedback(f, rule, cfg, timeout=300.0)
                for errs in out["rejected"]:
                    reasons[model].update({kind(e) for e in errs})
                if out["source"] == "template":
                    fell += 1
                elif out["rejected"]:
                    retry += 1
                else:
                    first += 1
            print(f"| {model} | {name} ({f['verdict']['level']}) | {args.runs} | {first} | {retry} | {fell} |",
                  flush=True)
            print(f"<!-- {time.perf_counter() - t0:.0f} s -->", flush=True)
    for model, c in reasons.items():
        print(f"\nRejection reasons, {model} (counted once per rejected reply):")
        for k, n in c.most_common():
            print(f"- {n} x {k}")


if __name__ == "__main__":
    main()
