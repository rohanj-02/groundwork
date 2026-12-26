"""gaitcoach analyze VIDEO [VIDEO...]  |  gaitcoach serve"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import limits
from .extras import reference
from .feedback import DEFAULT_HEIGHT_CM, LEVEL_TEXT, pct_short
from .verdict import load_rule

_CITE_SHORT = re.compile(r"^([A-Z][A-Za-z'-]+)[^.]*?\.\s.*?(\d{4})")


def _cite_short(citations: dict, keys: list[str]) -> str:
    """'Heiderscheit 2011, Lieberman 2015' from citation keys."""
    out = []
    for k in keys:
        m = _CITE_SHORT.match(citations.get(k, ""))
        out.append(f"{m.group(1)} {m.group(2)}" if m else k)
    return ", ".join(out)


def _advice(f: dict) -> dict:
    if f.get("advice"):
        return f["advice"]
    from .feedback import advice
    return advice(f, load_rule("overstride"))


def _n(x: float, nd: int) -> str:
    """Fixed-point number without a "-0" artefact for values that round to zero."""
    s = f"{x:.{nd}f}"
    return s.lstrip("-") if float(s) == 0 else s


def _item_lines(items: list[dict]) -> list[str]:
    out = []
    for e in items:
        nd = {"leg lengths": 2, "degrees": 0}.get(e["unit"], 0)
        value = f"{_n(e['value'], nd)} {e['unit']}" + (f" (about {_n(e['cm'], 0)} cm)" if e.get("cm") is not None else "")
        typical = (f" Healthy treadmill runners: {e['typical'][0]:.2f} to {e['typical'][1]:.2f}." if e.get("typical") else "")
        out.append(f"- **{e['label']}:** {value}.{typical} {e['text']}")
    return out


REAR_SUMMARY = "Overstriding can only be checked from the side. From behind, the app checks for narrow steps and a low step rate."


def _check_lines(checks: list[dict]) -> list[str]:
    out = []
    for c in checks:
        out += [f"## {c['label']}: {c['answer']}", "", " ".join(c[k] for k in ("text", "why", "try") if c[k]), ""]
    return out


def _rear_md(f: dict) -> str:
    """A clip filmed from behind: narrow steps and step rate. Overstriding needs a side view."""
    return "\n".join([f"# Running form report: {f['video']}", "", "**Filmed from behind**", "",
                      REAR_SUMMARY, ""] + _check_lines(f["rear"]["checks"])
                     + ["## What was measured", ""] + _item_lines(f["rear"]["items"])
                     + ["", "## Sources", ""] + [f"- {c}" for c in load_rule("steps")["citations"].values()]
                     + [f"- Reference runners: {reference()['source']}", ""])


def report_md(f: dict) -> str:
    """The report a runner reads: verdict, then observation, evidence, interpretation, recommendation and
    confidence, then sources. Refused clips get the reasons and re-filming steps only."""
    rear = f.get("rear") or {}
    if rear.get("ok"):
        return _rear_md(f)
    v, adv, cites = f["verdict"], _advice(f), f["rule"]["citations"]
    level = v["level"]
    lines = [f"# Running form report: {f['video']}", "", f"**{LEVEL_TEXT[level]}**", ""]
    summary = f["feedback"]["summary"]
    if summary.startswith(LEVEL_TEXT[level]):                     # older findings repeated the headline
        summary = summary[len(LEVEL_TEXT[level]):].lstrip()
    lines += [summary, ""]
    if level == "inconclusive":
        if f["quality"]["reasons"]:
            lines += ["## Why this clip could not be judged", ""] + [f"- {r}" for r in f["quality"]["reasons"] + rear.get("reasons", [])] + [""]
        steps = [r["text"] for r in adv.get("recommendation", [])]
        for c in f["feedback"]["cues"]:                               # whatever wording source chose the cues
            if c["text"] not in steps:
                steps.append(c["text"])
        lines += ["## What to do next", ""] + [f"{i}. {s}" for i, s in enumerate(steps, 1)] + [""]
        lines += ["## Sources used by this check", ""] + [f"- {c}" for c in cites.values()]
        lines.append("")
        return "\n".join(lines)

    # 1. observation
    lines += ["## What was measured", "", adv["observation"], ""]
    # 2. evidence
    lines += ["| Sign | Your median (middle half of landings) | Reference runners at this speed (25th to 75th) "
              "| Percentile | Reading | Evidence |", "|---|---|---|---|---|---|"]
    for e in adv["evidence"]:
        if e["role"] == "context":
            continue
        nd = 2 if e["unit"] == "leg lengths" else 0
        label = e["label"] + (" (information only)" if e["role"] == "information" else "")
        lines.append(f"| {label} | {_n(e['value'], nd)} ({_n(e['spread'][0], nd)} to {_n(e['spread'][1], nd)}) {e['unit']} "
                     f"| {_n(e['reference']['25'], nd)} to {_n(e['reference']['75'], nd)} | {pct_short(e['percentile'])} "
                     f"| {e['reading']} | tier {e['evidence_tier']} |")
    cad = next((e for e in adv["evidence"] if e["role"] == "context"), None)
    if cad:
        lines += ["", f"**Step rate among reference runners:** {cad['text']} {cad.get('note', '')}".rstrip()]
    sp = f["speed"]
    st = (f.get("summary") or {}).get("stride")
    if st:
        entered = bool(sp.get("speed_ms"))
        how = "the treadmill speed you entered" if entered else "the speed estimated from the video"
        assumed = f", assuming a height of {DEFAULT_HEIGHT_CM:.0f} cm" if st["height_assumed"] and not entered else ""
        lo, hi = st["range_m"]
        rng = f" ({lo:.2f} to {hi:.2f} m)" if f"{lo:.2f}" != f"{hi:.2f}" else ""
        lines += ["", f"**Stride length (context):** {st['stride_m']:.2f} m{rng}, or "
                      f"{st['stride_ll']:.2f} leg lengths. A stride is two steps; it is {how} times the time per "
                      f"stride{assumed}."]
    lines += ["", f"Speed {sp['ll_per_s']:.1f} leg lengths per second ({sp['source']}); the comparison is made per "
                  "leg length so that runners of different heights can be compared.", ""]
    lines += _check_lines(f.get("checks", []))
    if f.get("extras"):
        lines += ["## More about your run", "", "For information only, not used in the verdict.", ""] + _item_lines(f["extras"]) + [""]
    # 3. interpretation
    lines += ["## What it might mean", "", adv["interpretation"], ""]
    # 4. recommendation
    recs = {r["id"]: r for r in adv["recommendation"]}
    if f["feedback"]["cues"]:
        lines += ["## What to try", ""]
        for i, c in enumerate(f["feedback"]["cues"], 1):
            extra = recs.get(c["id"], {}).get("target_text")
            src = f"; {_cite_short(cites, c['citations'])}" if c["citations"] else ""
            lines.append(f"{i}. {c['text']}" + (f" {extra}" if extra else "") + f" (evidence tier {c['evidence_tier']}{src})")
        lines.append("")
    # 5. confidence
    conf = adv["confidence"]
    lines += ["## How sure is this", "", f"**Confidence: {conf['level']}.** {conf['text']}", ""]
    lines += [f"- {x['text']}" for x in conf["factors"] if x["lowers"]]
    lines += [f"- {x['text']}" for x in conf["factors"] if not x["lowers"]]
    if adv.get("what_would_change"):
        lines.append("- What entering more details would change: " + " ".join(adv["what_would_change"]))
    for n in v["notes"] + f["quality"]["warnings"]:
        if adv.get("what_would_change") and n.startswith("Your speed is uncertain in this clip"):
            continue                                              # said more concretely just above
        lines.append(f"- Note: {n}")
    lines += [f"- Limit: {x}" for x in conf["limits"]]
    lines += ["", "## Sources and evidence", ""] + [f"- {c}" for c in dict.fromkeys([*cites.values(), *load_rule("steps")["citations"].values()])]
    notes = f["rule"].get("signs", {})
    if notes:
        lines += [""]
        for e in adv["evidence"]:
            if e["id"] in notes:
                lines.append(f"- **{e['label']}** (tier {e['evidence_tier']}): {notes[e['id']]['evidence_note']}")
    tiers = f["rule"].get("tiers") or {}
    if tiers:
        lines += ["", "Evidence tiers: " + " ".join(f"{k}: {t}" for k, t in tiers.items())]
    lines += ["", f"_{f['rule']['thresholds_note']}_", ""]
    return "\n".join(lines)


def _in_range(bounds: tuple[float, float], what: str):
    """argparse type: a number inside bounds (the web app's ranges), else a usage error naming them."""
    lo, hi = bounds

    def parse(text: str) -> float:
        try:
            v = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not lo <= v <= hi:                                     # also rejects nan
            raise argparse.ArgumentTypeError(f"{text} is outside {lo:g} to {hi:g} ({what})")
        return v
    return parse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gaitcoach")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse one or more videos")
    a.add_argument("videos", nargs="+", type=Path)
    a.add_argument("--speed", type=_in_range(limits.SPEED_MS, "treadmill speed in m/s; 10 km/h is 2.8 m/s"),
                   help="treadmill speed in m/s (1 to 8)")
    a.add_argument("--height", type=_in_range(limits.HEIGHT_CM, "runner height in cm"),
                   help="runner height in cm (120 to 220)")
    a.add_argument("--capture-fps", type=_in_range(limits.CAPTURE_FPS, "frames per second"),
                   help="real capture rate for slow-motion files (24 to 1000)")
    a.add_argument("--llm", help="model for the wording, e.g. llama3.1:8b for Ollama (default: fixed template; "
                                 "or set GAITCOACH_LLM_MODEL)")
    a.add_argument("--llm-provider", choices=["ollama", "openai", "anthropic"],
                   help="where the model runs (default: ollama, or GAITCOACH_LLM_PROVIDER); hosted ones read "
                        "their key from GAITCOACH_LLM_API_KEY")
    a.add_argument("--out", type=Path, default=Path("out"))
    s = sub.add_parser("serve", help="start the web interface")
    s.add_argument("--port", type=int, default=8642)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--llm", help="model for the wording (see analyze --llm)")
    s.add_argument("--llm-provider", choices=["ollama", "openai", "anthropic"], help="see analyze --llm-provider")
    args = ap.parse_args(argv)

    from .llm import LLMConfigError, config_from
    try:
        llm_cfg = config_from(os.environ, args.llm_provider, args.llm)
    except LLMConfigError as e:
        ap.error(str(e))
    if llm_cfg is not None and llm_cfg.hosted:
        print(f"gaitcoach: feedback wording by {llm_cfg.label}; the findings (numbers and sentences, never the "
              f"video) are sent to {llm_cfg.base_url}", file=sys.stderr, flush=True)

    if args.cmd == "serve":
        from .web import serve
        serve(args.host, args.port, llm_cfg)
        return 0

    from .pipeline import analyze_video
    from .pose import InputError
    rc = 0
    for video in args.videos:
        out_dir = args.out / video.stem
        # MediaPipe writes a great deal to stderr at the C level; silence it during extraction.
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        problem = None
        try:
            f = analyze_video(video, out_dir, args.speed, args.height, args.capture_fps, llm_cfg,
                              progress=lambda m: print(f"[{video.name}] {m}", flush=True))
        except InputError as e:
            problem = e                                           # reported once stderr is back
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(devnull)
        if problem is not None:
            where = f" (looked for {problem.where})" if getattr(problem, "where", None) else ""
            print(f"gaitcoach: {video}: {problem}{where}", file=sys.stderr, flush=True)
            rc = 1
            continue
        (out_dir / "findings.json").write_text(json.dumps(f, indent=1))
        # errors="replace": a character the checker should have refused must not stop the run
        (out_dir / "report.md").write_text(report_md(f), encoding="utf-8", errors="replace")
        print(f"[{video.name}] {LEVEL_TEXT[f['verdict']['level']]}  ->  {out_dir}/report.md")
    return rc


if __name__ == "__main__":
    sys.exit(main())
