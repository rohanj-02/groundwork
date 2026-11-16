"""Plain-language feedback over measured findings.

The verdict and every number are produced by the engine. A language model is
only allowed to phrase a short summary and choose cues from the rule's list;
its output is checked and discarded in favour of a fixed template if it
introduces a number, a cue or a claim the findings do not contain.
"""
from __future__ import annotations

import json
import re

LEVEL_TEXT = {
    "likely": "Overstriding is likely in this clip.",
    "possible": "Overstriding is possible in this clip, but the signs are mixed.",
    "not_detected": "No overstriding was detected in this clip.",
    "inconclusive": "This clip could not be judged.",
}
BANNED = ("injur", "diagnos", "fracture", "tendin", "syndrome", "you will", "guarantee", "cure", "patholog",
          "damage", "arthritis")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def _fmt(sign: dict) -> str:
    return f"{sign['median']:.2f}" if sign["unit"] == "leg lengths" else f"{sign['median']:.0f}"


def _ordinal(p: float) -> str:
    p = round(p)
    if p >= 95:
        return "above the 95th percentile"
    if p <= 5:
        return "below the 5th percentile"
    return f"around the {p}{'th' if 11 <= p % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(p % 10, 'th')} percentile"


def template(findings: dict, rule: dict) -> dict:
    v = findings["verdict"]
    level = v["level"]
    cues = [c for c in rule["cues"] if level in c["when"]]
    if level == "inconclusive":
        summary = LEVEL_TEXT[level] + " " + " ".join(findings["quality"]["reasons"])
    else:
        parts = [LEVEL_TEXT[level]]
        for s in v["signs"]:
            parts.append(f"{s['label']}: {_fmt(s)} {s['unit']}, {_ordinal(s['percentile'])} "
                         "of reference runners at a similar speed.")
        summary = " ".join(parts)
    return {"summary": summary, "cue_ids": [c["id"] for c in cues], "source": "template"}


def allowed_numbers(findings: dict) -> set[str]:
    out = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            for nd in (0, 1, 2):
                out.add(f"{abs(x):.{nd}f}".rstrip("0").rstrip(".") if nd else f"{abs(x):.0f}")
                out.add(f"{abs(x):.{nd}f}")
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(findings.get("verdict", {}))
    walk(findings.get("summary", {}))
    out.update({"5", "30", "75", "90", "95"})        # rule constants that appear in cue text and thresholds
    return out


def validate(reply: dict, findings: dict, rule: dict) -> list[str]:
    """Reasons to reject a model reply; empty means it may be shown."""
    errs = []
    summary = reply.get("summary")
    cue_ids = reply.get("cue_ids")
    if not isinstance(summary, str) or not summary.strip():
        return ["no summary"]
    if not isinstance(cue_ids, list):
        return ["cue_ids is not a list"]
    if len(summary) > 700:
        errs.append("summary too long")
    level = findings["verdict"]["level"]
    known = {c["id"]: c for c in rule["cues"]}
    for cid in cue_ids:
        if cid not in known:
            errs.append(f"unknown cue id: {cid}")
        elif level not in known[cid]["when"]:
            errs.append(f"cue {cid} does not apply to verdict {level}")
    ok_numbers = allowed_numbers(findings)
    for num in re.findall(r"\d+(?:\.\d+)?", summary):
        if num not in ok_numbers and num.rstrip("0").rstrip(".") not in ok_numbers:
            errs.append(f"number not in findings: {num}")
    low = summary.lower()
    for term in BANNED:
        if term in low:
            errs.append(f"diagnostic or outcome term: {term}")
    says_none = bool(re.search(r"\b(no|not|without|isn't|is not|aren't)\b[^.]{0,40}overstrid", low))
    if level in ("likely", "possible") and says_none:
        errs.append("summary contradicts the verdict (says no overstriding)")
    if level == "not_detected" and "overstrid" in low and not says_none:
        errs.append("summary contradicts the verdict (implies overstriding)")
    if level == "likely" and re.search(r"\b(severe|extreme|dangerous)", low):
        errs.append("overstated severity")
    return errs


def _prompt(findings: dict, rule: dict) -> str:
    v = findings["verdict"]
    facts = {
        "verdict": v["level"],
        "signs": [{"label": s["label"], "value": float(_fmt(s)), "unit": s["unit"],
                   "percentile_among_reference_runners": round(s["percentile"])} for s in v.get("signs", [])],
        "cadence_steps_per_min": round(findings["summary"]["cadence_spm"]) if findings.get("summary") else None,
        "notes": v.get("notes", []) + findings["quality"]["warnings"],
        "available_cues": [{"id": c["id"], "text": c["text"]} for c in rule["cues"] if v["level"] in c["when"]],
    }
    return (
        "You are writing a short note to a recreational runner about one video of their running.\n"
        "Use ONLY the facts in the JSON below. Do not add numbers, causes, injuries or medical terms. "
        "Do not change the verdict. Write 2-4 plain sentences addressed to 'you', then choose which cue ids to show.\n"
        'Reply with JSON only: {"summary": "...", "cue_ids": ["..."]}\n\n' + json.dumps(facts, indent=1)
    )


def ollama_feedback(findings: dict, rule: dict, model: str, timeout: float = 120.0) -> dict:
    """Ask a local model for the wording; fall back to the template if it cannot be trusted."""
    import httpx

    fallback = template(findings, rule)
    messages = [{"role": "user", "content": _prompt(findings, rule)}]
    rejected = []
    for _attempt in range(2):
        try:
            r = httpx.post(OLLAMA_URL, timeout=timeout, json={
                "model": model, "messages": messages, "stream": False, "format": "json",
                "options": {"temperature": 0.2}})
            r.raise_for_status()
            content = r.json()["message"]["content"]
            reply = json.loads(content)
        except Exception as e:  # server down, bad JSON, timeout
            rejected.append([f"{type(e).__name__}: {e}"[:200]])
            break
        errs = validate(reply, findings, rule)
        if not errs:
            return {"summary": reply["summary"].strip(), "cue_ids": reply["cue_ids"], "source": f"ollama:{model}",
                    "rejected": rejected}
        rejected.append(errs)
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": "That reply was rejected for: " + "; ".join(errs) +
                      ". Rewrite it using only the facts given. JSON only."}]
    fallback["rejected"] = rejected
    return fallback
