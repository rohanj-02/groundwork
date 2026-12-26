"""The engine's own sentences, restated as written, are checked as before: the cycle-4 review's engine sweep.

The sweep restates every sentence of every fact's text (feedback.fact_table), about 8,200 sentences, on:
- 160 synthetic runners (10 reaches, 2 frame rates, 4 speeds, height entered or not);
- the four sample clips at 18 speed and height settings;
- every test scenario.
Each sentence cites the facts auto_trace finds plus the fact it came from, and is sent with the clip's confidence
sentence, as a model restating it would.

The checker rejects some of them on purpose (a fragment that names no topic, an unhedged knee sentence on a possible
clip, "(not a sign of overstriding)" on a possible clip, ...). Those are listed in
tests/golden/engine_sentences_rejected.tsv by shape (level, fact id, the sentence with every number written as N),
with how many times the shape is rejected and why. The tests fail when an engine sentence outside that list is
rejected, and when the list no longer matches (a listed sentence that now passes, or is rejected for another
reason), so a change in strictness is seen and reviewed.

After a reviewed change, rewrite the list with a separate command, never a test run:
    uv run python tests/test_engine_sentences.py --update
It prints the diff and exits with status 1 when the list changed, so the change is reviewed and committed with the
change that caused it. A test run with GAITCOACH_UPDATE_ENGINE_SWEEP set fails instead of rewriting anything.
"""
from __future__ import annotations

import collections
import itertools
import difflib
import os
import re
import sys

import pytest

from gaitcoach import feedback as fb
from gaitcoach.pipeline import build_findings
from gaitcoach.pose import PoseSeq
from conftest import FIXTURE_POSE, GOLDEN
from synth import make_runner
from test_invariants import SCENARIOS, findings_for

pytestmark = pytest.mark.slow
BASELINE = GOLDEN / "engine_sentences_rejected.tsv"
HEADER = "# count\tlevel\tfact\tsentence (numbers as N)\twhy rejected"


def _cases():
    for reach, fps, sp, h in itertools.product((0.12, 0.2, 0.25, 0.28, 0.3, 0.33, 0.35, 0.38, 0.42, 0.45),
                                               (30.0, 60.0), (None, 2.5, 3.0, 4.0), (None, 175.0)):
        yield lambda reach=reach, fps=fps, sp=sp, h=h: build_findings(
            make_runner(gait="treadmill", reach_ic=reach, fps=fps)[0], sp, h)[0]
    for clip in ("s003", "s004", "s005", "s006"):
        for sp, h in itertools.product((None, 2.5, 3.0, 3.5, 4.0, 5.0), (None, 165.0, 185.0)):
            yield lambda clip=clip, sp=sp, h=h: build_findings(PoseSeq.load(FIXTURE_POSE / f"{clip}.npz"), sp, h)[0]
    for name in SCENARIOS:
        yield lambda name=name: findings_for(name)


def _shape(text: str) -> str:
    return re.sub(r"-?\d+(?:\.\d+)?", "N", " ".join(text.split()))


def _why(errs: list[str]) -> str:
    return " | ".join(sorted({_shape(re.sub(r"^sentence \d+", "sentence N", e)) for e in errs}))


def _refuse_update_mode():
    if os.environ.get("GAITCOACH_UPDATE_ENGINE_SWEEP"):
        pytest.fail("GAITCOACH_UPDATE_ENGINE_SWEEP is set, but a test run never rewrites the list: unset it, and rewrite "
                    "the list with `uv run python tests/test_engine_sentences.py --update` after reviewing the change")


@pytest.fixture(scope="module")
def sweep(rule):
    _refuse_update_mode()
    return _sweep(rule)


def _sweep(rule):
    """(number of sentences, Counter of (level, fact, shape, why) over the rejected ones)."""
    total, rejected = 0, collections.Counter()
    for make in _cases():
        f = make()
        conf = f["advice"].get("confidence") or {}
        extra = [{"text": conf["text"], "facts": ["confidence"]}] if conf.get("level") else []
        cues = fb.available_cue_ids(f, rule)[:1]
        for fid, fact in fb.fact_table(f, rule).items():
            for sent in fb._sentences(fact["about"]):
                ids = list(dict.fromkeys(fb.auto_trace(sent, f, rule)[0]["facts"] + [fid]))
                errs = fb.trace({"sentences": [{"text": sent, "facts": ids}] + extra, "cue_ids": cues}, f, rule)
                total += 1
                if errs:
                    rejected[(f["verdict"]["level"], fid, _shape(sent), _why(errs))] += 1
    return total, rejected


def _listing(total, rejected) -> str:
    lines = [f"{n}\t" + "\t".join(k) for k, n in sorted(rejected.items())]
    return f"# sentences: {total}\n{HEADER}\n" + "\n".join(lines) + "\n"


def _baseline():
    total, out = None, collections.Counter()
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        if line.startswith("# sentences:"):
            total = int(line.split(":")[1])
        elif line and not line.startswith("#"):
            n, *key = line.split("\t")
            out[tuple(key)] = int(n)
    return total, out


def _show(c: collections.Counter) -> str:
    return "\n".join(f"  {n} x [{lv} | {fid}] {s!r}\n      -> {why}" for (lv, fid, s, why), n in sorted(c.items()))


def test_no_engine_sentence_is_newly_rejected(sweep):
    total, rejected = sweep
    _, listed = _baseline()
    by_shape = collections.Counter()
    for (lv, fid, s, _), n in listed.items():
        by_shape[(lv, fid, s)] += n
    seen = collections.Counter()
    for (lv, fid, s, _), n in rejected.items():
        seen[(lv, fid, s)] += n
    new = collections.Counter({k: n for k, n in rejected.items() if seen[k[:3]] > by_shape[k[:3]]})
    assert not new, f"engine sentences rejected that the list does not hold:\n{_show(new)}"


def test_the_list_of_rejected_engine_sentences_is_current(sweep):
    total, rejected = sweep
    listed_total, listed = _baseline()
    assert total == listed_total, f"the sweep restates {total} sentences; the list was made from {listed_total}"
    gone = listed - rejected
    added = rejected - listed
    assert not gone and not added, (f"no longer rejected as listed:\n{_show(gone)}\n"
                                    f"rejected, not listed:\n{_show(added)}")


def test_a_test_run_never_rewrites_the_list(monkeypatch):
    """The list changes only through `python tests/test_engine_sentences.py --update`, never in a test run, so a
    variable left set in a shell or CI cannot fold a regression into it (cycle 5, finding 12)."""
    before = BASELINE.read_bytes()
    monkeypatch.setenv("GAITCOACH_UPDATE_ENGINE_SWEEP", "1")
    with pytest.raises(pytest.fail.Exception, match="--update"):
        _refuse_update_mode()
    assert BASELINE.read_bytes() == before


if __name__ == "__main__":
    import warnings
    from gaitcoach.verdict import load_rule
    warnings.simplefilter("ignore")
    if "--update" not in sys.argv:
        sys.exit("usage: python tests/test_engine_sentences.py --update   (rewrites " + str(BASELINE.name) + ")")
    old = BASELINE.read_text(encoding="utf-8") if BASELINE.exists() else ""
    new = _listing(*_sweep(load_rule("overstride")))
    if new == old:
        print(f"{BASELINE.name}: unchanged")
        sys.exit(0)
    BASELINE.write_text(new, encoding="utf-8")
    sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "before", "after"))
    sys.exit(f"{BASELINE.name} rewritten: a + line is an engine sentence the checker now rejects. Review the diff "
             "and commit it with the change that caused it.")
