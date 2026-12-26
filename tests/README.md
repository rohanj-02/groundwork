# Tests

Run from the repo root with the project venv.

Times measured on the development Mac on 14 Dec 2026; they vary with load.

| Tier | Command | Needs | Time |
|---|---|---|---|
| fast | `.venv/bin/python -m pytest -m "not data and not slow"` | nothing outside `src/` | about 10-20 s |
| data | `.venv/bin/python -m pytest -m data` | `data/cache/s00N.npz`, `data/clips/*.mov`, `data/fukuchi2017/` (tests skip if a file is missing) | about 20 s |
| llm | `.venv/bin/python -m pytest --run-llm -m llm` (or `GAITCOACH_RUN_LLM=1`) | a running Ollama with the model (`--llm-model`, default `llama3.1:8b`). The sandbox blocks localhost, so run this outside it | depends on the model |
| everything | `.venv/bin/python -m pytest` | runs fast + data + slow; llm tests are skipped unless asked for | about 1-1.5 min, of which the engine-sentence sweep is 25-40 s |

Markers are registered in `pyproject.toml` (`data`, `slow`, `llm`). `xfail_strict = true` is on: a
test marked `xfail(reason="BUG: ...")` documents a known bug, and the run fails when the bug is fixed
and the test starts passing. Remove the marker then. `-rfEsxX` prints skip and xfail reasons at the end.

## Layout

- `synth.py`: synthetic runners with a known answer. `make_runner(**kw)` returns `(PoseSeq, Truth)`.
  `gait="treadmill"` gives exact contact times, reach at contact and belt speed. The other options
  add trouble: facing, shin lean, scale, label swaps, jitter, dropped frames, a hidden far leg,
  bystander frames, slow-motion files with the wrong frame rate, short clips and front views.
- `conftest.py`: the `--run-llm` / `--llm-model` options, data paths and `need(path)` (skips when
  data is missing), and a `rule` fixture.
- One file per module: `test_pose`, `test_side`, `test_quality`, `test_reference`, `test_pipeline`,
  `test_cli`, `test_web` (drives the HTTP handler through a fake socket, so no port is opened),
  `test_fukuchi`.
- `test_invariants.py`: properties of `build_findings` over many runners. Findings are strict JSON.
  More reach never lowers the percentile or the verdict. Refused clips only suggest refilming.
  Speed estimated from video is never "likely". Every number in a summary comes from the findings.
- `test_feedback_llm.py`: `ollama_feedback` with `httpx.post` mocked (accept, retry, fallback, server
  down), plus two opt-in live tests.
- `test_regression_data.py` and `golden/arellano2015.json`: the four real cached clips checked
  against golden numbers with tolerances.
- `test_core.py`: the original ten tests.
- `test_trace.py`: the feedback checker (`feedback.trace` and `validate`); see `docs/llm_checker.md`.
- `test_engine_sentences.py` (slow, 25-40 s) and `golden/engine_sentences_rejected.tsv`: every
  sentence of every fact's text, about 8,200 of them, restated as written and checked. The engine
  sentences the checker rejects on purpose are listed by shape, count and reason; any other
  rejection, or a change to the list, fails the test.
- `test_advice.py`, if present, belongs to the feedback and report work and is not maintained here.

## Updating the golden numbers

After a deliberate engine change moves the real-clip numbers:

```
.venv/bin/python tests/test_regression_data.py            # print golden vs current
.venv/bin/python tests/test_regression_data.py --update   # rewrite measured values in golden/arellano2015.json
```

`--update` rewrites the measured `value` fields and landing counts. It keeps the tolerances and the
expected verdict sets, because those are judgement calls. If a verdict is meant to change, edit
`levels` by hand and record the reason in PROGRESS.md.

## Updating the list of rejected engine sentences

After a reviewed change to the checker's strictness:

```
uv run python tests/test_engine_sentences.py --update   # rewrite golden/engine_sentences_rejected.tsv
```

This is a separate command, never a test run: a pytest run only compares, and fails if
`GAITCOACH_UPDATE_ENGINE_SWEEP` is set, so a variable left set cannot fold a regression into the
list. The command prints the diff and exits with status 1 when the list changed. Review the diff
before committing it with the change that caused it: a `+` line is an engine sentence the checker
now rejects.
