# Tests

Run from the repo root with the project venv.

| Tier | Command | Needs | Time |
|---|---|---|---|
| fast | `.venv/bin/python -m pytest -m "not data and not slow"` | nothing outside `src/` | ~3 s |
| data | `.venv/bin/python -m pytest -m data` | `data/cache/s00N.npz`, `data/clips/*.mov`, `data/fukuchi2017/` (tests skip if a file is missing) | ~1 s |
| llm | `.venv/bin/python -m pytest --run-llm -m llm` (or `GAITCOACH_RUN_LLM=1`) | a running Ollama with the model (`--llm-model`, default `llama3.1:8b`). The sandbox blocks localhost, so run this outside it | depends on the model |
| everything | `.venv/bin/python -m pytest` | runs fast + data + slow; llm tests are skipped unless asked for | ~3 s |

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
