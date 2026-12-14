# groundwork (gaitcoach)

Running-form analysis from a single treadmill video. It tracks the runner with MediaPipe, finds every landing,
measures how far the foot lands ahead of the hips, compares that with motion-capture data from hundreds of runners at
the same speed, and writes a report in which every number and claim traces to a measurement or a cited study.

> **Not medical advice.** This is a description of one video clip. It does not diagnose injuries or tell anyone how they
> should run. If something hurts, see a clinician.

**Status:** research prototype, v1 scope is **one rule (overstriding) from a side view on a treadmill**. Other rules
(rear-view pelvic drop and so on) are planned, not built. See [PROGRESS.md](PROGRESS.md) for the current state.

![Annotated landing from a public sample clip](docs/media/landing_s003.jpg)

*One landing from the sample clip: white is a vertical line through the hip, teal the landing leg, amber the distance
measured from hip to ankle at contact. Video: Arellano et al. 2015, PLOS ONE, CC BY 4.0 (face blurred in the original).*

## Why

Open-source running-form tools mostly print "you are overstriding" at a hand-picked threshold. The clinical
literature says validated numeric cut-offs for running kinematics do not exist (Souza 2016), 2D pose models swap left
and right legs, 30 fps video cannot resolve contact timing, and LLM feedback is rarely checked against the numbers.
[PLAN.md](PLAN.md) surveys eight existing projects and the research behind each design choice.

## How it works

```mermaid
flowchart LR
    V[Treadmill video, side view] --> P[MediaPipe PoseLandmarker<br/>two passes: find runner, then track]
    P --> Q{Capture-quality gate}
    Q -- fails --> R[Refuse, with re-filming steps]
    Q -- passes --> S[Landings: peak reach + 30 ms<br/>leading leg, no left/right labels needed]
    S --> M[Per landing: foot ahead of hip,<br/>shin angle, knee bend, step rate]
    M --> C[Percentiles vs reference runners<br/>at the same speed, per leg length]
    M --> SL[Stride length:<br/>belt speed x stride time]
    C --> D[Verdict: not detected / possible /<br/>likely / inconclusive]
    D --> A[Structured advice from a template]
    A -. optional .-> L[LLM rewording: local Ollama<br/>or a hosted API]
    L --> X{Checker: every sentence cites its facts,<br/>numbers and topics traced, no diagnosis}
    X -- rejected twice --> A
```

- **Tracking** runs MediaPipe in two passes: it finds the runner in a few frames per second, then tracks every
  frame inside the runner's region. Both passes run several pose models in parallel threads (`pose.default_workers()`:
  half the cores, at most four). On an Apple M5 Pro this tracks the 480p sample clips at 72 to 102 frames per second,
  against 33 to 43 single-threaded, with the same measurements ([throughput.md](docs/validation/throughput.md)).
- **Landing detection** works from whichever ankle is furthest ahead of the hip, so pose-model left/right swaps do not
  break it. Contact is placed 30 ms after peak forward reach, a delay measured against force plates.
- **Two signs** decide overstriding: foot ahead of hip at landing and shin angle just after landing. A single sign that
  stands out gives "possible"; both give "likely". Knee bend and step rate are shown as information only.
- **Speed** comes from the treadmill setting if entered, otherwise from the lowest toe's speed in the video (plus or
  minus 10%). A speed estimated from video never yields "likely".
- **Stride length** is belt speed times stride time (two steps), the treadmill definition, in metres and leg lengths.
  Against force plates on 95 Fukuchi 2017 trials it is within ±0.5% for 80% of trials when the speed is entered. When
  the speed comes from the video it is within −3% to +8% if the height is entered, and about −8% to +10% with the
  height assumed, which is the default ([stride.md](docs/validation/stride.md)). It is context, not
  part of the verdict.
- **Reference runners:** the Running Injury Clinic dataset (327 healthy runners at self-selected speeds), continued along
  the speed trend of Fukuchi 2017 above its range. Distances are in leg lengths so runners of any height compare.
- **Feedback** is a deterministic template by default. With `--llm`, a language model only rewords it.
  - Each sentence of the model's reply must name the facts it states, from a closed table of computed results.
  - Its numbers must belong to those facts, in the same unit.
  - Naming a measured topic it does not cite rejects the reply, and so does diagnostic language, a dropped hedge or
    an unknown cue ID.
  - After two rejected attempts the template is used.

  [docs/llm_checker.md](docs/llm_checker.md) says exactly what this does and does not guarantee. Evidence tiers and citations for every claim are in
  [src/gaitcoach/rules/overstride.yaml](src/gaitcoach/rules/overstride.yaml) and [docs/advice_audit.md](docs/advice_audit.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`; 3.10 or newer works.

```bash
uv sync --locked --extra dev        # creates .venv from uv.lock
uv run pytest                       # whole suite, a few seconds, no downloads
uv run python scripts/demo.py       # analyse a public sample clip from its cached pose
cat out/demo/report.md
```

The demo needs no model, video or network: the MediaPipe pose for the four sample clips is committed under
[tests/fixtures/pose/](tests/fixtures/pose/). Add `--speed 3.0 --height 172` to see the effect of entering the treadmill
speed (Arellano et al. state 3.0 m/s for this clip; the runner's height is not published).

### From a video

Download the pose model (Google, Apache-2.0, 29 MB) and a sample clip (7.5 MB), then analyse it:

```bash
mkdir -p models data/clips
curl -L -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
curl -L -o data/clips/arellano2015_s003.mov \
  "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0115637.s003"
shasum -a 256 models/pose_landmarker_heavy.task data/clips/arellano2015_s003.mov
# 64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b  models/pose_landmarker_heavy.task
# 11713dabfa99fc5737405f6bf3c51586a6fa2c0810d7e5e919f3fb8266adb96c  data/clips/arellano2015_s003.mov

uv run gaitcoach analyze data/clips/arellano2015_s003.mov --speed 3.0
```

This writes `out/arellano2015_s003/report.md`, `findings.json` and six annotated landing frames. Clips `.s004`
to `.s006` from the same article are the other samples (s004 and s006 are rear views, which the gate refuses for this
rule; s005 is a sprint tracked in too few frames, which the gate also refuses). Options: `--speed` (m/s, 1 to 8),
`--height` (cm, 120 to 220), `--capture-fps` (24 to 1000) for slow-motion files stored at 30 fps; a value outside
its range stops with a usage error. A file that is missing or cannot be read as a video gets a one-line message, the
other videos are still analysed, and the exit code is 1.

### Web interface

```bash
uv run gaitcoach serve              # http://127.0.0.1:8642
```

The server is the Python standard library's. It serves the React + three.js front end in `frontend/` once that has
been built, and otherwise the original single page, which is always at `/classic`. To build the front end you need
Node 20 or newer. Its packages stay in `frontend/node_modules`:

```bash
cd frontend
npm ci              # installs exactly what package-lock.json lists
npm test            # unit tests (vitest)
npm run build       # writes src/gaitcoach/webui/app/, which gaitcoach serve picks up
npm run dev         # optional: live-reloading app on :5173 that talks to a running gaitcoach serve
```

The build output is not committed. The front end adds a 3D replay of the tracked pose: the runner on a belt moving at
the measured speed, each landing marked with the foot-ahead-of-hip distance, and orbit, scrub and slow-motion
controls. One side-on camera does not measure depth, so the left and right limbs are drawn a fixed distance apart.
Each sentence of the feedback can be expanded to show the facts it is based on.

![3D replay of sample clip s003 at a landing](docs/media/replay_s003.jpg)

Either page works the same way: upload a clip or pick a sample from `data/clips/`. Uploads stay on the
machine under `out/web/`. Analysing an upload, or a sample without cached pose in `data/cache/`, needs the pose model
from the step above. A speed or height outside the ranges above is ignored, and the speed is then estimated from the
video (the report says which). A finished report's address (`#job=…`) still opens after the server restarts.

**Who can start an analysis.** The server has no login, so it checks where each request comes from:
- A request that starts an analysis or an upload is accepted from the server's own page (its `Origin` matches the
  address the page was opened at) and from tools that send no `Origin`, such as `curl` or a script.
- A request that another website makes from your browser is refused with 403, before any upload is read or any
  model is called. Otherwise any page you visit while the server runs could start analyses, fill `out/web/` or
  spend a hosted model's credits.
- Every request must name the server as `localhost`, `127.0.0.1`, `[::1]` or an IP address. Anything else is refused,
  which blocks a page that points its own domain name at your machine (DNS rebinding). With `--host 0.0.0.0`, open
  the page by the machine's IP address. To use a name instead, start the server with `--host` set to that name.
- `npm run dev` forwards the page's own address to the server, so the development app passes the same check.

Anyone who can reach the port can still use it. Keep the default `127.0.0.1` unless you trust the network.

### Optional: LLM wording

By default the feedback is a fixed template. A language model can reword it. Each reply goes through the checker
described under "How it works", and after two rejected replies the template is used.

The model is local by default, through [Ollama](https://ollama.com):

```bash
ollama pull llama3.1:8b
uv run gaitcoach analyze data/clips/arellano2015_s003.mov --llm llama3.1:8b
uv run pytest --run-llm -m llm      # live tests against Ollama
```

A hosted model works too. Choose it with a flag or the environment:

| Setting | Flag | Environment variable | Default |
|---|---|---|---|
| Provider: `ollama`, `openai` or `anthropic` | `--llm-provider` | `GAITCOACH_LLM_PROVIDER` | `ollama` |
| Model name at that provider | `--llm` | `GAITCOACH_LLM_MODEL` | none (template) |
| API key, needed by `openai` and `anthropic` | none: environment only | `GAITCOACH_LLM_API_KEY` | none |
| Server address | none | `GAITCOACH_LLM_BASE_URL` | the provider's public API |

```bash
export GAITCOACH_LLM_PROVIDER=openai          # or anthropic
export GAITCOACH_LLM_MODEL=<model name>
export GAITCOACH_LLM_API_KEY=<your key>
uv run gaitcoach analyze data/clips/arellano2015_s003.mov    # or: uv run gaitcoach serve
```

- **`openai`** speaks the OpenAI chat-completions format, so it also covers any server that offers that format: set
  `GAITCOACH_LLM_BASE_URL`, for example to a gateway or a local vLLM or llama.cpp server.
- **`anthropic`** uses the Anthropic Messages API.
- **Errors:** a hosted provider without a key or model stops at start with a usage error. Spaces and line endings
  around the key (a `.env` file saved with CRLF endings) are removed; a key with a space, control character or
  non-ASCII character inside it is refused at start. The key is never written to the findings, the report or an
  error message: a failed call to a hosted provider is recorded by its error type and HTTP status only.
- **What leaves the machine:** a hosted provider receives the prompt, which holds the findings' numbers and the
  engine's own sentences. It never receives the video or any frame. The CLI says so on stderr when a hosted provider
  is in use.
- **Testing:** the hosted backends are covered by mocked tests (`tests/test_llm.py`) and have not been run against a
  live hosted API here.

## Results so far

As recorded in [PROGRESS.md](PROGRESS.md) and [docs/validation/](docs/validation/); none of this is a clinical validation.

- **Contact timing:** peak reach + 30 ms matches force-plate contact; an independent dataset (Krumm 2026) gives a best
  fit of 29.7 to 30.0 ms at 30 to 250 fps ([krumm.md](docs/validation/krumm.md)).
- **Speed from video:** the lowest-toe estimator reads belt speed at a ratio of 1.00 (0.98 to 1.02) in two motion-capture
  datasets. Not yet confirmed on real video.
- **Reference ranges:** 327 healthy RIC runners after quality control. Injured RIC runners land +0.021 leg lengths
  further ahead at the same speed (CI 0.011 to 0.030), cross-sectional only ([ric.md](docs/validation/ric.md)).
- **Sample clip s003:** "possible". Foot ahead of hip is above all 327 reference runners; shin angle is around the 22nd
  percentile.
- **LLM wording:** with the traced checker, local llama3.1:8b wording was shown in 12 of 20 runs and qwen3:8b in 6 of 20,
  over five clips; the rest fell back to the template ([llm_checker.md](docs/llm_checker.md)). The earlier,
  looser validator accepted 9 of 10 and 8 of 10 replies in a partial run. These runs were measured before three rounds
  of review made the checker stricter, so the share shown may now be lower; they have not been re-run.
- **Tests:** synthetic runners with known answers, invariants (for example, more reach never lowers the verdict), golden
  numbers for the four real clips, mocked-LLM and web tests. See [tests/README.md](tests/README.md).

## Limitations

- One rule, side view, treadmill, fixed level camera. Overground and rear-view analysis are not supported yet.
- The offset between MediaPipe keypoints and motion-capture joint centres has not been measured; it is the main open
  validation gap. The 21 degree knee bend on s003 may be such an offset.
- Validation on video rests on four public clips of one runner; there are no hand-labelled or self-recorded sessions.
- At 30 fps a landing is located to about 10 ms on average; 60 fps or more is better.
- Stride length is checked against force plates in motion capture, not on real video: no clip here has a known
  stride. Groundwork processes recorded clips; there is no live-camera mode.
- Reference runners differ from any one user (RIC is mostly recreational, Fukuchi competitive); percentiles say how
  unusual a measure is, not whether it is harmful.

## Datasets and licences

Only the small derived files listed in the last column are in this repository. Raw data and the model live in the
gitignored `data/` and `models/` folders; [docs/datasets/](docs/datasets/) says where each comes from.

| Source | Used for | Licence | In repo |
|---|---|---|---|
| [Running Injury Clinic Kinematic Dataset](https://doi.org/10.25452/figshare.plus.24255795) (Ferber et al. 2024) | Main reference percentiles | CC BY 4.0 (data) | Derived table `src/gaitcoach/data/reference_ric2024.json` |
| [Fukuchi et al. 2017](https://doi.org/10.6084/m9.figshare.4543435) | Speed trend, foot angle, contact-delay calibration | CC BY 4.0 | Derived table `reference_fukuchi2017.json` |
| [Krumm et al. 2026](https://doi.org/10.17605/OSF.IO/KCQTF) | Independent check of contact timing and speed | CC BY 4.0 | No |
| [Riglet et al. 2024](https://doi.org/10.6084/m9.figshare.c.7056797) | MediaPipe vs mocap check (unfinished) | CC0 | No |
| [Arellano et al. 2015](https://doi.org/10.1371/journal.pone.0115637), videos S3 to S6 | Sample clips and golden tests | CC BY 4.0 | Cached pose in `tests/fixtures/pose/`, one frame in `docs/media/` |
| [MediaPipe PoseLandmarker heavy](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Pose model | Apache-2.0 | No |

Guo 2026 was checked and rejected (no raw video); see its note in docs/datasets/.
Rebuilding the reference tables or running the dataset validations needs `uv sync --extra datasets` and the raw data.

## Repository layout

```
src/gaitcoach/   pose.py (MediaPipe), side.py (landings and measures), quality.py (gate), verdict.py (verdict,
                 speed, stride length), reference.py, feedback.py (advice, LLM prompt, fact table and checker),
                 llm.py (Ollama and hosted backends), pipeline.py, cli.py, web.py, webui/ (classic page; app/ is
                 the front-end build), rules/overstride.yaml, data/ (reference tables), loaders for each dataset
frontend/        React + three.js front end (Vite); src/*.test.js are its unit tests
scripts/         build and validate the reference tables; validate_stride.py, bench_pose.py, eval_llm_trace.py,
                 eval_advice.py (advice harness), demo.py
tests/           about 1,700 tests; synth.py makes synthetic runners with known truth
docs/            datasets, validation results, advice audit
PLAN.md          research survey and design; PROGRESS.md: decisions, findings, next steps
```

## Key references

Souza 2016 (videotaped running analysis protocol), Heiderscheit 2011 (step rate), Wille 2014, Bramah 2018,
Napier 2018, Lieberman 2015, Anderson 2022, Ferber 2024, Fukuchi 2017. Full citations with DOIs are in the rule file.

## Licence

TODO(Rohan): no licence has been chosen for the code yet. Data and model licences are listed above.
