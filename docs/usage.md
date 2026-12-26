# Using groundwork

Setup, the command line, the web page and the optional language model. For what the project is, see the
[README](../README.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`; 3.10 or newer works.

```bash
uv sync --locked --extra dev        # creates .venv from uv.lock
uv run pytest                       # whole suite, a few seconds, no downloads
uv run python scripts/demo.py       # analyse a public sample clip from its cached pose
cat out/demo/report.md
```

The demo needs no model, video or network: the MediaPipe pose for the four sample clips is committed under
[tests/fixtures/pose/](../tests/fixtures/pose/). Add `--speed 3.0 --height 172` to see the effect of entering the treadmill
speed (Arellano et al. state 3.0 m/s for this clip; the runner's height is not published).

## From a video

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

## Filmed from behind

Upload or analyse a clip from behind the treadmill the same way. The report checks for narrow steps and a low step rate, and draws where the feet land next to a typical runner's. Overstriding can only be checked from the side.

Steps are narrow when the heels would overlap by more than half (less than 0.042 leg lengths between their middles), and clear at a whole heel width or more (0.084). In between is borderline.

Step width is the sideways distance between one foot and the line through the feet before and after it, so a camera that isn't straight behind the runner doesn't change it. Expect an error of about 2 cm.

Keep both feet in view, and make sure nobody else is standing close to the runner. If the video is mirrored, left and right are swapped.

## Web interface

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

## Optional: LLM wording

By default the feedback is a fixed template. A language model can reword it. Each reply goes through the checker
described in [llm_checker.md](llm_checker.md), and after two rejected replies the template is used.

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

## More detail

[Method, results and limits](results.md) and [datasets and licences](datasets/README.md).
