# groundwork

Local pipeline that checks for overstriding from a side-view treadmill phone video. It tracks body pose, finds each landing, measures how far the foot lands ahead of the hip, and compares the result with 327 healthy runners, adjusted for speed. Low-quality clips are rejected with a reason.

**[Open the demo](https://pages.rohan-jain.com/groundwork/)** for results on six clips.

<table>
<tr>
<td width="38%"><img src="docs/media/landing_7.5mph.jpg" alt="A runner on a treadmill at the moment of landing, with a vertical line through the hip and an arrow to the ankle"></td>
<td width="62%"><img src="docs/media/report_7.5mph.jpg" alt="The report for the same clip: overstriding is possible, with a 3D replay paused at the same landing"></td>
</tr>
</table>

*Same landing at 7.5 mph in the video and in the report. The white line is vertical through the hip, the landing leg is in teal, and the amber arrow shows the measured hip-to-ankle distance.*

## The problem

Overstriding is landing with the foot too far ahead of the hips, making each step act a bit like a brake. Because runners cannot see it while running, checking form normally takes a coach or a motion-capture lab.

Existing open-source video tools tend to use fixed cutoffs without saying where those numbers come from, and they give bad footage the same confident verdict as good footage. Side-view tracking also breaks when one leg hides the other and the pose tracker swaps left and right.

## The solution

Given a side-view clip, groundwork outputs a report with a verdict, landing photos, a 3D replay, and what to try next. Analysis runs on the local machine; if a hosted language model is enabled, it only receives the numbers and report text.

- Landings are found from whichever foot is furthest forward, so left/right swaps from the pose tracker do not break landing detection.
- Measurements are scaled to leg length and compared with motion-capture data adjusted for running speed, so tall and short runners compare fairly.
- Side-view reports also show how much the runner bounces and how far they lean forward (for information). A step rate below 160 steps per minute counts as low, with a target to try.
- Clips filmed from behind are checked for narrow steps (where the left and right footprints overlap) and a low step rate. A drawing shows the runner's footprints next to a typical runner's.
- A quality check runs first: wrong camera angle, too few landings, or poor tracking produces a refusal and steps to re-film.
- Each sentence of the feedback opens to show the measurement behind it. An optional language model can reword the text, and a checker rejects wording that does not match the numbers.

## How it works

```mermaid
flowchart LR
    V[Treadmill video,<br/>filmed side on] --> P[Track the body<br/>with MediaPipe]
    P --> Q{Good enough<br/>to judge?}
    Q -- no --> R[Say why, and<br/>how to re-film]
    Q -- yes --> S[Find every landing]
    S --> M[Measure foot ahead of hip<br/>and shin angle]
    M --> C[Compare with 327 runners,<br/>adjusted for speed]
    C --> D[Verdict: not detected,<br/>possible or likely]
    D --> A[Report and advice<br/>from a fixed template]
    A -. optional .-> L[Language model<br/>rewords it]
    L --> X{Does every sentence<br/>match the numbers?}
    X -- yes --> W[Reworded report]
    X -- no, twice --> A
```

The verdict comes from two measurements: how far the foot lands ahead of the hip, and the shin angle just after landing. If one stands out, or both are fairly high, overstriding is *possible*. If both stand out and the treadmill speed was entered, it is *likely*. The limits and the studies behind each are in [one rule file](src/gaitcoach/rules/overstride.yaml). The limits for step rate and narrow steps are in [a second rule file](src/gaitcoach/rules/steps.yaml). They don't affect the overstriding verdict.

Built with Python, MediaPipe, NumPy, and SciPy, with a React and three.js frontend and about 2,000 tests.

## How well it works

Landing timing matches force-plate data on average: in an independent dataset, the foot touches down about 30 ms after reaching its furthest forward point, which is the delay the app uses. On a running coach's [demo of both styles](https://www.youtube.com/watch?v=xWbk3wIn-OU) with the same runner at the same pace, groundwork returns *not detected* where the coach shows no overstriding and *likely* where the coach says they overstride.

On two clips from behind, the app was compared against frame-by-frame labels from two AI models. It found every labelled step within two frames on the correct foot, and matched both sets of labels on narrow steps.

Mild cases are harder than clear ones, and a tilted camera can change a close result.

## Try it

Requires [uv](https://docs.astral.sh/uv/). The demo runs on a sample clip that is already tracked, so nothing else needs to be downloaded:

```bash
uv sync --locked --extra dev
uv run python scripts/demo.py
cat out/demo/report.md
```

To use your own video, download the pose model once (29 MB) and start the app:

```bash
mkdir -p models
curl -L -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
(cd frontend && npm ci && npm run build)   # the page with the 3D replay; needs Node 20 or newer
uv run gaitcoach serve                     # http://127.0.0.1:8642
```

For a good clip, film side on with a level camera at hip height, keep the whole body in frame, and run at one steady speed for 10 seconds or more (60 fps is better than 30). Enter speed and height if known, since the app's own guess can be off.

The [usage guide](docs/usage.md) covers the command line and the optional language model.

## What's next

Planned, not built yet:

- More from behind: hip drop and knee position, once hip tracking is good enough.
- Horizon correction for a tilted camera, which can currently change a close verdict.
- Testing the verdict on runners a coach has already judged, and using those clips to try a direct foot-against-hip check that does not depend on how other people run.

## Credits

Reference data comes from the [Running Injury Clinic Kinematic Dataset](https://doi.org/10.25452/figshare.plus.24255795)
(Ferber et al. 2024) and [Fukuchi et al. 2017](https://doi.org/10.6084/m9.figshare.4543435), both CC BY 4.0. Sample clips are
from [Arellano et al. 2015](https://doi.org/10.1371/journal.pone.0115637), CC BY 4.0.

The two YouTube clips in the demo are by running coach Fredrik Zillén, with permission for non-commercial use.

**Licence:** code is under the [MIT licence](LICENSE), which does not cover the demo videos. The datasets and pose model keep [their own licences](docs/datasets/README.md).
