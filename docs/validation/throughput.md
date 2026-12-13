# Pose tracking throughput

**What is measured.** Frames of video tracked per second of wall time for the whole of `pose.extract`. That covers
both passes, decoding, and creating the pose models, with the MediaPipe PoseLandmarker heavy model on the CPU. The
clips are the four Arellano 2015 treadmill clips: 853×480 pixels at 30 frames/s, about 10 s each.

**Machine.** Apple M5 Pro (18 cores), macOS (Darwin 27.2.0). Other programs were running, so the load average was
3 to 5.

**How it was made faster.** Two changes, both in `pose.extract`:
- Pass 1 (finding the runner in about six frames per second) shares the sampled frames among several pose models in
  threads. MediaPipe releases the GIL while it infers, and this mode keeps no state between frames, so the result does
  not depend on how many models run.
- Pass 2 (tracking every frame) cuts the clip into consecutive chunks, one per model. Each chunk starts tracking one
  second early and keeps only its own frames, so its tracker has settled where its results begin.

`pose.default_workers()` is half the cores, at most four. `workers=1` is the original single-threaded extraction.

Command: `uv run python scripts/bench_pose.py data/clips/arellano2015_s00{3,4,5,6}.mov`. It runs 3 times per setting,
alternating settings so that load hits them alike, and reports the median with the min to max in brackets.
Run on 13 Dec 2026:

load average before: { 3.21 4.54 4.50 }
| clip | frames | workers | frames/s (median, min-max of runs) | pass 2 frames/s | pass 1 s | pass 2 s | total s |
|---|---|---|---|---|---|---|---|
| arellano2015_s003 | 299 | 1 | 35.2 (35.2-35.3) | 52.9 | 2.82 | 5.65 | 8.49 |
| arellano2015_s003 | 299 | 4 | 86.3 (85.4-86.6) | 115.3 | 0.88 | 2.59 | 3.46 |
| arellano2015_s004 | 301 | 1 | 38.7 (38.3-39.5) | 55.6 | 2.36 | 5.41 | 7.77 |
| arellano2015_s004 | 301 | 4 | 95.1 (95.0-95.7) | 121.5 | 0.67 | 2.48 | 3.17 |
| arellano2015_s005 | 295 | 1 | 34.5 (34.4-34.5) | 47.8 | 2.39 | 6.17 | 8.56 |
| arellano2015_s005 | 295 | 4 | 79.0 (78.3-80.5) | 97.8 | 0.72 | 3.02 | 3.73 |
| arellano2015_s006 | 289 | 1 | 30.9 (30.4-31.0) | 44.4 | 2.85 | 6.51 | 9.37 |
| arellano2015_s006 | 289 | 4 | 71.0 (67.8-71.9) | 92.2 | 0.94 | 3.14 | 4.07 |
load average after: { 4.22 4.56 4.52 }

With one worker the rate depends on how busy the machine is. The same command, run earlier the same day while the
machine was busier, measured 26.6, 29.5, 26.1 and 23.0 frames/s for s003 to s006. Running the analysis end to end
(`gaitcoach analyze data/clips/arellano2015_s003.mov --speed 3.0`, which also loads the model, measures the landings
and saves six frames) took 5.4 s of wall time, against 14.4 s before the change.

**Accuracy is unchanged** (`tests/test_tracking.py`, slow tier). Against the cached pose that the single-threaded
code produced (`tests/fixtures/pose/`):
- s003, s004 and s005 track the same frames;
- the median landmark difference is at most 1 pixel;
- view, verdict and landing count are the same;
- step rate is within 0.5 steps/min, foot-ahead-of-hip within 0.01 leg lengths, and shin angle within 0.5°.

Four workers against one on s003: median landmark difference at most 0.1 pixel, the same landings, and measurements
within 0.01.

s006 is benchmarked but not compared: its cached pose was made by older code and is not reproduced even by the
single-threaded extraction.

**Tried and rejected.** Both changes were faster but moved the measurements, so they are not used:

| Change | s003 frames/s (1 run) | What moved on s003 |
|---|---|---|
| One pose slot in pass 2 instead of two | 36.0 | median landmark shift 12.8 px; 26 landings instead of 24; foot ahead of hip 0.352 instead of 0.336 leg lengths |
| MediaPipe GPU delegate (it does load on this Mac) | 37.0 | median landmark shift 15.8 px; 25 landings instead of 24; shin angle −2.25° instead of −0.82° |

Decoding takes 0.13 to 0.17 s per clip, so skipping decoding of unsampled frames, or decoding in a separate thread,
cannot save much and was not pursued.

**What this does not show.** The test clips are 480p. Higher-resolution video costs more to decode and to pass 1,
although pass 2 works on the runner's crop. A machine with fewer cores gets fewer workers. "30 FPS" here means
processing a recorded clip at least as fast as it plays. It is not a live camera feed: Groundwork has no live-camera
mode.
