# Stride length: validation on Fukuchi 2017

**What is measured.** On a treadmill, stride length is belt speed times stride time. A stride is two steps, so
stride time is 120 / step rate in steps per minute. Groundwork computes stride length in two ways:
- in leg lengths, from the speed in leg lengths per second;
- in metres, from the entered speed, or else from the video speed times a leg length taken from the runner's height
  (172 cm when no height is entered).

The range shown follows the speed's range (`verdict.stride_length`).

**Truth.** For each Fukuchi 2017 running trial, the true stride length is the belt speed times the median stride time
between force-plate contacts. Figshare 4543435, CC BY 4.0; treadmill at 2.5, 3.5 and 4.5 m/s.

**Estimate.** The trial's mocap joint centres go through the same code a video does:
- projected to the sagittal plane;
- downsampled to a video frame rate;
- optionally jittered by 10 mm per keypoint;
- then `analyze_side`, `resolve_speed` and `stride_length`.

Three cases:
- **A:** speed and height entered.
- **B:** speed estimated from the video, height entered.
- **C:** speed estimated from the video, no height (172 cm assumed).

RBDSinfo.txt lists heights for 84 of the 95 trials, so B uses those 84.

Command: `uv run python scripts/validate_stride.py --root data/fukuchi2017`. Run on 13 Dec 2026; the trials were
loaded from the cached pickle of the same files.

Each cell gives the relative error: median (10th to 90th percentile of runners), then the median of the absolute
error.

95 trials from 39 runners; true stride 1.67 to 3.33 m
| fps | jitter (mm) | measured | A: speed + height entered | B: speed from video, height entered | B in leg lengths | C: speed from video, height assumed |
|---|---|---|---|---|---|---|
| 50 | 0 | 95/95 (B: 84) | -0.0% (-0.5 to +0.5); \|err\| median 0.3% | +2.4% (-2.6 to +6.6); \|err\| median 3.1% | +0.4% (-1.5 to +1.8); \|err\| median 0.9% | -0.5% (-8.2 to +9.4); \|err\| median 3.8% |
| 30 | 0 | 95/95 (B: 84) | -0.0% (-0.5 to +0.5); \|err\| median 0.3% | +2.5% (-2.6 to +6.7); \|err\| median 3.2% | +0.6% (-1.4 to +1.9); \|err\| median 0.9% | -0.4% (-8.2 to +9.4); \|err\| median 3.9% |
| 50 | 10 | 95/95 (B: 84) | -0.0% (-0.5 to +0.5); \|err\| median 0.3% | +2.4% (-2.7 to +6.8); \|err\| median 3.3% | +0.1% (-2.7 to +2.1); \|err\| median 1.1% | -0.2% (-8.3 to +9.3); \|err\| median 4.4% |
| 30 | 10 | 95/95 (B: 84) | -0.0% (-0.5 to +0.5); \|err\| median 0.3% | +1.9% (-3.3 to +7.9); \|err\| median 2.7% | +0.1% (-2.9 to +2.1); \|err\| median 1.1% | -1.1% (-8.0 to +9.7); \|err\| median 4.3% |

**Reading it**
- With speed entered (A), stride length is as good as the step timing: within ±0.5% for 80% of trials.
- With the speed read from the video and the height entered (B), it is +2% high on average, and −3% to +8% for 80% of
  trials.
  - Most of that comes from turning height into leg length (`LEG_TO_HEIGHT` = 0.49).
  - The same estimate in leg lengths is within −3% to +2% (B in leg lengths).
- With no height (C), the 172 cm guess widens the range to about −8% to +10%.

**Limits.** This is motion capture made to look like keypoints, not MediaPipe on real video.
- Real pose noise, camera perspective and belt-speed errors on video can only add to these errors.
- No clip in this repo has a known true stride, so stride length has not been checked on real video. The Arellano
  2015 clips have no force plates.
- The speed read from real video is given ±10% (`verdict.VIDEO_SPEED_SPREAD`), and that range is the one the report
  shows.
