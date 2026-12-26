# Cached pose for the public sample clips

`s003.npz` to `s006.npz` are MediaPipe PoseLandmarker (heavy) keypoints, saved with `PoseSeq.save`, for the four
supplementary videos S3 to S6 of:

Arellano CJ, McDermott WJ, Kram R, Grabowski AM. Effect of running speed and leg prostheses on mediolateral foot
placement and its variability. PLoS ONE 2015;10(1):e0115637. doi:10.1371/journal.pone.0115637.
Licence: CC BY 4.0. Only derived keypoints are stored here, not the videos.

s003 and s005 are side views, s004 and s006 rear views. They let the golden regression tests
(`tests/golden/arellano2015.json`) and `scripts/demo.py` run without the videos or the pose model. When
`data/cache/s003.npz` exists (the app writes it), the tests use `data/cache/` instead.

`rear_high`, `rear_low`, `side_high` and `side_low` are the author's own runs at 7.5 and 5.5 mph, tracked the same way and rounded.
Their labels are in `tests/golden/form_labels.json`; the videos are not in the repository.
