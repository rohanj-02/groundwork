# Datasets, models and licences

Only the small derived files listed in the last column are in this repository. Raw data and the model live in the
gitignored `data/` and `models/` folders; the notes in this folder say where each comes from.

| Source | Used for | Licence | In repo |
|---|---|---|---|
| [Running Injury Clinic Kinematic Dataset](https://doi.org/10.25452/figshare.plus.24255795) (Ferber et al. 2024) | Main reference percentiles | CC BY 4.0 (data) | Derived table `src/gaitcoach/data/reference_ric2024.json` |
| [Fukuchi et al. 2017](https://doi.org/10.6084/m9.figshare.4543435) | Speed trend, foot angle, contact-delay calibration | CC BY 4.0 | Derived table `reference_fukuchi2017.json` |
| [Krumm et al. 2026](https://doi.org/10.17605/OSF.IO/KCQTF) | Independent check of contact timing and speed | CC BY 4.0 | No |
| [Riglet et al. 2024](https://doi.org/10.6084/m9.figshare.c.7056797) | MediaPipe vs mocap check (unfinished) | CC0 | No |
| [Arellano et al. 2015](https://doi.org/10.1371/journal.pone.0115637), videos S3 to S6 | Sample clips and golden tests | CC BY 4.0 | Cached pose in `tests/fixtures/pose/`, video frames in `docs/media/landing_s003.jpg` and `replay_s003.jpg` |
| [MediaPipe PoseLandmarker heavy](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Pose model | Apache-2.0 | No |

Guo 2026 was checked and rejected (no raw video); see [its note](guo2026.md).
Rebuilding the reference tables or running the dataset validations needs `uv sync --extra datasets` and the raw data.
