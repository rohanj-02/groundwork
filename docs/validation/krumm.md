# Krumm et al. 2026: independent check of side.py's constants and the Fukuchi reference

Data: 17 adults on a GRAIL dual-belt instrumented treadmill, 32 trials (17 at 2.5 m/s, 15 at 3.33 m/s).
Each trial gives ~165 s of steady running after the belt ramp-up, ~400-500 force-plate contacts.
Plug-in Gait markers at 250 Hz, forces at 1 kHz. See `docs/datasets/krumm2026.md`.

Reproduce: `.venv/bin/python -I scripts/validate_krumm.py --fukuchi --lateral` (~4 min). The run takes
10 s clips of the steady part and resamples them to 250/50/30 fps, with and without 10 mm Gaussian
keypoint jitter. Contacts are at 50 N on the summed belt force. Add `--pose data/cache/s003.npz` to print
the speed estimators for a cached MediaPipe clip.

## Treadmill and contact definition

- **Belt speed matches nominal**: 0.997 (10-90% of trials 0.991-1.002) at 2.5 m/s, 0.999 at 3.33 m/s.
  It is measured as the planted foot's speed with the foot not rotating. A plain mid-stance marker speed
  reads ~1% low because the foot is already rolling. The first 4-10 s of each bout are a ramp-up and are
  excluded.
- Contacts are detected on the **summed** belt force. In 1-21% of landings (median 6%) the first load
  goes onto the other foot's belt, so per-belt onsets would be wrong or ~150 ms late for those steps.
  A 20 N threshold is 2.7 ms (1.8-3.6) earlier than 50 N.
- The dataset's own event list (`EventList_ViconGRF_AllTrials.csv`) is not used. It differs from the
  force onset by −10 to +45 ms depending on the person.

## (a) PEAK_TO_CONTACT_S: confirmed

| fps | jitter | bias of peak+30 ms, ms (median, 10-90% of trials) | within-trial sd | best-fit delay, ms | best delay 2.5 / 3.33 m/s | reach error, LL |
|---|---|---|---|---|---|---|
| 250 | 0 | +0.0 (−16.2, +6.4) | 6.6 | 30.0 (23.6-46.2) | 30.0 / 31.4 | +0.000 (−0.008, +0.033) |
| 50 | 0 | +0.1 (−15.9, +6.7) | 6.6 | 29.9 (23.3-45.9) | 29.8 / 31.1 | −0.001 |
| 30 | 0 | +0.3 (−15.2, +6.9) | 6.5 | 29.7 (23.1-45.2) | 29.6 / 30.6 | −0.004 (−0.013, +0.027) |
| 30 | 10 mm | +0.3 (−15.3, +7.0) | 10.2 | 29.7 (23.0-45.3) | 29.4 / 30.4 | −0.006 (−0.014, +0.026) |

Every contact was found. Fukuchi gave −1 ms (−14 to +8); Krumm gives the same 30 ms, with no frame-rate,
jitter or speed dependence. The runner-to-runner spread (best delay 23-46 ms) is the method's limit:
one runner in ten lands 15 ms later than the model assumes.

## (b) STANCE_SPEED_RATIO: Krumm agrees with 0.70, not 1.0

Ratio = raw backward speed (leg lengths/s) / true belt speed. The value is the median over 10 s clips per
trial; the table gives the median and 10-90% across trials.

| estimator (from keypoints only) | 250 fps | 50 fps | 30 fps | 50 fps, 10 mm | 30 fps, 10 mm |
|---|---|---|---|---|---|
| **side.py** (ankle relative to hip, from the reach peak until the ankle reaches the hip) | 0.67 (0.62-0.71) | 0.71 (0.65-0.76) | 0.74 (0.68-0.78) | 0.69 (0.62-0.73) | 0.70 (0.64-0.75) |
| ankle relative to hip, contact → +0.4 step | 0.82 (0.79-0.85) | 0.82 | 0.82 | 0.82 | 0.82 (0.79-0.84) |
| ankle, image frame, contact → +0.4 step | 0.89 (0.85-0.91) | 0.89 | 0.89 | 0.89 | 0.88 |
| heel, image frame, contact → +0.4 step | 0.95 (0.93-0.97) | 0.95 | 0.96 | 0.95 | 0.95 |
| toe (stance leg by label), +0.25 → +0.55 step | 1.00 (0.99-1.01) | 1.00 | 1.00 | 1.00 (0.98-1.01) | 1.00 (0.98-1.01) |
| **lowest toe, label-free, +0.25 → +0.55 step** | 1.00 (0.99-1.01) | 1.00 | 1.00 | 0.99 (0.98-1.01) | 0.99 (0.98-1.01) |
| lowest toe, label-free, +0.3 → +0.6 step | 1.00 (0.99-1.01) | 1.00 | 1.00 | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) |
| heel/toe regressed on foot rotation, intercept | 1.00 (1.00-1.01) | 1.01 | 1.01 | 0.98 | 0.99 (0.98-1.00) |
| lowest of heels+toes | 1.00 | 1.00 | 1.00 | 0.97 (0.55-1.01) | 0.98 (0.92-1.00) |

- Speed does not matter: side.py gives 0.68 (0.61-0.72) at 2.5 m/s and 0.67 (0.62-0.70) at 3.33 m/s at 250 fps.
- Fukuchi 2017 with the same code (88 trials, after removing artifacts, see below) at 30 fps with 10 mm
  jitter: side.py **0.70 (0.65-0.76)**, lowest toe mid-stance **1.00 (0.98-1.02)**. The two datasets are
  indistinguishable.
- Within a runner, the clip-to-clip IQR across 10 s clips is 0.013 for side.py and 0.002 for the lowest toe.
- side.py's ratio rises with lower frame rates (0.67 → 0.74) because its window starts one frame after the
  reach peak. At high fps that includes most of the ~30 ms before contact, when the foot is still in swing.
- side.py gives **1.01 (0.81-1.19) at 250 fps with jitter**. Its stance window ends at the first sample that
  does not decrease, so with jitter at high fps it ends after 1-3 samples. That would hit 120-240 fps phone
  slow-motion clips.

### Why the ratio is not 1 (force-plate stance, lab frame, backward speed / belt, median of trials)

| % stance | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ankle − hip | 0.51 | 0.75 | 0.81 | 0.83 | 0.87 | 0.91 | 0.92 | 0.87 | 0.75 | 0.62 | 0.51 |
| ankle | 0.49 | 0.77 | 0.88 | 0.93 | 0.96 | 0.97 | 0.93 | 0.84 | 0.69 | 0.54 | 0.44 |
| hip (+ = moving back) | −0.01 | 0.03 | 0.08 | 0.10 | 0.08 | 0.05 | 0.01 | −0.03 | −0.07 | −0.08 | −0.07 |
| heel | 0.62 | 0.90 | 0.96 | 0.97 | 0.98 | 0.99 | 0.96 | 0.87 | 0.69 | 0.51 | 0.39 |
| toe | 0.49 | 0.77 | 0.91 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 0.98 | 0.92 | 0.84 |

Fukuchi's profile is the same to within ±0.04 at every point. Over the in-front-of-hip part of stance
(contact until the ankle is under the hip), ankle − hip = **0.77**. It decomposes into three parts:

1. **Foot roll, about −0.19.** The ankle is a point on the foot ~80 mm above the pivot. While the foot
   rotates (plantarflexing onto the heel at landing, rolling onto the forefoot later), the ankle moves
   forward relative to the belt by ω × lever arm. The foot rotates through almost all of stance and is
   flat only around 30-50% (ω ≈ −0.5 rad/s). On average the ankle runs at 0.81 of belt speed.
2. **Hip braking, about −0.06.** The pelvis moves backward in the lab during braking, at up to 0.10 of
   belt speed by 30% of stance.
3. **side.py's window, a further −0.03 to −0.10 depending on fps.** It starts before contact.

The ratio depends on landing style. Against foot angle at contact, Krumm gives r = −0.62 (ratio ≈ 0.78 −
0.006 × angle) and Fukuchi r = −0.33. A flat landing gives ~0.78 instead of ~0.66 for a 20° heel strike.
Even a flat landing does not reach 1.0, because the hip-braking and window parts remain.

**Landmarks that move at belt speed:** the toe from 40-80% of stance (pivot at the forefoot, toe on the
belt), and the heel from 20-50%. Measured in image coordinates, with no hip subtraction, the toe gives
1.00 ± 0.02 in both datasets at video frame rates with jitter. This matches the RIC agent's Fukuchi
check: a flat-foot window reads 0.93× (0.82-0.99), against 0.95-0.97 here for heel and foot midpoint.
The foot is rarely truly flat, so heel and midfoot points read a few percent low and the toe does not.

### s003 (the one real clip)

`--pose data/cache/s003.npz` gives these estimates:
- side.py 3.34 LL/s.
- Lowest toe 4.00 (mid window) and 3.63 (late window).
- Label-based mid-stance estimators give nonsense (heel 0.34, ankle 0.80 LL/s). MediaPipe swaps
  left/right when the legs cross around mid-stance, so **any stance-foot estimator on real video must be
  label-free**. Mocap hides this.

On s003, side.py / lowest toe = 0.84-0.92, against 0.70 in both mocap datasets. Dividing by 0.70 would
give 4.8 LL/s, which needs a 0.63 m leg (1.28 m tall) to match the stated 3.0 m/s. That is implausible.
The lowest-toe value (3.6-4.0 LL/s) implies a 0.75-0.83 m leg, which is plausible. So the conflict is not
in the mocap constant, which two datasets reproduce. It comes from how side.py's ankle-relative-to-hip
measure behaves on MediaPipe keypoints for this runner. Candidates are a MediaPipe ankle that sits
nearer the heel or moves differently than the malleolus marker, a flat or forefoot landing, or MediaPipe's
temporal smoothing. One clip without a known height cannot separate these. Guo 2026 (video + OptiTrack)
is the test: run the same estimators on its MediaPipe output and on its mocap.

## (c) Overstride measurements vs the Fukuchi reference

Krumm covers 2.59-4.50 LL/s; the Fukuchi reference covers 2.64-6.13. The table compares Krumm with the
Fukuchi line at the same speed, using one median per trial.

| measure | Krumm 2.5 / 3.33 m/s | Fukuchi line, same speed | residual / Fukuchi residual sd | median percentile | below 5th / above 95th |
|---|---|---|---|---|---|
| reach_ic (LL) | 0.195 / 0.242 | 0.202 / 0.239 | −0.17 | 33 | 3% / 3% |
| reach_lr (LL) | 0.133 / 0.164 | 0.142 / 0.160 | −0.19 | 39 | 3% / 3% |
| tibia_ic_deg | 6.4 / 7.9 | 7.3 / 9.1 | −0.46 | 30 | 3% / 3% |
| tibia_lr_deg | −2.1 / −1.7 | −0.6 / −0.2 | −0.59 | 24 | 0% / 3% |
| knee_flex_ic_deg | 9.3 / 11.1 | 8.8 / 9.7 | +0.24 | 59 | 3% / 9% |
| contact_time_s | 0.287 / 0.238 | 0.271 / 0.240 | +0.27 | 69 | 0% / 6% |
| cadence_spm | 158 / 166 | 159 / 169 | −0.25 | 41 | 0% / 0% |
| foot_incl_ic_deg | 19.3 / 21.8 | 11.7 / 12.6 | +0.96 | 85 | 0% / 22% (not comparable) |

The two datasets agree within 0.6 residual SD on every overstride measure, and no more Krumm runners fall
outside Fukuchi's 5-95% band than expected (≤ 9% vs 10%).

**Marker convention.** Krumm's knee and ankle are lateral markers; Fukuchi uses the medial-lateral
midpoint. Recomputing Fukuchi with its own lateral markers measures the shift, lateral minus midpoint:
reach_ic −0.018 LL (−0.024 to −0.011), tibia_ic −2.4°, tibia_lr −1.8°, knee flexion +3.1°, leg length
+1.4%. Removing it moves the Krumm residuals to reach +0.36, tibia_ic +0.55, tibia_lr +0.06 and knee −0.49
SD. Agreement is no better and no worse on average. foot_incl uses different foot markers (HEE/TOE vs heel
bottom and MT1/MT5) and a mid-stance reference instead of a static trial, so it is not comparable.

**Pooling.** `data/cache/krumm_trials.pkl` holds a list of 32 dicts. The keys match `build_reference.py`
rows (`subject` prefixed `krumm-`, `speed_ms`, `speed_ll`, `leg_mm`, the 8 measures) plus `dataset`,
`condition`, `n_steps`, `belt_speed_ms` and `height_mm`. To pool, in `build_reference.main()` after
building `rows`:

```python
rows += [dict(r, foot_incl_ic_deg=float("nan")) for r in pickle.load(open(REPO / "data/cache/krumm_trials.pkl", "rb"))]
```

Then use nan-aware fits: mask NaNs before `np.polyfit`, as well as in the percentiles. The by-speed print
only lists 2.5/3.5/4.5 m/s. Krumm adds 17 people at the slow end only (≤ 4.5 LL/s). It is not a different
population in these measures, so pooling mainly tightens the 2.6-4.5 LL/s band.

## Fukuchi data problems found on the way (affects the current reference)

- **RBDS029, RBDS030, RBDS032: the T25, T35 and T45 marker and force files are byte-identical** (md5).
  The "3.5" and "4.5 m/s" trials are copies of the 2.5 m/s recording: the belt speed recovered from the
  toe is 0.71 × 3.5 and 0.55 × 4.5 = 2.5 m/s. Six of the 101 reference trials have the wrong speed.
  Dropping them narrows the reach_ic residual SD from 0.033 to 0.027 LL and raises the line at 5 LL/s from
  0.277 to 0.285. They should be excluded in `validate_side.load_all` / `build_reference.py`.
- Seven trials have one MT1 marker missing throughout, so that foot's toe is NaN. They are harmless for
  the reference, but break foot-based speed checks.

## Recommendations for side.py (not applied)

1. `PEAK_TO_CONTACT_S = 0.03`: **keep.** Krumm best fit is 29.7-30.0 ms at every frame rate and jitter
   level, and 29.6 / 30.6 ms at 2.5 / 3.33 m/s.
2. `STANCE_SPEED_RATIO = 0.70`: **correct for the current estimator** (Krumm 0.70, 10-90% 0.64-0.75 at
   30 fps with 10 mm jitter; Fukuchi 0.70, 0.65-0.76), but the ±10% runner spread and its dependence on
   landing style and fps are inherent. The best value is 0.72 at 30 fps and 0.70 at 50 fps without jitter.
   **Better: replace the estimator.** Use the backward speed of the **lowest toe keypoint in image
   coordinates** (label-free, per frame the toe with the larger image y), as a linear slope from
   contact + 0.25 to contact + 0.55 step periods, median over steps. Its ratio is 1.00 (0.98-1.02) in
   both datasets at 30-50 fps with 10 mm jitter, so `STANCE_SPEED_RATIO` becomes 1.0 and the
   "raw to raw/0.60" band can shrink to about ±5% (pending real-video confirmation). This requires a
   fixed camera; keep the hip-relative estimate as a fallback when the camera pans.
3. Make side.py's stance window end at a fixed fraction of the step period (or use a smoothed reach
   signal) instead of at the first non-decreasing sample, which breaks at ≥120 fps with jitter.
