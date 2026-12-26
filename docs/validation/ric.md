# Reference ranges from the Running Injury Clinic dataset

November 2026. Dataset details: `docs/datasets/ric2024.md`. Code: `src/gaitcoach/ric.py` and `scripts/build_reference_ric.py` (stages `index`, `fetch`, `measure`, `fukuchi`, `build`, `report`). Output: `src/gaitcoach/data/reference_ric2024.json`, in the same schema as the Fukuchi file, so `reference.load("ric2024")` works unchanged. The full `report` output is in `data/ric2024/report_output.md`.

## What was downloaded

- README and both metadata CSVs (0.8 MB). The archive's central directory came from 4 range requests (0.4 MB). The Matlab code (6 text files, 0.14 MB) was range-read out of Supplemental_materials.zip and read as text only.
- **663 session files, 6.97 GB compressed**, out of the 22.7 GB archive, in 6 minutes. That covers every healthy runner (363 subjects, earliest healthy session each) plus a seeded random 300 of the 895 injured runners who never had a healthy session (earliest injured session). Each file was CRC-checked, cut down to its running part and saved as `data/ric2024/trials/*.npz` (1.3 GB in total).
- Measuring all 663 took 26 s on 8 processes.

## Method

- **Joint centres** (`ric.py`). Hip: the dataset's own rule (trochanter marker plus 25% of the inter-trochanter vector, medially), carried on the pelvis cluster. The marker set has no ASIS/PSIS, so Harrington is not possible. Knee: epicondyle midpoint carried on the thigh cluster. Ankle: malleolus midpoint carried on the shank cluster. These follow `fukuchi.py`. Heel and toe are virtual points on the heel-counter foot plate: most sessions have no MT or toe markers, and the virtual points affect only foot inclination. Forward is the belt direction measured on the planted foot.
- **Contact** comes from `side.analyze_side` at the native 200 Hz (peak reach + 30 ms). There are no force plates. One median per runner.
- **Speed** is `speed_r / 1.02` (see the checks below). It is converted to leg lengths per second with the running sagittal leg, as in Fukuchi.
- **QC**, applied to the healthy group: 36 of 363 excluded, leaving **327 healthy runners (186 women, 141 men; age 19-56, height 157-187 cm, 5-95%)**. Reasons: 17 where the pelvis-carried and thigh-carried hip disagree by more than 60 mm, 14 where the thigh- and shank-carried knee disagree by more than 40 mm, 3 with speed below 1.8 m/s, 1 with fewer than 20 steps, and 1 whose cadence is more than 3 spm from the dataset's own. Injured group: 275 of 300 kept.
- **Fit:** the same as Fukuchi (`build_reference.py`). A straight line against speed in LL/s, then residual percentiles 5-95. `speed_ll_range` is the 1st-99th percentile of the runners, **2.31-4.38 LL/s**, not min-max, because the top end is sparse.
- **Hip harmonisation.** The `measures` block shifts the hip-dependent measures (reach_ic −0.020 LL, reach_lr −0.018, knee_flex_ic −2.7°) and rescales speed by a leg factor of 0.981 to a Harrington-equivalent hip. These offsets are the medians measured on all 101 Fukuchi trials, where both hip definitions can be computed. The block exists so that switching or pooling with `fukuchi2017` changes the runners, not the hip definition. The unshifted values are kept in `measures_trochanter_hip`. Tibia angle, cadence, contact time and foot angle do not depend on the hip.
- `contact_time_s` is the dataset's own kinematic stance time (PCA events), because analyze_side does not detect toe-off.

## Checks

| Check | Result |
|---|---|
| Cadence: analyze_side minus the dataset's 2×STRIDE_RATE (from its own events) | median +0.03 spm; 90% within 0.53 spm; worst 4.4 spm (all 663) |
| Foot angle at our contact minus the dataset's FOOT_ANG_at_HS (same convention: 0 standing, + toes up) | median +0.2° (IQR −1.0 to +1.5) |
| Implied touchdown offset, dataset minus ours: the shift at which our foot angle equals theirs (529 rearfoot strikers) | **median +1.4 ms** (IQR −3.1 to +5.8). By speed: <2.4 m/s +0.1, 2.4-2.9 m/s +1.4, ≥2.9 m/s +5.8 |
| RIC's speed algorithm replayed on Fukuchi (known belt) | 1.020× belt (10-90%: 1.007-1.037), so the data are divided by 1.02 |
| Our flat-foot belt-speed estimator on Fukuchi | 0.93× (0.82-0.99). Not used. |
| Running sagittal leg / standing leg | RIC 1.026, Fukuchi 1.005. The RIC thigh stretches 3.5% in running and the shank 1.4%, probably soft-tissue movement of the sacral plate or thigh plate. This lowers RIC values in LL by about 2%. |
| Leg / height | RIC 0.483 with the trochanter hip, 0.492 Harrington-equivalent; Fukuchi 0.482. `verdict.LEG_TO_HEIGHT` is 0.49. |

The dataset's touchdown detector was trained on force plates (Osis 2014), and our peak + 30 ms contact agrees with it to within about 1 ms overall. That matches the −1 ms bias found against force plates on Fukuchi. At ≥2.9 m/s ours may be about 6 ms early, which is small next to the 30 ms delay itself.

## Linearity, sex, height, age (327 healthy runners)

| Measure | Fit (harmonised) | Residual SD | Quadratic term (SE) | Men minus women (95% CI) | Per +10 cm height (SE) |
|---|---|---|---|---|---|
| reach_ic | 0.132 + 0.032·v | 0.036 | +0.008 (0.006) | −0.004 (−0.016, 0.007) | −0.002 (0.002) |
| tibia_lr_deg | −0.7 + 0.73·v | 3.7 | −0.5 (0.6) | −1.2 (−2.1, 0.0) | −0.05 (0.22) |
| knee_flex_ic_deg | 7.2 + 0.28·v | 4.9 | +2.2 (0.8) | +0.4 (−0.9, 2.1) | −0.03 (0.28) |
| cadence_spm | 135 + 9.9·v | 8.5 | +3.1 (1.4) | −4 (−6, −2) | −2.5 (0.5) |

- **Linear in speed** for reach and tibia over the RIC range. Median residuals by speed quintile stay within ±0.009 LL and ±0.9°, and the quadratic terms are not significant. Knee flexion and cadence curve mildly (p ≈ 0.01-0.03), with bin residuals of 1° and 4 spm or less. Caveat: 80% of runners lie between 2.1 and 3.5 LL/s. The RIC slope comes from differences between runners at their self-selected speeds, while Fukuchi's comes from the same runners at imposed speeds. Even so, they agree for reach (0.032 vs 0.035) and cadence (9.9 vs 9.3).
- **Sex and height do not materially shift reach** (both effects are 0.004 LL or less, about 0.1 SD). **Tibia_lr is 1.2° lower in men** (borderline, 0.3 SD). **Cadence depends on height** (−2.5 spm per 10 cm) and on sex (−4 spm), even after speed is expressed in LL/s. Age: reach +0.004 LL and knee +0.7° per decade (both significant, both small).
- RIC level: competitive runners have reach 0.016 LL lower than recreational runners at the same speed (CI −0.025 to −0.005). There is no difference in tibia or cadence.

## RIC vs Fukuchi

Percentiles 5/25/50/75/95 of runner medians. RIC uses runners within ±0.25 m/s of each speed. RIC has no healthy runners near 4.5 m/s (1 runner at 4.0 m/s or above), so that row compares Fukuchi only with the RIC model extrapolated. "Fukuchi, RIC methods" is the same 101 Fukuchi trials re-measured exactly as RIC is: trochanter hip and analyze_side contacts.

| Measure | m/s | Fukuchi current (Harrington, force plate) | Fukuchi, RIC methods | RIC trochanter hip | RIC harmonised (n) |
|---|---|---|---|---|---|
| reach_ic | 2.5 | .145/.190/**.199**/.211/.253 | .154/.204/**.223**/.233/.266 | .187/.223/**.247**/.275/.311 | .167/.203/**.227**/.255/.291 (183) |
| reach_ic | 3.5 | .192/.241/**.249**/.270/.297 | .213/.270/**.278**/.297/.333 | .254/.274/**.298**/.309/.333 | .234/.255/**.278**/.289/.314 (14) |
| reach_ic | 4.5 | .224/.275/**.289**/.308/.335 | .248/.312/**.329**/.350/.385 | — | model at 5.3 LL/s: .245/.278/**.298**/.325/.360 |
| tibia_lr_deg | 2.5 | −4.3/−2.0/**−1.4**/0.2/3.0 | −5.0/−2.5/**−1.5**/0.5/3.0 | −4.7/−0.9/**2.0**/4.7/7.5 | same (183) |
| tibia_lr_deg | 3.5 | −4.2/−1.3/**0.9**/2.3/4.7 | −3.1/−0.3/**1.2**/2.8/6.0 | 0.6/2.2/**3.1**/4.2/6.1 | same (14) |
| tibia_lr_deg | 4.5 | −5.7/−1.8/**1.2**/2.6/3.6 | −2.5/0.6/**3.0**/5.5/7.8 | — | — |
| knee_flex_ic_deg | 2.5 | 3.8/6.1/**9.1**/12.0/15.1 | 5.6/9.8/**12.0**/13.9/17.7 | 2.3/7.0/**10.4**/13.2/17.3 | −0.4/4.4/**7.7**/10.5/14.6 |
| knee_flex_ic_deg | 3.5 | 3.0/6.1/**8.7**/12.6/16.7 | 4.4/8.4/**10.8**/14.8/18.5 | 4.2/8.6/**11.9**/15.1/18.0 | 1.5/5.9/**9.2**/12.4/15.3 |
| cadence_spm | 2.5 | 150/156/**159**/166/176 | | 153/160/**166**/172/181 | same |
| cadence_spm | 3.5 | 155/164/**171**/177/188 | | 159/168/**174**/186/192 | same |
| tibia_ic_deg | 2.5 | 4.3/6.1/**6.5**/8.3/9.4 | | 4.3/7.1/**9.3**/12.0/14.8 | same |

At the same speed in LL/s, using the model lines (p5/p50/p95):
- reach_ic at 3.0 LL/s: Fukuchi .148/.208/.254; RIC harmonised .171/.225/.288.
- At 4.0 LL/s: Fukuchi .183/.244/.290; RIC harmonised .203/.257/.319.
- tibia_lr at 3.0 LL/s: Fukuchi −5.2/−0.7/4.0; RIC −4.6/1.9/7.3.

### Why they differ

1. **Hip centre (method, measured):** the trochanter rule puts the hip 11 mm behind and 22 mm below Harrington (Fukuchi standing, medians). That raises reach_ic by **+0.019 LL** (10-90%: +0.005 to +0.035) and knee flexion by **+2.8°**, and shortens the leg by 1.9%. Tibia is unaffected. The `measures` block removes this.
2. **Contact (method, measured):** analyze_side minus force plate on Fukuchi gives reach +0.005 LL, knee −0.4°, tibia_lr +0.5° (but individual runners range from −2.7 to +5.1°, because the shank rotates fast at 30 ms). This is **not** removed, because the app measures users with analyze_side, so RIC is the closer match here.
3. **Population and protocol (the residual, not a method artefact):** after 1 and 2, RIC is about **+0.02 LL** higher in reach (+0.012 at matched LL/s), **+3.5° in tibia_lr** at 2.5 m/s and **+7 spm** in cadence. All three gaps shrink at 3.5 m/s (+0.020, +1.9°, +3 spm). Fukuchi's 28 runners are all competitive (25) or elite (3), and their usual training pace is **4.1 m/s** (3.7-4.6). At 2.5 m/s they were running about 40% slower than habitual, at an imposed speed. RIC runners chose their own speed (median 2.7 m/s), and two-thirds are recreational. Within RIC, competitive runners also show 0.016 LL less reach than recreational runners at the same speed. Marker artefacts were ruled out as the cause of the tibia gap: carrying the knee on the shank instead of the thigh changes tibia by less than 1° in both datasets. The RIC sessions also come from a clinic treadmill in the runners' own shoes, collected 2009-2017 on 3- or 8-camera Vicon. These differences could add something but cannot be separated out here.
4. **Speed calibration** could add a few percent: RIC's speed estimator on Fukuchi is 1.02× belt, but our flat-foot estimator suggests RIC belts might be about 5% faster than that. An extra 5% would explain only about 0.005 LL of reach.

## Injured vs healthy (275 injured runners, residuals from the healthy fit)

| Measure | Injured minus healthy median (95% CI) | Injured above the healthy 90th percentile |
|---|---|---|
| reach_ic | **+0.021 LL** (0.011, 0.030) | 18% |
| reach_lr | +0.022 (0.013, 0.028) | 23% |
| tibia_ic / tibia_lr | +0.1° / +0.5° (not significant) | 11% / 13% |
| knee_flex_ic | +1.1° (0.5, 2.2) | 13% |
| contact_time | +8 ms (3, 13) | 14% |
| cadence | 0 spm | 12% |

Runners with a current injury land with the ankle further ahead of the hip, but their shank angle is the same. This is cross-sectional and mixes all injury sites. A follow-up would split by injury site (knee and lower leg vs others) and use all 895 injured subjects.

## s003 (Arellano 2015, 3.0 m/s, height 172 cm, leg 0.843 m, 3.56 LL/s)

Current measurement: reach_ic 0.336, tibia_lr −0.8°, cadence 164.

| Value | fukuchi2017 | ric2024 (harmonised) | ric2024 trochanter hip |
|---|---|---|---|
| reach_ic = 0.34 | 95th (clipped; p95 = 0.274) | 95th (clipped; p95 = 0.305; above all 327 runners) | 95th (clipped; unclipped 98th) |
| tibia_lr = −0.8° | 43rd | 23rd | 24th |
| cadence = 164 | 44th | 21st | 23rd |

The s003 verdict is unchanged ("possible": reach at or above the likely percentile, shin below 75). Under RIC the shin sign and the cadence look lower relative to the reference runners.

## Recommendation (for the lead; no existing files were changed)

- **Switch the default to `ric2024`** for speeds in its range (2.3-4.4 LL/s, about 2.0-3.7 m/s for a 0.84 m leg). It has 327 healthy runners instead of 28, at self-selected speeds like an app user's, and its contact method matches the app's. Its 5th and 95th percentiles rest on about 16 runners each, not 1-2.
- Above about 3.7 m/s RIC is extrapolated. Keep `fukuchi2017` there, or show both.
- **Do not pool** the raw data yet. A 3° tibia offset between the samples would blur the percentiles.
- Treat the verdict thresholds on tibia_lr as reference-dependent. The RIC median is +2° where the Fukuchi median is −1°, which will flag fewer runners.
- **No stratification is needed for reach.** A sex term for tibia_lr (1.2°) is optional. The **cadence reference should be adjusted for height** (−2.5 spm per 10 cm).
- `reference_fukuchi2017.json` says "39 regular runners". It should say 28, the number of subjects in RBDSinfo.

## Caveats

- No force plates. Contact timing rests on the Fukuchi calibration and agrees with the dataset's own detector, which was trained on force plates.
- The hip harmonisation applies the median Fukuchi offset to everyone; per runner it scatters by ±0.015 LL. Where MediaPipe's hip keypoint falls relative to either hip definition is still unknown (see PROGRESS.md).
- Thigh and pelvis clusters stretch the RIC leg by 2.6% when running. Excluded runners (hip or knee clusters disagreeing beyond 60/40 mm) are 10% of the healthy group.
- foot_incl_ic uses a virtual heel-toe line (0 when standing). contact_time_s comes from the dataset's events, not from analyze_side.
- Extra package installed: `inflate64` (Deflate64 decoder).
