# Running Gait Analyzer — Research and Plan

Status: draft for review, 14 Nov 2026. Nothing is implemented yet.

How to read the evidence in this document: repo descriptions come from each project's README, docs and issue tracker, not from running the code. Paper findings come from the full text where marked **[full text]** and from abstracts or citing sources otherwise. Anything marked **[to verify]** is a number I have seen only second-hand and should be checked against the paper before it goes into a rule.

---

## 1. What already exists

Eight open-source projects do something close to this. All are small (0–36 stars) and most are from 2026.

| Project | Pose model | Views | Feedback | Validation | Main drawbacks |
|---|---|---|---|---|---|
| [GaitLab](https://github.com/zzzhushi/running-gait-analysis) (zzzhushi) | MediaPipe in browser, RTMPose locally | Side + rear | Rules produce up to 3 ranked findings with a cue and drill; optional local LLM (Ollama) only rewords them | Plausibility checks and synthetic clips; no ground-truth study | Its own tracker says the overstride threshold "has no evidence" (#77), side-view L/R asymmetry is unreliable because the far leg is occluded (#61), an uncomputable metric silently scores 50/100 (#37), and rear-view sway measures whole-clip drift instead of per-stride motion |
| [CadenceCV / StrideLens](https://github.com/arora-abhinav/CadenceCV) | YOLOv8x-pose | Side only | JSON report + annotated video | Contact LSTM 0.92 accuracy; strike-pattern classifier 0.67; 29 videos | Overstriding is an unsupervised 2-cluster GMM with no accuracy figure; small dataset; no toe keypoint; README and repo description disagree on the pose model |
| [Shinless](https://github.com/PIGJET/running-app) (PIGJET) | MediaPipe (browser) | Side required, front and rear optional | Findings mapped to an exercise library | None described | The only one with three views, but no thresholds listed, no research cited, 4 commits |
| [cacheflowe/running-form-analyzer](https://github.com/cacheflowe/running-form-analyzer) | MediaPipe (browser) | Side only | Visual flags only | None | Hard-coded thresholds (shin angle > ~10°, reach > ~0.3 leg lengths) with no citation; far leg unreliable |
| [henryczup/running-form-analyzer](https://github.com/henryczup/running-form-analyzer) | MoveNet / BlazePose / Lite-HRNet | Side only | Real-time on-screen and audio cues | None | No gait-event detection described; thresholds uncited; README has placeholder install steps; no licence |
| [vincal848/pose-estimation](https://github.com/vincal848/pose-estimation) | MediaPipe (Tasks API) | Side only | None yet (numeric report) | Synthetic gait with exact answers; cadence vs hand count on 3 public clips | Cadence 9 spm off at sprint speed; tracked a bystander until runner-selection was added; contact time not separable at 30 fps |
| [willsmitas/Running-Computer-Vision-Project](https://github.com/willsmitas/Running-Computer-Vision-Project) | RTMPose | Side (treadmill) | Deterministic fault rules, then a local LLM narrative | Strike counts matched hand counts on 2 of 3 clips | Left/right leg identity swapped at most limb crossovers on one clip; one segment reported 327 spm and no quality gate caught it; LLM grounding not described |
| [MotionTrack_Running_AI](https://github.com/Maryam-hekmat/MotionTrack_Running_AI) | YOLO11-pose | Not stated | Dashboard only | None | A single notebook; no method details |

A squat app, [spotter-ai](https://github.com/JaviChulvi/spotter-ai), is the closest existing template for the LLM layer: keypoints are computed locally and only a numeric summary is sent to the model.

### How they work

They share one pipeline shape:

1. **Pose per frame.** A 2D keypoint model runs on each frame (MediaPipe's 33 landmarks, or COCO/Halpe keypoints from YOLO or RTMPose).
2. **Smoothing.** Savitzky-Golay or One Euro filtering; short dropouts interpolated.
3. **Gait events.** Foot strike is found from the heel or ankle trajectory: the lowest point on screen combined with near-zero vertical velocity (vincal848), or peaks in the ankle signal (CadenceCV). Toe-off is the end of that contact run.
4. **Metrics at events.** Angles and distances are read at the strike frame or over stance: cadence, overstride distance, shin angle, knee flexion, trunk lean, vertical oscillation.
5. **Thresholds.** Each metric is compared to a fixed band.
6. **Output.** Overlay video plus a list of flags; two projects add an LLM that rewords the flags.

### Drawbacks they have in common

- **Thresholds are not evidence-based.** Only GaitLab cites papers, and its own maintainers concluded the overstride cut-off is unsupported. Souza's clinical protocol states outright that validated cut-offs for abnormal running kinematics do not exist **[full text]**. Every tool that prints a hard "you are overstriding" at a fixed number is overclaiming.
- **Frontal-plane analysis is thin.** Six of eight are side-only. Pelvic drop, knee alignment and crossover need a back or front view. Only Shinless takes three views, and it documents no method.
- **Left/right confusion.** In a side view the far leg is hidden half the time; pose models swap leg labels. Two projects found this made asymmetry numbers invalid.
- **Frame rate limits are hit, not designed for.** Stance lasts roughly 150–250 ms, so about 5–7 frames at 30 fps. Contact time and anything read "at initial contact" inherit up to one frame (33 ms) of timing error.
- **No real validation.** Nobody compares against hand-labelled frames at scale, let alone motion capture. Bugs like 327 spm cadence pass through.
- **Silent failure.** Bad captures (tilted camera, handrail occlusion, runner too small) produce confident-looking numbers.
- **LLM grounding is unspecified.** Where an LLM is used, nothing checks that its text matches the measured numbers.

---

## 2. What the research supports

### The clinical protocol to build on

Souza 2016, *An Evidence-Based Videotaped Running Biomechanics Analysis* ([author manuscript](https://escholarship.org/content/qt5v48m34m/qt5v48m34m.pdf)) **[full text]** is the standard 2D protocol: a lateral and a posterior camera, 14 checks. Its setup guidance becomes our capture protocol:

- Two orthogonal views minimum; an anterior view is an accepted addition.
- ≥ 120 Hz recommended; 30 fps is called limiting.
- 6–10 minutes of treadmill acclimation before filming.
- Fixed, reproducible camera position at right angles to the treadmill.
- Tight-fitting clothing.
- Treadmill kinematics are "very similar" to overground, which supports using treadmill footage.

### Rules and their evidence

Each rule gets an evidence tier that the report and the LLM must carry through:

- **A** — a peer-reviewed study gives numbers we can anchor to.
- **B** — an accepted clinical sign with a clear definition but no numeric cut-off.
- **C** — a coaching heuristic; shown as information, never flagged as a fault.

**Side view**

| Rule | Definition (frame) | Anchor | Tier |
|---|---|---|---|
| Overstriding | At loading response, a vertical line up from the ankle falls in front of the pelvis instead of within it. Continuous form: horizontal ankle-to-hip distance at initial contact ÷ leg length | Souza's dichotomous sign **[full text]**; heel-to-centre-of-mass distance predicts knee extensor moment and braking impulse ([Wille 2014](https://pubmed.ncbi.nlm.nih.gov/25156183/), 45 runners) | B for the sign. No published numeric cut-off: we calibrate the continuous threshold against the hand-labelled sign on our own clips |
| Tibia angle at loading response | Knee behind ankle = extended; above = vertical; ahead = flexed | Souza: extended tibia is undesirable for impact-related injuries **[full text]** | B, supporting sign for overstriding |
| Knee flexion at initial contact | Hip–knee–ankle angle at contact | Each extra degree lowered odds of being in the injured group by 23% ([Bramah 2018](https://journals.sagepub.com/doi/full/10.1177/0363546518793657)) | A (direction), supporting sign |
| Peak knee flexion in stance | Maximum hip–knee–ankle flexion during stance | About 45° is normal; < 40° associated with a patellofemoral pain subgroup (Souza **[full text]**) | A |
| Foot strike pattern and foot inclination | Heel–toe line vs treadmill belt at contact; rearfoot / midfoot / forefoot | Higher inclination relates to higher knee loads and braking impulse (Wille 2014). Souza: limited evidence any one pattern is more injurious | C alone; counts toward overstriding only in combination |
| Vertical oscillation | Pelvis height, highest in flight minus lowest in stance, ÷ height | Predicts peak vertical force and knee extensor moment (Wille 2014); a 10% cadence increase reduces it ([Heiderscheit 2011](https://pubmed.ncbi.nlm.nih.gov/20581720/)) | A (direction). Numeric band **[to verify]** |
| Cadence | Steps per minute from strike times | +5% over preferred cadence reduces knee energy absorption; +10% also reduces hip adduction (Heiderscheit 2011). Souza: 180 spm comes from economy studies, not injury studies **[full text]** | A for "raise by 5–10% if other faults present". No universal target |
| Hip extension in late stance | Trunk–thigh angle before toe-off | Souza: ~10° can be fine; matters only alongside overstriding or bounding **[full text]** | C alone; composite only |
| Trunk lean | Hip-to-shoulder line vs vertical at midstance | ~7° more lean lowers patellofemoral stress (Teng and Powers 2014, via Souza **[full text]**), but more lean at midstance also marked Bramah's injured group | C; report the value, flag only extremes |
| Ground contact time | Toe-off minus strike | Only reported when capture is ≥ 120 fps | C |

**Back view**

| Rule | Definition (frame) | Anchor | Tier |
|---|---|---|---|
| Contralateral pelvic drop | Tilt of the hip-to-hip line at midstance | Healthy 3.7 ± 1.9°, injured 6.4 ± 2.1°; each extra degree raised odds of injured classification by 80% (Bramah 2018) | A, but measurement confidence is low: [Maykut 2015](https://pubmed.ncbi.nlm.nih.gov/25883862/) found no significant 2D-to-3D agreement for pelvic drop; test-retest ICC 0.59–0.77, smallest detectable difference 2.7–2.8° ([Dingenen 2018](https://www.sciencedirect.com/science/article/abs/pii/S1466853X18300956)). Report left vs right difference first, as Souza advises |
| Hip adduction | Angle between pelvis line and stance thigh at midstance | Best-validated 2D frontal measure: r = 0.54–0.62 vs 3D (Maykut 2015); ICC 0.82–0.89 (Dingenen 2018) | A |
| Knee window | Is there visible space between the knees through the whole cycle? | Souza's dichotomous sign; a closed window indicates hip adduction, internal rotation, knee valgus **[full text]** | B |
| Base of support / crossover | Left and right foot contact locations should not overlap | Souza **[full text]**; narrower step width raises iliotibial band strain (Meardon, Campbell and Derrick 2012, *Sports Biomech* 11(4):464–72; abstract only) | B |
| Lateral trunk sway | Per-stride side-to-side shoulder excursion ÷ leg length | No anchor found | C |
| Heel eversion, heel whip, foot progression | Need the heel counter and shoe sole, which pose landmarks do not capture | Souza describes them **[full text]** | Out of scope for v1 |

**Front view**

| Rule | Definition | Anchor | Tier |
|---|---|---|---|
| Knee window | Same sign as the back view | Souza: posterior or anterior view both work **[full text]** | B |
| Crossover | Same as back view | Same | B |
| Arm crossing the midline, shoulder asymmetry | Wrist path vs torso midline | No anchor found | C |

The front view's main job is redundancy: a sign seen from both back and front is reported with higher confidence than one seen from a single view.

### What pose estimation can and cannot measure

- Sagittal joint angles from 2D pose models are in the range of 4–7° mean absolute error for hip, knee and ankle (OpenPose figures quoted in a [2025 treadmill-running study](https://doi.org/10.3390/s25030934)).
- Frontal-plane error is much worse. One study found a −19° knee-valgus bias for MediaPipe vs Vicon in jump landings; a walking study found 95% limits of agreement up to ~24° in the frontal view ([PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0293917)).
- I found no study validating MediaPipe specifically for treadmill running against motion capture.

Consequences for the design: sagittal rules can use angles in degrees; frontal rules should prefer dichotomous signs, left-vs-right differences and ratios over absolute degrees; every number is reported as median and spread across strides.

---

## 3. Datasets

**No open dataset exists with labelled treadmill-running video from side, back and front.** The plan combines four sources, each for a different job.

| Source | Contents | Licence | Use |
|---|---|---|---|
| Self-recorded sessions | Side, back, front; 120–240 fps; Souza protocol | Ours | Primary development and test data. Hand-label initial-contact frames and the Souza signs |
| [Arellano et al. 2015, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0115637) supplementary videos | Side and rear treadmill clips at 3.0 and ~9 m/s; S1–S4 are a non-amputee sprinter | CC BY | Public smoke tests for side and rear |
| [Running Injury Clinic dataset](https://plus.figshare.com/articles/dataset/Running_Injury_Clinic_Kinematic_Dataset/24255795) | 3D marker trajectories, 1,798 healthy and injured treadmill walkers/runners; no video; 22 GB | CC BY 4.0 | (a) Population percentiles for norm bands. (b) Project the 3D markers through virtual side/back/front cameras to get synthetic 2D keypoints with exact ground truth for the analytics engine |
| [AthletePose3D](https://github.com/calvinyeungck/AthletePose3D) | Multi-camera video with 3D pose, includes running | Non-commercial research | Optional: measure pose-model keypoint error on running |

Not usable: the [Fukuchi 2017 running set](https://doi.org/10.6084/m9.figshare.4543435) has kinematics and forces but no video (it could supplement norm bands); TRIPOD is walking only and access is on request; Kaggle/Roboflow sets carry activity labels, not form labels.

---

## 4. What we build differently

1. **Three views with cross-view confirmation.** Per-view metric sets, then a fusion step that raises confidence when back and front agree. Views are filmed one after another with one phone; fusion happens on metrics, not by 3D reconstruction.
2. **A cited rule registry.** Each rule is a data record: metric, view, gait phase, band, evidence tier, citation, cue. Nothing is flagged without an A or B tier. C-tier metrics are shown as information.
3. **Composite findings.** Overstriding requires at least two of: plumb-line sign, extended tibia, low knee flexion at contact, high foot inclination. This follows Souza's advice that single signs are not meaningful alone.
4. **Norm bands from data.** Bands derived from the Running Injury Clinic percentiles (by speed and sex where the data allows) instead of hand-picked numbers.
5. **Capture-quality gate that refuses.** Before analysis: full body in frame, runner size in pixels, camera tilt (from the treadmill deck line), landmark visibility, stride count, and effective frame rate. A failed gate returns "re-film, here is why" instead of numbers.
6. **Frame-rate-aware metrics.** Sub-frame interpolation of contact time; metrics that need timing precision are suppressed below a stated fps and all event-based metrics carry a frame-rate error bar.
7. **Treadmill-specific event detection.** During stance the foot moves backward at belt speed, so horizontal foot velocity in a side view plateaus. Using that plateau alongside the vertical-minimum test should be more robust than vertical position alone. This is a hypothesis to test, not an established method.
8. **Leg-identity tracking.** Detect and repair left/right swaps by motion continuity; in the side view report only the near leg unless both sides are filmed.
9. **Uncertainty on every number.** Median, spread and stride count per metric; a finding is raised only when the whole spread sits outside the band.
10. **LLM layer that is checked, not trusted.** See below.

### The grounded feedback layer

- Input to the model is the findings JSON only: finding ID, metric, value, band, tier, citation, confidence. No video, no raw keypoints.
- Output is structured JSON: each coaching item must reference a finding ID.
- A validator then rejects the output if any number in it is absent from the input, any finding ID is unknown, a C-tier metric is presented as a fault, or diagnostic language appears. On rejection, retry once, then fall back to a deterministic template.
- An offline test set of findings files measures the rejection rate and catches regressions.

---

## 5. Architecture

```
video (side / back / front)
  -> ingest: real fps, rotation, view classification
  -> capture-quality gate            -> refuse with reasons
  -> pose: MediaPipe PoseLandmarker (heavy, video mode) behind an adapter interface
  -> signal: gap fill, zero-lag low-pass, leg-identity repair
  -> events: initial contact, loading response, midstance, toe-off (sub-frame)
  -> metrics: per stride -> median, spread, n
  -> rules: registry lookup + composites -> findings.json
  -> fusion: cross-view confirmation
  -> feedback: LLM + validator, template fallback
  -> report: annotated video, key frames per finding, HTML summary
```

Stack: Python package with a CLI; OpenCV for video, NumPy/SciPy for signals, YAML for the rule registry, pytest. The pose adapter lets RTMPose replace MediaPipe later without touching the engine. Note that newer MediaPipe releases dropped the `mp.solutions` API, so we use the Tasks API from the start.

---

## 6. Phases

| Phase | Deliverable | Exit test |
|---|---|---|
| 0. Data and scaffold | Repo, capture protocol, Arellano clips fetched, first self-recorded 3-view session, initial-contact frames hand-labelled | Labelled clips load |
| 1. Side-view core | Ingest, quality gate, pose, signal, events, cadence | Cadence within 2 spm of hand count; strike frames within 1 frame of labels at 120 fps |
| 2. Synthetic ground truth | Running Injury Clinic markers projected to 2D; engine run on them at 240/120/60/30 fps | Error table per metric and frame rate; this sets which metrics are suppressed at which fps |
| 3. Side-view rules | Rule registry, composites, norm bands | Overstride threshold calibrated against labelled Souza sign; agreement reported |
| 4. Back view | Pelvic drop, hip adduction, knee window, crossover | Left/right identity correct on all labelled strides; per-stride spread below the between-group difference for pelvic drop, or the metric is demoted |
| 5. Front view and fusion | Front metrics, cross-view confirmation | Back and front agree on the dichotomous signs on our clips |
| 6. Feedback layer | Prompt, schema, validator, fallback, test set | Zero unvalidated outputs reach the report on the test set |
| 7. Report | Annotated video and HTML report | End-to-end run on a new session |

---

## 8. Decisions needed before implementation

1. **Capture.** Can you film yourself (or others) on a treadmill from all three views at 120 or 240 fps? The plan depends on this; without it, only side and rear can be tested, on two public clips.
2. **LLM provider.** Hosted API (Claude, with structured output) or a local model through Ollama. The validator works with either; hosted gives better adherence to the schema, local keeps everything offline.
3. **Interface.** CLI plus an HTML report (recommended, fastest to a working result) or a web app.
4. **Scope of v1.** Recommended: side view through Phase 3 first, then back, then front. Heel eversion and heel whip stay out.
