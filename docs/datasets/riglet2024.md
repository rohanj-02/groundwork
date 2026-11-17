# Riglet et al. 2024: overground and treadmill walking and running with side-view video

- **Record:** figshare article 25592865, collection doi:10.6084/m9.figshare.c.7056797. **Licence CC0.**
- **Paper:** Riglet L, Delphin C, Claquesin L, Orliac B, Ornetti P, Laroche D, Gueugnon M. 3D motion analysis dataset of healthy young adult volunteers walking and running on overground and treadmill. *Sci Data* 2024;11:556, doi:10.1038/s41597-024-03420-y (full text read via Europe PMC, PMC11139954).
- **Participants:** 30 healthy adults (16 men, 14 women; 28 ± 6 years, 1.73 ± 0.09 m), two sessions a week apart, all in the same shoes (Kalenji Ekiden One).

## The archive

There is one file, `Data_Run_Walk.zip` (30.4 GB, 10,152 members, deflate). The download goes from `ndownloader.figshare.com` to `s3-eu-west-1.amazonaws.com` with a signed URL that expires after 10 s, and range requests work. The central directory (0.7 MB at the end of the file) was read with ranged GETs, and only the needed members were fetched. Large single GETs were cut off by the proxy, so reads are chunked and resumed. ndownloader returns HTTP 429 when it is asked to resolve the URL too often; reading 24 MB ahead per request avoided that.

Layout: `Data_Run_Walk/<ID>/Session<1|2>/<Trial>/<Speed>/<Post_Process|Raw|Video>/...`, where Trial is one of `Overground_Run`, `Overground_Walk`, `Treadmill_Run`, `Treadmill_Walk` or `Calibration`. There is also `metadata.xlsx` and a BTK example script (`Python Code/`). The types are 3,687 `.c3d`, 3,687 `.csv` (the same content as text), and **292 `.avi` (4.6 GB). Video exists only for overground walking and running.** The paper notes there is no video for GM001 session 1 or HN021 session-1 walking.

Per overground running condition, for example `AJ026/Session1/Overground_Run/Run_Comfortable/`:

| Folder | Content |
|---|---|
| `Video/Run_Comfortable.avi` | The whole capture, about 4-30 MB |
| `Raw/Run_Comfortable_raw.c3d` | The whole capture: unlabelled markers and analog channels. Not needed. |
| `Post_Process/Run_Comfortable<k>.c3d` | One file per pass along the walkway (6-19 per condition, usually 10): labelled markers, CGM joint centres, angles, kinetics, forces and events |

## Video

- Basler piA640-210gc (648×488 sensor), **50 Hz**, FMP4 in AVI. Width is 644 px. **Height depends on the session (366, 286 or 276 rows)**, so this is a cropped sensor window, not a resize: pixels are square and the principal point is not necessarily at the image centre. A camera fit with free pixel aspect drifts to 0.8 only by trading off against the principal point. With square pixels and a bounded principal point it reprojects the force-plate corners within 6-9 px, and the thigh and shank IMU markers land on the straps visible in the image.
- The camera is on the lab −X side, about 3-4 m from the walkway, roughly 1.2-1.5 m high, looking slightly down and yawed about 13°. It is aimed at the force plates. **The head, and often the shoulders, are out of frame**, and the runner is about 160 px from hip to ankle (4.5-4.8 mm per px). Motion blur is strong at the fast speed.
- **Frames are black except during passes.** Each pass shows about 120 frames, and the runner is in view for about 60 of them (1.2 s, 3-4 steps).
- **Sync:** video frame k shows capture time **k/50 + 0.50 s**, where mocap frame n (1-based, 100 Hz) is at (n−1)/100 s. Measured on 20 videos; see `docs/validation/riglet.md`. `POINT:MOVIE_DELAY` (−0.01 s in the raw C3D) is not this offset. The post-processed C3D `first_frame` (= `TRIAL:ACTUAL_START_FIELD`) is the frame number in the raw capture, which places each pass on the video timeline.
- **No camera calibration is provided.** `riglet.fit_camera` fits one from MediaPipe ankles, knees, heels and toes against mocap.

## Mocap, events and force plates (post-processed C3D)

- 18 Vicon cameras at 100 Hz. Markers follow CGM 2.5 full body (63 markers), plus `L/RFootOff` (shoe tip) and three-marker triads on each IMU (trunk, pelvis, femurs, tibias). Gaps are filled; data are filtered at 6 Hz.
- Virtual points: `L/RHJC`, `KJC`, `AJC`, `FJC`, `SJC`, `EJC`, segment origins and axes, and `CentreOfMass`. Angles, forces, moments and powers are also stored as "points". **`LASI/RASI/LPSI/RPSI` are present in every pass, so Harrington hip centres can be computed** (`riglet.load_trial` does this with `fukuchi._hip_centres`). Knee and ankle use CGM `KJC`/`AJC`; there are no medial markers in the dynamic trials.
- **Lab axes:** X lateral (+X is the runner's right when running towards +Y), Y along the walkway, Z up, in mm. Passes alternate between +Y and −Y. **In some sessions the floor slopes up to 1.2° along Y relative to lab Z**: planted-heel height changes by about 100 mm over 5 m. `riglet.floor_tilt` measures this and `riglet.level` removes it.
- **Events:** `Foot Strike` and `Foot Off` per side, computed kinematically (O'Connor foot-velocity algorithm), plus a "General" `Left-FP`/`Right-FP` event. `EVENT:TIMES` is stored as (minutes, seconds).
- **Force plates:** two AMTI OR6 plates in series along Y (each 400 × 600 mm; Y 7 to 607 and −612 to −12; X 0 to 400), 1000 Hz analog channels `Force.Fx1..Fz2` in the post-processed C3D. Fz is negative downward and the baseline is zeroed. A pass usually has 2 plate contacts (consecutive steps). Some passes miss the plates, and about 35% of contacts land partly off or across the plates. `riglet.load_trial` takes onsets from the summed Fz > 50 N and marks a contact **clean** when heel and both metatarsal heads are inside the plate area at mid-stance.
- **Subject parameters:** the `PROCESSING` group holds `HEIGHT` (mm), `BODYMASS`, leg lengths and so on, the same values as `metadata.xlsx`.
- Overground speeds are about 2.2-2.9 m/s comfortable and 3-4.5 m/s fast. The run-up is only about 6 m.

## Downloaded (data/riglet2024/, 466 MB)

Session 1 of 10 runners (AJ026, BD004, CF027, DA013, GF022, HN021, HS018, JS009, PC008, TK029), both speeds: 20 AVIs and 230 post-processed pass C3Ds. Also `metadata.xlsx`, the example script, and one raw C3D (AJ026 comfortable, used only to check the timeline). All overground-run video plus pass C3Ds for all 30 runners and both sessions would be 1.68 GB.

## Loader

`src/gaitcoach/riglet.py`:

- `load_trial(c3d)` returns a `Trial`: joints (Harrington hip by default, plus `*_hip_cgm`, knee, ankle, heel, MT heads, shoe tip, shoulder, elbow and wrist) in lab mm at 100 Hz; the video path; the capture-timeline start; force-plate contacts (time, side, clean); Vicon events; and height and mass.
- `Trial.at(name, t)` interpolates at capture time t.
- `to_pose(trial, video_frames, camera=None)` returns a `PoseSeq` on the video timebase. Without a camera it is the sagittal plane as seen from −X (1 px = 1 mm); with one, the joints are projected into the video image.
- Also `Camera`, `fit_camera`, `floor_tilt`/`level`, and `sagittal_measures`/`truth_landing`, which use the same definitions as `side.Step` and `fukuchi.truth_landings`.
