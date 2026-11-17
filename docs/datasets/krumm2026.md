# Krumm et al. 2026: long-duration treadmill locomotion (mocap + force plates)

Krumm D, Koska D, Wakode J, et al. *Multimodal data on bipedal locomotion during prolonged
treadmill recordings at varying speeds.* Sci Data 13, 761 (2026). doi:10.1038/s41597-026-07445-3.
Data: OSF project `kcqtf` (doi:10.17605/OSF.IO/KCQTF), CC BY 4.0.

## Content

- 18 adults (5 F, 13 M; height 163-195 cm), `G01`-`G17` plus pilot `S03`. Per-subject height, mass and sex
  are in `IndividualSubjectMetrics.txt`. They are not selected as runners. Median cadence is 157 spm at 2.5 m/s.
- Motek GRAIL dual-belt instrumented treadmill. Three sessions of alternating 3-min bouts at 4 km/h (walk),
  6 km/h ("hike"; **walking** for all participants: duty factor 0.55-0.64), 9 km/h (runA/B/C) and
  12 km/h (fastrunA, once per person), plus warm-up, pauses and cool-down. About 40 min recorded per person.
- Vicon at **250 Hz**, Plug-in Gait full-body set (43 markers: LASI/RASI/LPSI/RPSI, thigh and tibia wands,
  **lateral** KNE/ANK only, HEE, TOE (2nd metatarsal head), plus upper body). There is no medial knee or ankle
  marker and no static trial in the processed `.mat` files.
- Force plates (one per belt) at **1000 Hz**: Fx/Fy/Fz, moments and COP for each belt. Raw signal with Fz
  negative under load. Unloaded belts carry about ±50 N of slow vibration.
- Pressure insoles and 3 IMUs, synchronised. These are not used here.
- **Belt speed is not recorded.** The authors' code sets it from the file name (`vtreadmill`). Measured from
  the planted foot it matches nominal: 0.997 (10-90%: 0.991-1.002) at 2.5 m/s and 0.999 at 3.33 m/s.
  The belt ramps up for the first 4-10 s of each bout, and `krumm.load_trial` drops that part.
- Lab axes: X = runner's left, Y = backward, Z = up, mm. Forward is −Y.

## Files (OSF)

| Component | What | Size |
|---|---|---|
| `kcqtf` top level | `IndividualSubjectMetrics.txt`, `EventList_ViconGRF_AllTrials.csv` (foot contact/off frames per trial at 250 Hz), insole events, `Download_links.md`, MATLAB code/pipeline/results zips | 13 MB |
| `n86g7` processed bundles | per-subject zips: `processed_mat` (1.1-1.4 GB) and `processed_vicon` c3d (1.2-1.9 GB) | ~55 GB |
| `g79vh` raw bundles | per-subject zips: raw Vicon x1d/x2d (1.2-1.5 GB) and insole (0.15-0.25 GB) | ~28 GB |
| `6kg7a` Data | the same content per subject, file by file (`<ID>/Processed_data/Mat`, `.../Vicon`, `Raw_data/...`). Node IDs are in `Download_links.md` | ~30 GB processed |

Per-trial processed `.mat` files (MATLAB v5, `scipy.io.loadmat`):
- `<ID>n<NN><cond>.mat`, ~41 MB: struct `M` with all 43 markers (3×45000), both belts' forces at 1 kHz,
  `fsVicon`, `mass`, `height`, `vtreadmill`. Written by `SaveGrailDatatoMAT.m`. **Exception:** a few
  shorter files (~15-17 MB: G02/G05/G09 fastrunA) hold only the four foot markers and COM. For G02 and G05
  the markers come from `Angles_<same>.mat`. G09 fastrunA has neither and is skipped.
- `Angles_<...>.mat`, ~45-58 MB: all markers plus 26 Plug-in Gait angle outputs, no forces.
- `S03` (pilot) files have forces and processing variables but no markers, so S03 is unusable here.
- Trial numbering: n05 runA, n08 runB, n14 runC (9 km/h); n17 fastrunA (12 km/h).

`EventList_ViconGRF_AllTrials.csv` is not used as truth. Its contacts sit where the vertical force is about
16-71 N, and they differ from a 50 N force onset by −10 to +45 ms depending on the person. The likely
causes are a 10 Hz zero-lag filter and Nexus's own event detection.

## Downloaded (data/krumm2026/, gitignored, 1.4 GB)

One 9 km/h trial (runB, or runC for G04 where runB is partial) and fastrunA for G01-G17, plus `S03`
runB/fastrunA (unusable) and `Angles_` files for G02/G05 fastrunA. The list with URLs and sizes is in
`data/krumm2026/docs/download_list.tsv`, and the top-level docs and code are in `data/krumm2026/docs/`.
That gives 32 usable trials: 17 at 2.5 m/s and 15 at 3.33 m/s. The repeated 9 km/h bouts (runA, runC) and
the walking bouts were not downloaded. Each extra trial is ~41 MB, and file IDs for all subjects can be
listed through the OSF API (`api.osf.io/v2/nodes/<Mat node>/files/osfstorage/`).

## Loader

`src/gaitcoach/krumm.py`: `load_trial(path)` returns a `Trial`, mirroring `fukuchi.Trial`. Joints are in
(forward, up, right) mm at 250 Hz. Hip centres use Harrington from the ASIS/PSIS markers. Knee and ankle
are the lateral KNE/ANK markers. Heel = HEE, toe = TOE.
- **Contacts** come from the **summed** vertical force of both belts. 1-21% of landings (median 6%) first
  load the other foot's belt because runners land across the belt gap, so per-belt onsets are wrong for
  those steps. The threshold is 50 N above the median of the preceding flight phase, after a 50 Hz
  low-pass. The side is the leading ankle.
- Foot inclination is referenced to the heel-to-toe angle at 40% of stance (foot flat), because there is
  no static trial.
- `truth_landings(trial)` and `to_pose(trial, fps, noise_px, t0_s, t1_s)` work as in `fukuchi.py`, but
  `to_pose` accepts any fps (linear resampling).
