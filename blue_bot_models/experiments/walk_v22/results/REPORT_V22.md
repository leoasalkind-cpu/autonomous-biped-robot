# BlueBot Walk V22 - straighter, balanced, Pi-feasible (SIMULATION ONLY)

Parent: `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v21/runs/v21_20261206/best/v21_48750k.zip` sha256 `7d63e5f3d609b014ed4a58ae8676a875d4c46e743664ddd33bafba786d98264a`. Physical baseline unchanged: `v19_sess_t17p50`.

## Pre-registered retention thresholds (written before any V22 checkpoint was evaluated)

At least 60 % of V21's gain over V13 on the same metrics (0.025 m/s, all attempts with >= 4 scheduled steps): toe apex physical-left >= 31.6 mm, physical-right >= 29.4 mm, mean step length >= 27.8 mm, mean ankle swing lift >= 16.1 mm.

## 1. Feasible stepping pattern

Reference alone (V21 level-0.95 geometry, stride geometry held equal), 6 s from launch incl. the 1 s ramp, all 8 joints:

| pattern | period (s) | swing fraction | cadence (steps/s) | max reference step 0.025 / 0.05 (deg / tick) |
|---|---|---|---|---|
| R0 | 0.514 | 0.397 | 3.89 | 13.86 / 14.10 |
| R1 | 1.150 | 0.450 | 1.74 | 5.56 / 5.62 |
| R2 | 1.300 | 0.397 | 1.54 | 5.72 / 5.72 |
| R3 | 1.300 | 0.450 | 1.54 | 5.09 / 5.09 |

Frozen V21 best on each pattern (DEV seeds, 40 starts per row, every Pi protection):

| condition | cmd | completed (worse surface) | stops: launch / later | main stop reasons | speed after ramp (m/s) | lateral drift cm/m (median) | abs heading err at end (deg) | failed runs: dist / abs drift | toe apex L / R (mm) | ankle swing lift (mm) | step L / R (mm) | retains V21 step | joint step > 0.12 rad | impacts > 3 BW | ankle commanded / achieved (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V13_own | 0.025 | 40/40 (20/20 parquet) | 0 / 0 | - | 0.093 | 6.9 | 5.3 | - m / - cm | 25 / 24 | 13.4 | 17 / 30 | no | 0 (max 5.9 deg) | 0 | left -19.6..-2.3 / -18.8..-1.5; right -19.7..-5.0 / -18.7..-3.5 |
| V21_R0 | 0.025 | 0/40 (0/20 parquet) | 40 / 0 | target jump > 0.12 rad 34, gyro 6 | - | - | - | 0.02 m / 3.5 cm | - / - | - | - / - | no | 34 (max 9.2 deg) | 4 | left -18.7..-1.0 / -16.8..0.5; right -19.7..-1.9 / -21.0..-0.4 |
| V21_R1 | 0.025 | 3/40 (0/20 mat) | 28 / 9 | tilt 19, heading 10, gyro 7 | 0.017 | 24.5 | 2.3 | 0.00 m / 1.7 cm | 11 / 6 | 1.6 | 5 / -2 | no | 1 (max 6.9 deg) | 0 | left -19.7..-2.7 / -19.2..-3.4; right -19.7..-4.7 / -21.7..-2.3 |
| V21_R2 | 0.025 | 1/40 (0/20 mat) | 26 / 13 | tilt 22, heading 16, gyro 1 | 0.020 | 7.3 | 16.3 | 0.03 m / 2.1 cm | 6 / 5 | 1.6 | -2 / 10 | no | 0 (max 6.5 deg) | 0 | left -19.7..-2.1 / -20.3..-2.8; right -19.7..-4.0 / -21.7..-4.2 |
| V21_R3 | 0.025 | 2/40 (0/20 mat) | 27 / 11 | tilt 28, heading 9, gyro 1 | 0.010 | - | 1.8 | 0.01 m / 3.0 cm | 9 / 3 | 1.7 | -6 / 13 | no | 0 (max 6.4 deg) | 0 | left -19.7..-2.4 / -21.2..-3.1; right -19.7..-4.9 / -21.7..-3.9 |
| V13_own | 0.05 | 40/40 (20/20 parquet) | 0 / 0 | - | 0.099 | 8.1 | 3.2 | - m / - cm | 25 / 24 | 13.4 | 19 / 33 | no | 0 (max 6.0 deg) | 1 | left -19.7..-2.3 / -18.7..-1.5; right -19.7..-5.0 / -18.7..-3.5 |
| V21_R0 | 0.05 | 0/40 (0/20 parquet) | 40 / 0 | target jump > 0.12 rad 34, gyro 6 | - | - | - | 0.02 m / 3.5 cm | - / - | - | - / - | no | 34 (max 9.2 deg) | 4 | left -18.7..-1.0 / -16.8..0.5; right -19.7..-1.9 / -21.0..-0.4 |
| V21_R1 | 0.05 | 0/40 (0/20 parquet) | 28 / 12 | tilt 19, heading 13, gyro 7 | - | - | - | -0.00 m / 1.7 cm | 10 / 6 | 1.5 | 6 / -2 | no | 1 (max 7.1 deg) | 0 | left -19.7..-0.7 / -19.2..-0.8; right -19.7..-0.2 / -21.7..-1.6 |
| V21_R2 | 0.05 | 0/40 (0/20 parquet) | 25 / 15 | tilt 23, heading 14, gyro 3 | - | - | - | 0.03 m / 2.5 cm | 4 / 5 | 1.8 | -4 / 9 | no | 0 (max 6.7 deg) | 0 | left -19.7..0.7 / -20.2..0.5; right -19.7..1.0 / -21.7..-1.4 |
| V21_R3 | 0.05 | 0/40 (0/20 parquet) | 27 / 13 | tilt 30, heading 8, gyro 1 | - | - | - | 0.00 m / 2.7 cm | 5 / 4 | 1.6 | 2 / 6 | no | 1 (max 6.9 deg) | 0 | left -19.7..-1.6 / -20.4..-1.6; right -19.7..-1.9 / -21.7..-2.5 |

Training pattern: **R1** (among R1-R3: worse-surface completion at 0.025, then 0.05, then faster cadence).

## 2. Training

39,155,013 steps on R1; last window: {"steps": 39100005, "at": "08:32:29", "sps": 1359.5, "episodes": 400, "cur": 0.5, "at_level_n": 332, "at_level_completed": 0.49698795180722893, "at_level_apex_worse_foot_mm": 42.02545720062551, "cur_next": 0.5, "completed": 0.5275, "stops": {"gyro": 1, "tilt": 170, "heading": 18}, "launch_stops": 78, "lat_cm_per_m_med": 15.954282985060525, "dist_m_med": 1.0735015547844715, "toe_L": 46.37343121337682, "toe_R": 46.80574985979719, "step_L": 37.54846156249242, "step_R": 32.90180373609502, "jump_attempts": 0}

DEV checkpoint selection: best `V22_v22_37000k` -> `experiments/walk_v22/runs/v22_20261208/best/v22_37000k.zip` (sha256 `414dbf9ca66afa2a6b45752b89ddd8c2ce217f100de322abfdf7a4537ef3b515`); final `experiments/walk_v22/runs/v22_20261208/train/final/v22_final_39155k.zip`. no checkpoint met the pre-registered retention thresholds on DEV; the best-completing one is carried to FINAL and reported as NOT meeting them

## 3. FINAL comparison (fresh held-out seeds, 160 starts per row: 40 seeds x parquet-like / mat-like x 2 cover placements; every attempt counted)

| condition | cmd | completed (worse surface) | stops: launch / later | main stop reasons | speed after ramp (m/s) | lateral drift cm/m (median) | abs heading err at end (deg) | failed runs: dist / abs drift | toe apex L / R (mm) | ankle swing lift (mm) | step L / R (mm) | retains V21 step | joint step > 0.12 rad | impacts > 3 BW | ankle commanded / achieved (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V13_own | 0.025 | 142/160 (70/80 parquet) | 14 / 4 | heading 10, tilt 6, gyro 2 | 0.094 | 10.7 | 4.2 | 0.03 m / 1.1 cm | 25 / 24 | 13.7 | 16 / 26 | no | 0 (max 6.2 deg) | 1 | left -19.7..-0.6 / -20.5..-0.2; right -19.7..-3.6 / -19.8..-2.1 |
| V21_R0 | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | target jump > 0.12 rad 154, tilt 4, gyro 2 | - | - | - | 0.01 m / 3.2 cm | - / - | - | - / - | no | 154 (max 9.3 deg) | 7 | left -19.7..-0.2 / -18.4..1.0; right -19.7..-1.3 / -21.0..0.3 |
| V21_R1_frozen | 0.025 | 0/160 (0/80 parquet) | 142 / 18 | tilt 103, heading 37, gyro 20 | - | - | - | 0.01 m / 2.3 cm | 13 / 10 | 1.9 | 2 / 8 | no | 0 (max 6.7 deg) | 0 | left -19.7..-1.8 / -19.8..-2.2; right -19.7..-4.8 / -21.0..-2.0 |
| V22_best | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 132, gyro 28 | - | - | - | -0.02 m / 2.1 cm | - / - | - | - / - | no | 0 (max 5.3 deg) | 0 | left -18.8..-2.2 / -18.1..-2.2; right -17.8..-5.4 / -19.4..-3.2 |
| V22_final | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 135, gyro 25 | - | - | - | -0.03 m / 1.7 cm | - / - | - | - / - | no | 0 (max 5.5 deg) | 0 | left -19.7..-2.6 / -19.1..-3.2; right -19.4..-5.4 / -20.1..-4.0 |
| V13_own | 0.05 | 136/160 (68/80 parquet) | 14 / 10 | heading 10, tilt 10, gyro 4 | 0.102 | 10.7 | 4.1 | 0.04 m / 1.1 cm | 25 / 24 | 13.5 | 18 / 26 | no | 0 (max 6.1 deg) | 0 | left -19.7..-0.6 / -19.8..-0.2; right -19.7..-3.6 / -19.8..-2.1 |
| V21_R0 | 0.05 | 0/160 (0/80 parquet) | 160 / 0 | target jump > 0.12 rad 154, tilt 4, gyro 2 | - | - | - | 0.01 m / 3.2 cm | - / - | - | - / - | no | 154 (max 9.3 deg) | 7 | left -19.7..-0.2 / -18.4..1.0; right -19.7..-1.3 / -21.0..0.3 |
| V21_R1_frozen | 0.05 | 0/160 (0/80 parquet) | 142 / 18 | tilt 104, heading 35, gyro 21 | - | - | - | 0.01 m / 2.4 cm | 13 / 10 | 1.9 | 2 / 8 | no | 0 (max 6.7 deg) | 0 | left -19.7..-1.8 / -19.8..-1.7; right -19.7..-1.4 / -21.0..-1.4 |
| V22_best | 0.05 | 0/160 (0/80 parquet) | 160 / 0 | tilt 132, gyro 28 | - | - | - | -0.02 m / 2.1 cm | - / - | - | - / - | no | 0 (max 5.3 deg) | 0 | left -18.8..-2.2 / -18.1..-2.2; right -17.8..-5.4 / -19.4..-3.2 |
| V22_final | 0.05 | 0/160 (0/80 parquet) | 160 / 0 | tilt 135, gyro 25 | - | - | - | -0.03 m / 1.7 cm | - / - | - | - / - | no | 0 (max 5.5 deg) | 0 | left -19.7..-2.6 / -19.1..-3.2; right -19.4..-5.4 / -20.1..-4.0 |

Recommendation by the fixed rule: **none - keep v19_sess_t17p50 as the physical baseline**.

## Clips

- `experiments/walk_v22/runs/v22_20261208/clips/side_23500000.mp4` (side, seed 23500000): {"V13 own pattern": {"completed": false, "stop": "gyro", "stop_t": 0.54}, "V21 original (R0)": {"completed": false, "stop": "target jump > 0.12 rad", "stop_t": 0.72}, "V21 frozen R1": {"completed": false, "stop": "gyro", "stop_t": 0.8}, "V22 best": {"completed": false, "stop": "tilt", "stop_t": 0.6}}
- `experiments/walk_v22/runs/v22_20261208/clips/top_23500000.mp4` (top, seed 23500000): {"V13 own pattern": {"completed": false, "stop": "gyro", "stop_t": 0.54}, "V21 original (R0)": {"completed": false, "stop": "target jump > 0.12 rad", "stop_t": 0.72}, "V21 frozen R1": {"completed": false, "stop": "gyro", "stop_t": 0.8}, "V22 best": {"completed": false, "stop": "tilt", "stop_t": 0.6}}
- `experiments/walk_v22/runs/v22_20261208/clips/side_23500001.mp4` (side, seed 23500001): {"V13 own pattern": {"completed": true, "stop": null, "stop_t": null}, "V21 original (R0)": {"completed": false, "stop": "target jump > 0.12 rad", "stop_t": 0.6}, "V21 frozen R1": {"completed": false, "stop": "tilt", "stop_t": 1.56}, "V22 best": {"completed": false, "stop": "tilt", "stop_t": 0.88}}
- `experiments/walk_v22/runs/v22_20261208/clips/top_23500001.mp4` (top, seed 23500001): {"V13 own pattern": {"completed": true, "stop": null, "stop_t": null}, "V21 original (R0)": {"completed": false, "stop": "target jump > 0.12 rad", "stop_t": 0.6}, "V21 frozen R1": {"completed": false, "stop": "tilt", "stop_t": 1.56}, "V22 best": {"completed": false, "stop": "tilt", "stop_t": 0.88}}
