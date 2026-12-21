# Blue-Bot surface campaign 2026-12-09: parquet / medium / high grip / rug (SIMULATION ONLY)

Generated 2026-12-09 14:46. Code: `experiments/surface_20261209/`. Parent of all three children: **v19_sess_w6000k** (`experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip`, sha256 `47d55dc16d6df01b0ea9861289f97079515541290cb22cb42a73b2556f613fa2`). Training and evaluation at 1.839 kg (converter position ESTIMATED; jittered in training).

## Contact model and what the simulator can represent

- As built: ground, soles and shoes all **condim 3 = sliding friction only** (torsional 0.005 m and rolling 1e-4 coefficients inactive), contact solref (0.02 s, 1.0), solimp width 0.001 m, no margin (`results/contact_inspection.json`). Earlier harness: parquet mu 0.40-0.50, "mat" mu 0.725-1.2, training mu 0.5-1.2.
- Represented now: sliding grip (mu), **pivot resistance** (condim 4 + torsional coefficient in m), **sole sinking** (softer solref timeconst s / wider solimp width m), **pile height / toe catch** (ground margin m: contact and friction start this far above the floor, so a low toe meets resistance). **Not representable**: fibre loops snagging a toe edge, direction-dependent pile, rug creep or bunching, uneven thickness.
- **No coefficient is measured: every surface value is an ESTIMATE in simulator units.**

## Parent sweep and chosen ranges

| condition | mu | condim | torsion (m) | solref timeconst (s) | solimp width (m) | pile margin (m) | success / walks | stalls | falls | watchdog | distance median (m) | dragged steps / walk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parquet | 0.4-0.5 | 3 | 0.005 | 0.02 | 0.001 | 0.0 | 24/24 | 0 | 0 | 0 | 0.903 | 0.00 |
| slide_0.8 | 0.75-0.85 | 3 | 0.005 | 0.02 | 0.001 | 0.0 | 24/24 | 0 | 0 | 0 | 0.982 | 0.00 |
| slide_1.2 | 1.15-1.25 | 3 | 0.005 | 0.02 | 0.001 | 0.0 | 24/24 | 0 | 0 | 0 | 0.999 | 0.00 |
| slide_1.6 | 1.55-1.65 | 3 | 0.005 | 0.02 | 0.001 | 0.0 | 22/24 | 0 | 0 | 2 | 1.024 | 0.00 |
| slide_2.0 | 1.95-2.05 | 3 | 0.005 | 0.02 | 0.001 | 0.0 | 18/24 | 0 | 0 | 6 | 1.044 | 0.33 |
| pivot_1.2_t0.01 | 1.15-1.25 | 4 | 0.01 | 0.02 | 0.001 | 0.0 | 24/24 | 0 | 0 | 0 | 0.994 | 0.04 |
| pivot_1.2_t0.03 | 1.15-1.25 | 4 | 0.03 | 0.02 | 0.001 | 0.0 | 23/24 | 0 | 0 | 1 | 1.007 | 0.00 |
| pivot_1.6_t0.03 | 1.55-1.65 | 4 | 0.03 | 0.02 | 0.001 | 0.0 | 22/24 | 0 | 0 | 2 | 1.014 | 0.00 |
| pivot_1.6_t0.06 | 1.55-1.65 | 4 | 0.06 | 0.02 | 0.001 | 0.0 | 23/24 | 0 | 0 | 1 | 1.024 | 0.00 |
| mat_soft_a | 1.15-1.25 | 4 | 0.03 | 0.03 | 0.002 | 0.0 | 22/24 | 0 | 0 | 2 | 0.979 | 0.00 |
| mat_soft_b | 1.55-1.65 | 4 | 0.03 | 0.04 | 0.003 | 0.0 | 16/24 | 0 | 0 | 8 | 0.978 | 0.88 |
| mat_soft_c | 1.55-1.65 | 4 | 0.04 | 0.06 | 0.005 | 0.0 | 17/24 | 0 | 0 | 7 | 0.597 | 4.88 |
| rug_soft | 1.55-1.65 | 4 | 0.03 | 0.05 | 0.004 | 0.0 | 16/24 | 0 | 0 | 8 | 0.792 | 3.12 |
| rug_pile3 | 1.55-1.65 | 4 | 0.03 | 0.05 | 0.004 | 0.003 | 16/24 | 0 | 0 | 8 | 0.796 | 3.25 |
| rug_pile6 | 1.95-2.05 | 4 | 0.05 | 0.06 | 0.006 | 0.006 | 4/24 | 12 | 0 | 8 | 0.061 | 1.08 |

Choices: {"medium_top": "slide_1.2", "high_condition": "mat_soft_c", "rug_top": "rug_pile6", "rug_eval": "rug_pile3", "sliding_saturation": false}. Notes: sliding saturation (slide_1.6 vs slide_2.0): no; medium top: slide_1.2; no condition produced a repeatable progress loss; high = the softest mat, mat_soft_c; rug conditions that stall the parent or catch its toes: ['rug_soft', 'rug_pile3', 'rug_pile6'].

Training mixes (weight, range; ESTIMATES):

- **v19_grip_medium**: 40% parquet (mu [0.4, 0.5], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 42% medium (mu [0.5, 1.25], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 18% medium (mu [0.5, 1.25], condim 4, torsion [0.005, 0.01] m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m)
- **v19_grip_high**: 30% parquet (mu [0.4, 0.5], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 20% medium (mu [0.5, 1.25], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 50% high (mu [1.4, 1.8], condim 4, torsion [0.02, 0.04] m, solref [0.02, 0.06] s, solimp w [0.001, 0.005] m, margin 0.0 m)
- **v19_grip_rug**: 30% parquet (mu [0.4, 0.5], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 15% medium (mu [0.5, 1.25], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m); 15% high (mu [1.4, 1.8], condim 4, torsion [0.02, 0.04] m, solref [0.02, 0.06] s, solimp w [0.001, 0.005] m, margin 0.0 m); 40% rug (mu [1.5, 2.05], condim 4, torsion [0.02, 0.05] m, solref [0.03, 0.06] s, solimp w [0.002, 0.006] m, margin [0.0, 0.006] m)

Evaluation surfaces: **parquet** mu [0.4, 0.5], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m; **medium** mu [1.15, 1.25], condim 3, torsion 0.005 m, solref 0.02 s, solimp w 0.001 m, margin 0.0 m; **high** mu [1.55, 1.65], condim 4, torsion 0.04 m, solref 0.06 s, solimp w 0.005 m, margin 0.0 m; **rug** mu [1.55, 1.65], condim 4, torsion 0.03 m, solref 0.05 s, solimp w 0.004 m, margin 0.003 m

## Training

- **v19_grip_medium**: 2026-12-09 12:36:40 -> 2026-12-09 14:36:40, 4186701 steps, 10 checkpoints, resumes 0; last window: completion 0.46 (parquet 0.45, other surfaces 0.47), stall rate 0.00.
- **v19_grip_high**: 2026-12-09 12:36:40 -> 2026-12-09 14:36:40, 4109748 steps, 10 checkpoints, resumes 0; last window: completion 0.40 (parquet 0.34, other surfaces 0.42), stall rate 0.00.
- **v19_grip_rug**: 2026-12-09 12:36:40 -> 2026-12-09 14:36:40, 4019889 steps, 10 checkpoints, resumes 0; last window: completion 0.34 (parquet 0.30, other surfaces 0.36), stall rate 0.00.
- Supervisor: 12:34:05 trigger met: REPORT_C3.md written and campaign supervisor exited

- DEV selection v19_grip_medium: **v19_grip_medium@c3_final_4186k** (key failures-all-surfaces, parquet failures, falls, abs sideways, -distance = [1, 0, 0, 6.872506608621198, -0.9324904574032136]); ranking ['c3_final_4186k', 'c3_4000k', 'c3_2000k', 'c3_800k', 'c3_2800k']
- DEV selection v19_grip_high: **v19_grip_high@c3_2000k** (key failures-all-surfaces, parquet failures, falls, abs sideways, -distance = [3, 1, 1, 6.259430432361762, -0.9351873210606695]); ranking ['c3_2000k', 'c3_800k', 'c3_final_4109k', 'c3_2800k', 'c3_4000k']
- DEV selection v19_grip_rug: **v19_grip_rug@c3_2000k** (key failures-all-surfaces, parquet failures, falls, abs sideways, -distance = [0, 0, 0, 7.083176461760066, -0.8995458247737967]); ranking ['c3_2000k', 'c3_2800k', 'c3_4000k', 'c3_final_4019k', 'c3_800k']

## Held-out comparison (HELD4 seeds, identical starts, 40 sessions per model per surface)

Outcome counts per 40: completed = 10 s, no stop, >= 10 cm; **stall** = upright and unstopped but < 10 cm in 10 s (failed walk, counted apart from falls and watchdog stops).

### parquet

| model | completed | stalls | falls | watchdog stops by cause | distance median (m) | sideways signed mean / abs median (cm) | abs heading median (deg) | brake hold / walked | restart reached | restart 5 s walk ok / reached (stalls) | hold after restart / reached |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 36/40 | 0 | 4 | none | 0.859 | 1.1 / 6.4 | 5.0 | 36/36 | 36/40 | 36/36 (0) | 36/36 |
| v19_grip_medium@c3_final_4186k | 31/40 | 0 | 7 | gyro 1, tilt (Pi rule) 1 | 0.865 | -0.3 / 6.2 | 3.7 | 31/31 | 31/40 | 30/31 (0) | 29/31 |
| v19_grip_high@c3_2000k | 34/40 | 0 | 5 | gyro 1 | 0.924 | 1.5 / 7.0 | 4.6 | 33/34 | 33/40 | 33/33 (0) | 33/33 |
| v19_grip_rug@c3_2000k | 34/40 | 0 | 4 | gyro 2 | 0.881 | 2.5 / 7.3 | 4.8 | 34/34 | 34/40 | 34/34 (0) | 34/34 |

### medium

| model | completed | stalls | falls | watchdog stops by cause | distance median (m) | sideways signed mean / abs median (cm) | abs heading median (deg) | brake hold / walked | restart reached | restart 5 s walk ok / reached (stalls) | hold after restart / reached |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 40/40 | 0 | 0 | none | 0.987 | 3.5 / 7.7 | 3.0 | 40/40 | 40/40 | 40/40 (0) | 40/40 |
| v19_grip_medium@c3_final_4186k | 40/40 | 0 | 0 | none | 0.997 | 3.5 / 7.2 | 2.3 | 40/40 | 40/40 | 40/40 (0) | 40/40 |
| v19_grip_high@c3_2000k | 40/40 | 0 | 0 | none | 1.093 | 4.3 / 8.5 | 2.7 | 40/40 | 40/40 | 40/40 (0) | 40/40 |
| v19_grip_rug@c3_2000k | 38/40 | 0 | 2 | none | 1.019 | 3.9 / 7.7 | 2.4 | 38/38 | 38/40 | 38/38 (0) | 38/38 |

### high

| model | completed | stalls | falls | watchdog stops by cause | distance median (m) | sideways signed mean / abs median (cm) | abs heading median (deg) | brake hold / walked | restart reached | restart 5 s walk ok / reached (stalls) | hold after restart / reached |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 31/40 | 0 | 0 | tilt (Pi rule) 5, heading 4 | 0.587 | -0.5 / 10.6 | 9.2 | 27/31 | 29/40 | 29/29 (0) | 29/29 |
| v19_grip_medium@c3_final_4186k | 34/40 | 0 | 0 | heading 4, tilt (Pi rule) 2 | 0.649 | -0.7 / 11.3 | 6.8 | 30/34 | 32/40 | 32/32 (0) | 30/32 |
| v19_grip_high@c3_2000k | 32/40 | 0 | 0 | tilt (Pi rule) 6, heading 2 | 0.834 | 1.0 / 12.0 | 7.0 | 30/32 | 32/40 | 32/32 (0) | 32/32 |
| v19_grip_rug@c3_2000k | 32/40 | 0 | 0 | heading 4, tilt (Pi rule) 4 | 0.772 | 1.0 / 12.0 | 3.9 | 32/32 | 32/40 | 32/32 (0) | 32/32 |

### rug

| model | completed | stalls | falls | watchdog stops by cause | distance median (m) | sideways signed mean / abs median (cm) | abs heading median (deg) | brake hold / walked | restart reached | restart 5 s walk ok / reached (stalls) | hold after restart / reached |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 36/40 | 0 | 0 | tilt (Pi rule) 2, heading 2 | 0.795 | 2.4 / 10.2 | 2.8 | 36/36 | 36/40 | 34/36 (0) | 34/36 |
| v19_grip_medium@c3_final_4186k | 36/40 | 0 | 0 | heading 4 | 0.810 | 2.4 / 10.3 | 4.8 | 36/36 | 36/40 | 36/36 (0) | 36/36 |
| v19_grip_high@c3_2000k | 34/40 | 0 | 0 | tilt (Pi rule) 4, heading 2 | 0.955 | 3.6 / 10.5 | 4.9 | 34/34 | 34/40 | 33/34 (0) | 33/34 |
| v19_grip_rug@c3_2000k | 40/40 | 0 | 0 | none | 0.921 | 4.8 / 11.0 | 3.6 | 39/40 | 40/40 | 40/40 (0) | 40/40 |

### First 2 s (startup), scored separately

| model | surface | stops in first 2 s | peak forward pitch median (deg) | peak abs roll median (deg) | peak total tilt max (deg) | min Pi-rule margin median (deg) | distance at 2 s median (m) |
|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | parquet | 0 | 6.8 | 8.4 | 14.8 | 5.4 | 0.125 |
| v19_sess_w6000k | medium | 0 | 6.1 | 8.3 | 13.7 | 5.8 | 0.139 |
| v19_sess_w6000k | high | 2 | 5.1 | 5.2 | 15.5 | 8.5 | 0.030 |
| v19_sess_w6000k | rug | 0 | 4.5 | 6.1 | 12.4 | 8.7 | 0.073 |
| v19_grip_medium@c3_final_4186k | parquet | 3 | 7.1 | 8.5 | 15.1 | 4.6 | 0.125 |
| v19_grip_medium@c3_final_4186k | medium | 0 | 6.2 | 8.5 | 13.1 | 5.1 | 0.149 |
| v19_grip_medium@c3_final_4186k | high | 0 | 4.8 | 5.8 | 10.1 | 8.4 | 0.053 |
| v19_grip_medium@c3_final_4186k | rug | 0 | 4.3 | 5.9 | 12.0 | 8.2 | 0.087 |
| v19_grip_high@c3_2000k | parquet | 2 | 6.7 | 8.6 | 14.8 | 4.4 | 0.137 |
| v19_grip_high@c3_2000k | medium | 0 | 6.0 | 8.6 | 14.0 | 5.1 | 0.166 |
| v19_grip_high@c3_2000k | high | 0 | 5.0 | 5.8 | 11.4 | 8.2 | 0.074 |
| v19_grip_high@c3_2000k | rug | 0 | 4.4 | 6.4 | 13.6 | 7.6 | 0.105 |
| v19_grip_rug@c3_2000k | parquet | 3 | 7.5 | 8.4 | 14.1 | 5.2 | 0.133 |
| v19_grip_rug@c3_2000k | medium | 0 | 6.4 | 8.3 | 13.1 | 5.2 | 0.157 |
| v19_grip_rug@c3_2000k | high | 0 | 5.7 | 5.8 | 11.1 | 7.8 | 0.078 |
| v19_grip_rug@c3_2000k | rug | 0 | 5.4 | 7.0 | 12.5 | 7.5 | 0.112 |

### Steady walking: feet and straightness (completed walks, medians, physical L / R)

| model | surface | step length L / R (mm) | swing lift L / R (mm) | toe clearance at swing apex L / R (mm) | dragged steps / walk | stance slip L / R (mm/s) | stance pivot L / R (deg/s) | corr(step L-R, heading) | corr(lift L-R, sideways) |
|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | parquet | 18.9 / 21.1 | 11.8 / 15.2 | 18.9 / 18.8 | 0.03 | 28.8 / 25.8 | 14.4 / 12.7 | -0.81 | -0.01 |
| v19_sess_w6000k | medium | 23.4 / 30.8 | 13.4 / 15.9 | 17.3 / 18.3 | 0.00 | 21.8 / 23.9 | 7.6 / 8.5 | -0.85 | 0.01 |
| v19_sess_w6000k | high | 8.6 / 9.5 | 2.0 / 2.7 | 4.1 / 4.1 | 6.97 | 25.2 / 26.0 | 7.6 / 7.7 | -0.97 | -0.39 |
| v19_sess_w6000k | rug | 15.7 / 23.6 | 6.6 / 6.0 | 6.6 / 6.5 | 1.65 | 21.0 / 23.5 | 8.8 / 8.9 | -0.92 | -0.22 |
| v19_grip_medium@c3_final_4186k | parquet | 19.4 / 23.2 | 13.6 / 13.4 | 19.6 / 20.1 | 0.00 | 30.1 / 26.7 | 12.7 / 11.5 | -0.90 | 0.03 |
| v19_grip_medium@c3_final_4186k | medium | 23.0 / 33.1 | 13.7 / 16.3 | 18.1 / 19.1 | 0.05 | 22.5 / 24.1 | 7.1 / 8.1 | -0.92 | -0.08 |
| v19_grip_medium@c3_final_4186k | high | 6.8 / 7.3 | 3.5 / 5.3 | 4.5 / 4.4 | 5.75 | 22.3 / 22.7 | 7.2 / 7.3 | -0.97 | -0.43 |
| v19_grip_medium@c3_final_4186k | rug | 15.0 / 26.3 | 8.3 / 8.6 | 7.3 / 8.1 | 1.38 | 23.4 / 24.8 | 8.3 / 8.4 | -0.93 | -0.09 |
| v19_grip_high@c3_2000k | parquet | 21.2 / 22.4 | 13.9 / 16.4 | 19.7 / 19.7 | 0.00 | 33.0 / 29.8 | 17.1 / 15.2 | -0.85 | 0.19 |
| v19_grip_high@c3_2000k | medium | 24.8 / 34.2 | 14.0 / 16.2 | 18.4 / 19.4 | 0.00 | 24.5 / 25.3 | 9.1 / 10.1 | -0.88 | 0.10 |
| v19_grip_high@c3_2000k | high | 11.1 / 14.5 | 3.2 / 3.5 | 4.8 / 5.5 | 3.75 | 23.7 / 24.4 | 9.1 / 8.9 | -0.95 | -0.46 |
| v19_grip_high@c3_2000k | rug | 17.0 / 28.5 | 7.8 / 7.4 | 8.4 / 8.4 | 1.05 | 24.1 / 25.6 | 10.9 / 10.9 | -0.91 | -0.27 |
| v19_grip_rug@c3_2000k | parquet | 20.9 / 13.9 | 13.2 / 14.5 | 19.8 / 19.7 | 0.05 | 33.2 / 28.4 | 16.2 / 14.7 | -0.89 | 0.20 |
| v19_grip_rug@c3_2000k | medium | 23.4 / 31.2 | 12.8 / 14.5 | 18.4 / 19.1 | 0.00 | 23.8 / 25.8 | 8.1 / 9.0 | -0.90 | 0.21 |
| v19_grip_rug@c3_2000k | high | 10.0 / 20.5 | 2.6 / 4.1 | 5.1 / 5.0 | 3.85 | 24.0 / 26.6 | 9.5 / 8.9 | -0.89 | -0.37 |
| v19_grip_rug@c3_2000k | rug | 15.5 / 23.7 | 8.3 / 8.1 | 7.9 / 8.6 | 1.45 | 24.0 / 26.0 | 10.3 / 10.5 | -0.93 | -0.24 |

## Parquet check and recommendation

- v19_grip_medium@c3_final_4186k: parquet 31/40 vs parent 36/40, distance 0.865 vs 0.859 m -> **PARQUET LOSS FLAGGED**; failures over all four surfaces 19/160 vs parent 17/160 (falls 7 vs 4, stalls 0 vs 0).
- v19_grip_high@c3_2000k: parquet 34/40 vs parent 36/40, distance 0.924 vs 0.859 m -> parquet kept; failures over all four surfaces 20/160 vs parent 17/160 (falls 5 vs 4, stalls 0 vs 0).
- v19_grip_rug@c3_2000k: parquet 34/40 vs parent 36/40, distance 0.881 vs 0.859 m -> parquet kept; failures over all four surfaces 16/160 vs parent 17/160 (falls 6 vs 4, stalls 0 vs 0).

No child beat the frozen parent without a parquet loss: **keep v19_sess_w6000k** for the demo.

## Checkpoints

- v19_grip_medium selected `experiments/surface_20261209/runs/v19_grip_medium/final/c3_final_4186k.zip` sha256 `ef2b5550d1dc3fa42ca1e9c1f39f9194dc0348e4b4f693fc5da870e487b0628f`; normaliser sha256 `8e9c0847b99d94c01cff3461cdadfd243a936292d41edf405256daa52c32465e`; all checkpoints in `experiments/surface_20261209/runs/v19_grip_medium/`.
- v19_grip_high selected `experiments/surface_20261209/runs/v19_grip_high/checkpoints/c3_2000k.zip` sha256 `95bb17184296d6cfc94162f5f6e77961befc73ee29870e4554aec2f053a4eaa4`; normaliser sha256 `93f4702747de737a17f4cd480ba5edc89a6669adac69d4bacad373553de79894`; all checkpoints in `experiments/surface_20261209/runs/v19_grip_high/`.
- v19_grip_rug selected `experiments/surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip` sha256 `fa5d31df94007f76ee0c141e419058b1fa35acbadcda2b861199002a71e77e50`; normaliser sha256 `38a1e06b6aea1cd99ae33526b88ed934edba1bb794b40e08bf6e0c841ef6dc52`; all checkpoints in `experiments/surface_20261209/runs/v19_grip_rug/`.

Nothing here touched the Pi, the seven Columbia presets, the archive, the parents or Gemini's default.
