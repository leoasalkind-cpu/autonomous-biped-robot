# SPEEDSTERS ROUND 2: V81 (faster precise walker, from V80 final) and V101 (reliable runner, from V100 final), 7 h (simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Started 2026-12-14 14:14:33, training deadline 2026-12-14 21:14. 8 envs per lineage. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent (harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.

V80 / V81 score = 100 good - 60 falls + 150 share(9-11) - 30 clearance deficit (mm, per foot lift + apex vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). V100 / V101 score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m. Window seeds 81100000+, final seeds 81500000+ (new).

## Window 1 (2026-12-14 16:37:29): V81 speed stage 0 -> 1, V101 speed floor {'rug': 0.218, 'hard': 0.2308} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V81 w1 g0_50800k | 164.4 | 0.97 | 0.00 | 8.91 | 9.40 | 8.20 | 9.82 | 0.84 | 1.87 | 0.35 | 3.1 / 16.0 | 8.02 / 8.05 | 11.83 / 11.97 | 0.00 | 18.4 | 4.38 | 0.001 | {'target jump > 0.12 rad': 1} |
| V101 w1 g0_48800k | 87.8 | 0.66 | 0.25 | 14.28 | 21.20 | 15.77 | 7.70 | 1.60 | 3.65 | 0.19 | -10.3 / 16.8 | 5.31 / 6.01 | 13.49 / 13.78 | 0.99 | 35.8 | 4.24 | 0.003 | {'tilt (Pi rule)': 5, 'heading': 3, 'gyro': 3} |
| V60.2 (parent) | 139.5 | 0.94 | 0.03 | 7.08 | 7.56 | 5.99 | 9.98 | 0.76 | 2.18 | 0.32 | 3.0 / 17.1 | 6.01 / 6.29 | 10.17 / 10.00 | 0.00 | 13.1 | 4.46 | 0.000 | {'tilt (Pi rule)': 1} |
| V80 final g4_42905k (ref) | 162.6 | 0.97 | 0.00 | 8.68 | 9.17 | 8.26 | 9.72 | 0.89 | 1.99 | 0.35 | 0.3 / 16.2 | 7.16 / 7.08 | 11.07 / 11.08 | 0.00 | 17.0 | 4.41 | 0.000 | {'heading': 1} |
| V100 final g6_40972k (ref) | 97.8 | 0.75 | 0.19 | 16.42 | 21.06 | 18.14 | 9.09 | 1.37 | 2.78 | 0.21 | -10.6 / 18.9 | 5.61 / 5.96 | 14.27 / 14.36 | 0.74 | 37.9 | 4.14 | 0.001 | {'tilt (Pi rule)': 2, 'heading': 2, 'gyro': 4} |

## Window 2 (2026-12-14 18:56:45): V81 speed stage 1 -> 2, V101 speed floor {'rug': 0.218, 'hard': 0.2316} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V81 w2 g1_58000k | 136.3 | 0.78 | 0.00 | 7.75 | 9.79 | 7.49 | 9.73 | 0.89 | 1.88 | 0.35 | 2.6 / 15.7 | 8.48 / 8.88 | 12.74 / 12.83 | 0.00 | 18.6 | 4.32 | 0.000 | {'target jump > 0.12 rad': 6, 'heading': 1} |
| V101 w2 g1_56000k | 89.9 | 0.69 | 0.22 | 14.83 | 20.89 | 17.38 | 8.09 | 1.51 | 4.20 | 0.20 | -11.3 / 16.9 | 4.96 / 5.27 | 13.26 / 13.49 | 2.07 | 37.3 | 4.15 | 0.001 | {'tilt (Pi rule)': 3, 'heading': 2, 'gyro': 4, 'target jump > 0.12 rad': 1} |
| V60.2 (parent) | 139.5 | 0.94 | 0.03 | 7.08 | 7.56 | 5.99 | 9.98 | 0.76 | 2.18 | 0.32 | 3.0 / 17.1 | 6.01 / 6.29 | 10.17 / 10.00 | 0.00 | 13.1 | 4.46 | 0.000 | {'tilt (Pi rule)': 1} |
| V80 final g4_42905k (ref) | 162.6 | 0.97 | 0.00 | 8.68 | 9.17 | 8.26 | 9.72 | 0.89 | 1.99 | 0.35 | 0.3 / 16.2 | 7.16 / 7.08 | 11.07 / 11.08 | 0.00 | 17.0 | 4.41 | 0.000 | {'heading': 1} |
| V100 final g6_40972k (ref) | 97.8 | 0.75 | 0.19 | 16.42 | 21.06 | 18.14 | 9.09 | 1.37 | 2.78 | 0.21 | -10.6 / 18.9 | 5.61 / 5.96 | 14.27 / 14.36 | 0.74 | 37.9 | 4.14 | 0.001 | {'tilt (Pi rule)': 2, 'heading': 2, 'gyro': 4} |

## FINAL held-out evaluation (seeds 81500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 125.2 | 0.87 | 0.09 | 6.07 | 7.03 | 5.65 | 9.67 | 0.84 | 2.48 | 0.29 | -9.6 / 18.3 | 5.12 / 4.35 | 7.73 / 7.93 | 0.00 | 10.4 | 4.50 | 0.001 | {'tilt (Pi rule)': 5, 'ended': 1, 'heading': 1, 'gyro': 1} |
| V80 final g4_42905k (ref) | 135.2 | 0.82 | 0.10 | 7.41 | 9.00 | 7.69 | 9.23 | 0.96 | 2.86 | 0.31 | -10.8 / 17.2 | 5.84 / 4.72 | 8.69 / 8.75 | 0.00 | 14.7 | 4.43 | 0.001 | {'tilt (Pi rule)': 6, 'heading': 2, 'gyro': 1, 'ended': 3} |
| V100 final g6_40972k (ref) | 57.2 | 0.50 | 0.38 | 11.65 | 20.79 | 12.82 | 8.21 | 1.51 | 4.32 | 0.19 | -10.0 / 19.6 | 5.26 / 4.87 | 13.20 / 13.21 | 0.00 | 33.3 | 4.17 | 0.001 | {'tilt (Pi rule)': 19, 'gyro': 7, 'heading': 7, 'ended': 1} |
| V81 w1 g0_50800k | 147.7 | 0.85 | 0.10 | 7.94 | 9.47 | 8.00 | 9.47 | 0.93 | 2.59 | 0.33 | -10.5 / 16.8 | 6.69 / 5.42 | 9.71 / 9.56 | 0.00 | 16.4 | 4.32 | 0.000 | {'target jump > 0.12 rad': 1, 'tilt (Pi rule)': 6, 'heading': 2, 'gyro': 1} |
| V81 w2 g1_58000k | 136.9 | 0.76 | 0.07 | 7.39 | 9.64 | 8.22 | 9.67 | 0.97 | 1.78 | 0.35 | -10.5 / 16.6 | 7.63 / 6.14 | 10.58 / 10.44 | 0.00 | 17.3 | 4.27 | 0.000 | {'target jump > 0.12 rad': 8, 'tilt (Pi rule)': 3, 'heading': 3, 'gyro': 2} |
| V81 final g1_64414k | 146.0 | 0.82 | 0.09 | 8.11 | 9.90 | 8.45 | 9.38 | 0.95 | 2.02 | 0.33 | -9.5 / 17.7 | 8.30 / 6.72 | 9.99 / 10.08 | 0.00 | 18.1 | 4.37 | 0.001 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1, 'heading': 5, 'gyro': 2} |
| V101 w1 g0_48800k | 72.5 | 0.56 | 0.29 | 12.21 | 20.81 | 13.86 | 7.72 | 1.55 | 3.97 | 0.16 | -10.3 / 19.0 | 4.63 / 4.18 | 11.83 / 12.04 | 0.66 | 34.4 | 4.08 | 0.001 | {'tilt (Pi rule)': 14, 'target jump > 0.12 rad': 1, 'gyro': 6, 'heading': 8, 'ended': 1} |
| V101 w2 g1_56000k | 76.8 | 0.62 | 0.31 | 12.98 | 20.65 | 14.23 | 8.34 | 1.44 | 3.46 | 0.20 | -9.5 / 19.7 | 4.58 / 4.30 | 12.06 / 12.32 | 0.59 | 34.2 | 4.14 | 0.001 | {'tilt (Pi rule)': 13, 'gyro': 8, 'heading': 5} |
| V101 final g1_62536k | 77.6 | 0.59 | 0.28 | 12.89 | 20.84 | 14.63 | 8.48 | 1.53 | 3.05 | 0.18 | -9.6 / 20.0 | 5.86 / 5.05 | 13.21 / 13.31 | 0.00 | 35.2 | 4.05 | 0.001 | {'tilt (Pi rule)': 13, 'gyro': 6, 'target jump > 0.12 rad': 2, 'heading': 7} |

### Per surface (cm/s, good, share 9-11, lift L / R)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|60s |
|---|---|---|---|---|---|
| V60.2 (parent) | 8.9 / 1.00 / 0.28 / 7.8-7.7 | 5.3 / 1.00 / 0.29 / 2.4-1.5 | 5.7 / 0.67 / 0.33 / 13.1-11.8 | 5.6 / 0.88 / 0.32 / 3.0-2.2 | 4.8 / 0.75 / 0.17 / 4.2-3.9 |
| V80 final g4_42905k (ref) | 10.3 / 1.00 / 0.32 / 8.3-8.2 | 7.7 / 1.00 / 0.30 / 3.1-1.8 | 4.7 / 0.42 / 0.43 / 13.4-12.5 | 7.7 / 0.92 / 0.28 / 4.1-2.9 | 5.7 / 0.62 / 0.21 / 5.5-4.4 |
| V100 final g6_40972k (ref) | 20.5 / 0.92 / 0.21 / 6.5-6.3 | 12.0 / 0.58 / 0.17 / 3.0-3.4 | 3.2 / 0.08 / 0.28 / 8.0-9.5 | 12.8 / 0.50 / 0.17 / 4.2-2.8 | 7.0 / 0.38 / 0.17 / 7.5-7.9 |
| V81 w1 g0_50800k | 10.4 / 1.00 / 0.34 / 8.8-8.7 | 8.5 / 1.00 / 0.31 / 3.8-2.3 | 5.9 / 0.67 / 0.50 / 14.1-13.0 | 8.0 / 0.88 / 0.31 / 4.8-3.4 | 6.2 / 0.62 / 0.23 / 6.4-5.1 |
| V81 w2 g1_58000k | 9.7 / 0.92 / 0.36 / 9.6-9.5 | 8.2 / 0.92 / 0.33 / 5.1-3.1 | 4.1 / 0.42 / 0.42 / 14.0-13.7 | 8.2 / 0.88 / 0.33 / 6.2-4.4 | 5.1 / 0.50 / 0.30 / 8.1-6.2 |
| V81 final g1_64414k | 10.5 / 1.00 / 0.34 / 10.3-10.1 | 9.2 / 1.00 / 0.33 / 5.0-3.1 | 4.4 / 0.42 / 0.45 / 16.1-14.1 | 8.5 / 0.88 / 0.29 / 6.6-4.7 | 7.5 / 0.75 / 0.23 / 9.4-8.3 |
| V101 w1 g0_48800k | 20.6 / 0.92 / 0.21 / 5.8-5.6 | 12.5 / 0.58 / 0.18 / 2.9-3.3 | 3.9 / 0.17 / 0.35 / 6.7-7.8 | 13.9 / 0.67 / 0.11 / 3.8-2.6 | 6.9 / 0.25 / 0.10 / 6.4-5.7 |
| V101 w2 g1_56000k | 22.1 / 1.00 / 0.23 / 5.1-5.2 | 12.6 / 0.58 / 0.26 / 2.7-3.4 | 3.9 / 0.17 / 0.36 / 6.1-8.4 | 14.2 / 0.71 / 0.15 / 3.4-2.5 | 9.7 / 0.50 / 0.09 / 7.5-6.3 |
| V101 final g1_62536k | 21.0 / 0.92 / 0.24 / 6.5-6.5 | 13.6 / 0.67 / 0.18 / 4.1-4.0 | 1.8 / 0.00 / 0.22 / 8.0-10.2 | 14.6 / 0.71 / 0.15 / 4.8-3.4 | 11.1 / 0.50 / 0.14 / 8.3-6.5 |

## Events

- v81 2026-12-14 14:14:33: start initial: continue the parent final gen 0 from g4_42905k
- v81 2026-12-14 16:41:32: stop control 1: window 1 16:45: save a checkpoint before the anchor change 
- v81 2026-12-14 16:41:32: stop control 2: window 1 16:45: anchor 0.002 -> 0.0005 (anchor term 0.012 = 60 % of |pg| at only 0.86 deg from V80 final and growing with the square of the move; w1 held-out speed only +2.5 %) 
- v81 2026-12-14 16:41:32: start control 2: window 1 16:45: anchor 0.002 -> 0.0005 (anchor term 0.012 = 60 % of |pg| at only 0.86 deg from V80 final and growing with the square of the move; w1 held-out speed only +2.5 %) gen 1 from g0_51217k
- v101 2026-12-14 14:14:33: start initial: continue the parent final gen 0 from g6_40972k
- v101 2026-12-14 16:41:34: stop control 3: window 1 16:45: save a checkpoint before loading the backward-lean guard 
- v101 2026-12-14 16:41:34: stop control 4: window 1 16:45: load speed.py with the backward-lean guard (K_B 1, P_LO 4, P_SC 2) 
- v101 2026-12-14 16:41:34: start control 4: window 1 16:45: load speed.py with the backward-lean guard (K_B 1, P_LO 4, P_SC 2) gen 1 from g0_49385k
- 2026-12-14 14:44:35 v101 reward cfg: speed floor v_tgt {'rug': 0.2029, 'hard': 0.2209} -> {'rug': 0.2076, 'hard': 0.23} (raised to the training median speed per class)
- 2026-12-14 15:14:36 v101 reward cfg: speed floor v_tgt {'rug': 0.2076, 'hard': 0.23} -> {'rug': 0.218, 'hard': 0.23} (raised to the training median speed per class)
- 2026-12-14 16:14:39 v101 reward cfg: speed floor v_tgt {'rug': 0.218, 'hard': 0.23} -> {'rug': 0.218, 'hard': 0.2308} (raised to the training median speed per class)
- 2026-12-14 16:37:29 v81 reward cfg: speed stage -> 1
- 2026-12-14 17:15:05 v101 reward cfg: speed floor v_tgt {'rug': 0.218, 'hard': 0.2308} -> {'rug': 0.218, 'hard': 0.2316} (raised to the training median speed per class)
- 2026-12-14 18:56:45 v81 reward cfg: speed stage -> 2
