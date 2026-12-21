# SPEEDSTERS EXACT ANGLE: V83a / V83b (from V82A / V82B final), V104 (from V102 final), V105 (from V103 final): hold 11.5 deg IMU on the robot, simulation only

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Started 2026-12-15 13:37:55, training deadline 2026-12-15 21:37. 6 envs per lineage. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent (harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.

Precise score = 100 good - 60 falls + 150 share(within 1 deg of the target: V83 / V82 14.6) - 30 clearance deficit (mm vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). Runner score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m + 150 share(within 1 deg of the target: V104 / V102 8.0, V105 / V103 6.8). Both - 20 x |mean pitch - target| - 20 x in-walk pitch sd. Pitch targets in training are in the IMU frame (robot-equivalent + random mount bias); the harness reports true pitch (~0.35 deg lower). Window seeds 83100000+, final seeds 83500000+ (new).

## Window 1 (2026-12-15 16:44:35): pitch targets {'v83a': 12.5, 'v83b': 13.5, 'v104': 8.0, 'v105': 6.8}, runner speed floors {'v104': {'rug': 0.213, 'hard': 0.2352}, 'v105': {'rug': 0.2158, 'hard': 0.2373}} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V83A w1 g0_76599k | 1.5 | 0.72 | 0.19 | 8.00 | 10.72 | 8.33 | 11.11 | 0.86 | 2.05 | 0.16 | 4.9 / 17.6 | 6.65 / 8.92 | 11.82 / 13.68 | 0.00 | 19.6 | 4.16 | 0.000 | {'tilt (Pi rule)': 6, 'ended': 2, 'heading': 1} |
| V83B w1 g0_80800k | 38.1 | 0.81 | 0.12 | 8.60 | 10.44 | 7.86 | 11.61 | 0.98 | 3.71 | 0.23 | -10.7 / 18.9 | 5.60 / 8.07 | 10.68 / 11.79 | 0.00 | 19.0 | 4.28 | 0.000 | {'tilt (Pi rule)': 4, 'heading': 2} |
| V104 w1 g0_71200k | 51.2 | 0.53 | 0.34 | 12.40 | 20.82 | 11.65 | 8.43 | 1.31 | 3.52 | 0.17 | -9.8 / 16.6 | 3.83 / 5.30 | 12.98 / 13.99 | 3.02 | 36.7 | 4.09 | 0.001 | {'tilt (Pi rule)': 8, 'gyro': 3, 'heading': 2, 'ended': 1, 'target jump > 0.12 rad': 1} |
| V105 w1 g0_59155k | 18.0 | 0.50 | 0.44 | 12.35 | 21.85 | 13.48 | 8.41 | 1.49 | 3.31 | 0.17 | -7.3 / 18.3 | 4.39 / 5.36 | 14.20 / 15.00 | 2.41 | 35.1 | 4.37 | 0.001 | {'tilt (Pi rule)': 6, 'target jump > 0.12 rad': 2, 'gyro': 8} |
| V60.2 (parent) | 89.0 | 0.91 | 0.09 | 7.48 | 8.25 | 6.18 | 10.24 | 0.84 | 2.80 | 0.17 | -10.2 / 18.0 | 5.21 / 6.95 | 9.77 / 10.54 | 0.00 | 14.8 | 4.37 | 0.000 | {'tilt (Pi rule)': 3} |
| V82A final g0_76034k (ref) | 18.6 | 0.75 | 0.16 | 8.30 | 10.69 | 8.95 | 11.39 | 0.87 | 2.15 | 0.19 | 5.4 / 19.7 | 6.52 / 8.74 | 11.84 / 13.78 | 0.00 | 20.4 | 4.21 | 0.001 | {'tilt (Pi rule)': 5, 'ended': 2, 'target jump > 0.12 rad': 1} |
| V82B final g0_75949k (ref) | 63.8 | 0.91 | 0.06 | 9.29 | 10.37 | 9.72 | 11.94 | 0.90 | 2.09 | 0.22 | 6.2 / 19.5 | 6.08 / 7.95 | 11.10 / 12.16 | 0.00 | 20.0 | 4.39 | 0.001 | {'gyro': 1, 'heading': 1, 'tilt (Pi rule)': 1} |
| V102 final g0_66476k (ref) | 62.0 | 0.56 | 0.34 | 11.79 | 19.71 | 12.53 | 8.42 | 1.26 | 2.85 | 0.21 | -9.9 / 20.9 | 3.91 / 5.34 | 12.42 / 13.31 | 2.91 | 35.2 | 4.18 | 0.001 | {'tilt (Pi rule)': 6, 'gyro': 5, 'heading': 2, 'target jump > 0.12 rad': 1} |
| V103 final g0_58603k (ref) | 18.3 | 0.44 | 0.38 | 11.71 | 22.00 | 13.70 | 8.34 | 1.40 | 3.42 | 0.17 | -10.7 / 18.1 | 4.14 / 5.07 | 14.05 / 14.92 | 2.95 | 35.1 | 4.39 | 0.002 | {'tilt (Pi rule)': 7, 'target jump > 0.12 rad': 3, 'gyro': 5, 'heading': 3} |

## FINAL held-out evaluation (seeds 83500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 114.4 | 0.97 | 0.01 | 7.20 | 7.69 | 6.66 | 10.77 | 0.74 | 2.19 | 0.32 | 3.5 / 18.4 | 4.57 / 4.14 | 8.36 / 8.66 | 0.00 | 11.8 | 4.67 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 1} |
| V82A final g0_76034k (ref) | 56.5 | 0.94 | 0.03 | 9.91 | 10.78 | 10.24 | 11.51 | 0.85 | 1.88 | 0.13 | 4.6 / 18.4 | 6.77 / 5.92 | 11.58 / 11.20 | 0.00 | 21.0 | 4.33 | 0.000 | {'tilt (Pi rule)': 2, 'heading': 2} |
| V82B final g0_75949k (ref) | 81.3 | 0.96 | 0.03 | 9.60 | 10.29 | 9.72 | 12.39 | 0.84 | 1.69 | 0.19 | 4.7 / 19.1 | 5.85 / 5.13 | 10.83 / 10.59 | 0.00 | 17.3 | 4.59 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 1, 'gyro': 1} |
| V102 final g0_66476k (ref) | 90.8 | 0.72 | 0.19 | 15.57 | 19.90 | 16.21 | 9.04 | 1.23 | 2.19 | 0.29 | -9.8 / 20.8 | 3.88 / 3.33 | 12.11 / 11.82 | 1.50 | 36.7 | 3.99 | 0.000 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1, 'gyro': 9, 'heading': 3, 'ended': 2} |
| V103 final g0_58603k (ref) | 71.4 | 0.63 | 0.26 | 14.31 | 21.42 | 14.96 | 7.89 | 1.38 | 2.69 | 0.25 | -10.4 / 16.0 | 4.84 / 4.54 | 13.85 / 13.11 | 0.00 | 36.3 | 4.13 | 0.001 | {'target jump > 0.12 rad': 3, 'tilt (Pi rule)': 8, 'gyro': 10, 'heading': 3, 'ended': 1} |
| V83A w1 g0_76599k | 52.7 | 0.93 | 0.01 | 9.79 | 10.80 | 10.26 | 11.45 | 0.84 | 1.87 | 0.13 | 4.5 / 18.2 | 6.64 / 5.77 | 11.46 / 11.07 | 0.00 | 20.9 | 4.33 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 3, 'target jump > 0.12 rad': 1} |
| V83B w1 g0_80800k | 93.5 | 0.93 | 0.01 | 9.50 | 10.35 | 9.59 | 12.77 | 0.85 | 1.63 | 0.24 | 6.1 / 19.0 | 5.30 / 4.47 | 10.19 / 9.85 | 0.00 | 15.6 | 4.71 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 2, 'ended': 2} |
| V83B final g0_82926k | 85.1 | 0.87 | 0.03 | 9.41 | 10.48 | 9.63 | 12.73 | 0.83 | 1.61 | 0.24 | 6.0 / 19.1 | 5.52 / 4.78 | 10.45 / 10.09 | 0.00 | 16.0 | 4.67 | 0.000 | {'tilt (Pi rule)': 2, 'heading': 2, 'ended': 5} |
| V104 w1 g0_71200k | 84.8 | 0.65 | 0.22 | 14.25 | 20.75 | 14.91 | 8.42 | 1.36 | 3.30 | 0.25 | -10.1 / 17.1 | 3.49 / 3.03 | 12.15 / 11.91 | 2.19 | 37.6 | 3.78 | 0.001 | {'tilt (Pi rule)': 7, 'target jump > 0.12 rad': 5, 'gyro': 8, 'heading': 3, 'ended': 1} |
| V104 final g0_73284k | 82.2 | 0.68 | 0.22 | 15.19 | 20.68 | 17.97 | 8.71 | 1.35 | 2.80 | 0.25 | -10.9 / 21.3 | 3.52 / 3.17 | 11.95 / 11.80 | 2.01 | 36.2 | 4.07 | 0.000 | {'tilt (Pi rule)': 7, 'gyro': 8, 'heading': 5, 'ended': 2} |
| V105 w1 g0_59155k | 74.7 | 0.62 | 0.22 | 14.89 | 21.69 | 15.25 | 7.86 | 1.35 | 2.92 | 0.25 | -9.7 / 15.9 | 4.64 / 4.28 | 13.80 / 13.18 | 0.00 | 36.0 | 4.18 | 0.002 | {'target jump > 0.12 rad': 4, 'tilt (Pi rule)': 8, 'gyro': 7, 'heading': 3, 'ended': 4} |

### Per surface (cm/s, good, share 9-11, lift L / R)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|60s |
|---|---|---|---|---|---|
| V60.2 (parent) | 9.1 / 1.00 / 0.35 / 7.3-5.9 | 5.4 / 0.92 / 0.39 / 1.8-0.7 | 8.5 / 1.00 / 0.34 / 12.9-11.3 | 6.7 / 0.96 / 0.27 / 2.6-2.4 | 6.7 / 1.00 / 0.33 / 2.7-3.7 |
| V82A final g0_76034k (ref) | 11.1 / 1.00 / 0.09 / 9.6-7.5 | 10.6 / 1.00 / 0.18 / 2.5-1.8 | 7.3 / 0.75 / 0.07 / 15.3-13.0 | 10.2 / 0.96 / 0.17 / 5.0-4.7 | 10.2 / 1.00 / 0.10 / 6.3-6.1 |
| V82B final g0_75949k (ref) | 10.9 / 1.00 / 0.21 / 9.1-7.0 | 9.8 / 1.00 / 0.24 / 2.1-1.3 | 7.9 / 0.83 / 0.16 / 13.1-11.9 | 9.7 / 0.96 / 0.20 / 4.3-3.7 | 9.7 / 1.00 / 0.08 / 5.0-5.2 |
| V102 final g0_66476k (ref) | 20.5 / 0.83 / 0.20 / 4.0-2.8 | 15.0 / 0.75 / 0.32 / 2.0-1.2 | 7.6 / 0.17 / 0.29 / 9.3-9.0 | 16.2 / 0.83 / 0.29 / 3.2-2.7 | 19.0 / 1.00 / 0.38 / 4.1-3.9 |
| V103 final g0_58603k (ref) | 22.0 / 0.92 / 0.16 / 5.3-3.8 | 14.1 / 0.67 / 0.27 / 2.9-2.3 | 3.8 / 0.17 / 0.23 / 11.7-10.3 | 15.0 / 0.67 / 0.25 / 3.8-3.7 | 16.8 / 0.75 / 0.37 / 5.2-6.2 |
| V83A w1 g0_76599k | 10.1 / 0.92 / 0.08 / 9.5-7.1 | 10.6 / 1.00 / 0.18 / 2.3-1.6 | 7.4 / 0.75 / 0.07 / 15.6-13.3 | 10.3 / 0.96 / 0.17 / 4.9-4.5 | 10.2 / 1.00 / 0.11 / 6.2-6.0 |
| V83B w1 g0_80800k | 11.1 / 1.00 / 0.28 / 8.6-6.0 | 8.9 / 0.92 / 0.27 / 1.9-1.0 | 8.2 / 0.75 / 0.27 / 11.8-10.7 | 9.6 / 0.96 / 0.24 / 3.8-3.1 | 9.8 / 1.00 / 0.08 / 4.2-4.6 |
| V83B final g0_82926k | 11.1 / 1.00 / 0.29 / 9.2-6.6 | 8.9 / 0.83 / 0.26 / 1.9-1.2 | 7.5 / 0.50 / 0.27 / 12.1-11.4 | 9.6 / 0.96 / 0.24 / 4.1-3.4 | 9.8 / 1.00 / 0.09 / 4.6-4.9 |
| V104 w1 g0_71200k | 21.5 / 0.92 / 0.18 / 3.6-2.4 | 13.4 / 0.67 / 0.22 / 1.3-1.3 | 3.1 / 0.08 / 0.21 / 10.1-7.5 | 14.9 / 0.71 / 0.27 / 3.2-2.7 | 19.3 / 0.88 / 0.34 / 4.1-4.1 |
| V104 final g0_73284k | 21.0 / 0.83 / 0.21 / 3.9-2.7 | 13.0 / 0.58 / 0.27 / 1.3-1.2 | 3.4 / 0.08 / 0.19 / 8.2-8.8 | 18.0 / 0.88 / 0.26 / 3.3-2.6 | 19.1 / 0.88 / 0.32 / 4.1-4.4 |
| V105 w1 g0_59155k | 21.9 / 0.92 / 0.14 / 5.3-3.8 | 13.7 / 0.58 / 0.27 / 2.6-2.1 | 6.6 / 0.08 / 0.20 / 10.3-9.7 | 15.2 / 0.67 / 0.27 / 3.6-3.7 | 17.5 / 0.88 / 0.36 / 4.5-4.7 |

## Events

- v83a 2026-12-15 13:37:55: start initial: continue the chosen parent gen 0 from g0_76034k
- v83a 2026-12-15 13:56:59: stop control hold_v83a_1215_1400: user 12-15 ~13:55: keep one of V83a/b and one of V104/105, replace the other two with real->sim imitation arms (imit_20261215); V83b kept (steadier lean 11.7-11.9, 89-94 % completed), V83a held (lean drifting back 10.9 -> 10.5) 
- v83b 2026-12-15 13:37:55: start initial: continue the chosen parent gen 0 from g0_75949k
- v83b 2026-12-15 17:38:10: stop control sprint_stop_v83b_1215: user 12-15 15:38: 'in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life' -> stopped at 17:38 for this run's FINAL; the pick continues alone as V108 (speedsters/sprint_20261215) 
- v104 2026-12-15 13:37:55: start initial: continue the chosen parent gen 0 from g0_66476k
- v104 2026-12-15 17:38:12: stop control sprint_stop_v104_1215: user 12-15 15:38: 'in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life' -> stopped at 17:38 for this run's FINAL; the pick continues alone as V108 (speedsters/sprint_20261215) 
- v105 2026-12-15 13:37:55: start initial: continue the chosen parent gen 0 from g0_58603k
- v105 2026-12-15 13:57:01: stop control hold_v105_1215_1400: user 12-15 ~13:55: as above; V104 kept, V105 held (30-43 % completed, 24 Pi target-step stops per 100 walks while learning JUMP_STOP) 
- 2026-12-15 17:44:42 v83b reward cfg: pitch target T 13.5 -> 13.75 (goal 14.6, IMU frame; trained lean 12.35)
