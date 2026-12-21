# SPEEDSTERS REAL -> SIM IMITATION: V106 (from V101 w1, simulated wire faded) and V107 (from V102 final): copy the held V101 w1 rug walk (joints, commands, IMU pitch 11.7), simulation only

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Started 2026-12-15 13:57:10, training deadline 2026-12-15 21:52. 6 envs per lineage. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent (harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.

Precise score = 100 good - 60 falls + 150 share(within 1 deg of the target: V83 / V82 14.6) - 30 clearance deficit (mm vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). Runner score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m + 150 share(within 1 deg of the target: V104 / V102 8.0, V105 / V103 6.8). Both - 20 x |mean pitch - target| - 20 x in-walk pitch sd. Pitch targets in training are in the IMU frame (robot-equivalent + random mount bias); the harness reports true pitch (~0.35 deg lower). Window seeds 83100000+, final seeds 83500000+ (new).

## Window 1 (2026-12-15 16:15:55): pitch targets {'v106': 11.0, 'v107': 10.5}, runner speed floors {'v106': {'rug': 0.06, 'hard': 0.06}, 'v107': {'rug': 0.06, 'hard': 0.06}} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V106 w1 g0_52400k | 62.1 | 0.62 | 0.16 | 14.28 | 20.22 | 14.63 | 10.09 | 1.30 | 2.36 | 0.26 | -10.0 / 18.6 | 5.41 / 5.54 | 12.84 / 13.00 | 0.90 | 35.2 | 4.25 | 0.002 | {'tilt (Pi rule)': 4, 'heading': 3, 'gyro': 1, 'stale servo (Pi 120 ms)': 1, 'ended': 2, 'target jump > 0.12 rad': 1} |
| V107 w1 g0_70000k | 42.9 | 0.59 | 0.28 | 13.91 | 20.30 | 13.36 | 9.56 | 1.28 | 2.12 | 0.24 | -9.6 / 17.9 | 4.88 / 4.33 | 12.97 / 12.69 | 2.64 | 35.1 | 4.29 | 0.001 | {'gyro': 5, 'target jump > 0.12 rad': 1, 'tilt (Pi rule)': 4, 'heading': 1, 'stale servo (Pi 120 ms)': 1, 'ended': 1} |
| V60.2 (parent) | 105.2 | 0.97 | 0.00 | 7.84 | 8.19 | 7.11 | 10.67 | 0.73 | 2.32 | 0.24 | 3.7 / 17.5 | 5.67 / 6.18 | 10.22 / 10.03 | 0.00 | 14.7 | 4.53 | 0.000 | {'stale servo (Pi 120 ms)': 1} |
| V101 w1 g0_48800k (ref) | 47.3 | 0.59 | 0.28 | 14.23 | 21.42 | 14.06 | 9.87 | 1.41 | 2.85 | 0.22 | 1.0 / 21.1 | 5.00 / 5.47 | 13.17 / 13.33 | 1.38 | 37.6 | 4.22 | 0.001 | {'tilt (Pi rule)': 7, 'gyro': 2, 'heading': 3, 'stale servo (Pi 120 ms)': 1} |
| V102 final g0_66476k (ref) | 36.4 | 0.69 | 0.22 | 14.65 | 20.36 | 15.06 | 9.04 | 1.29 | 2.53 | 0.20 | -9.6 / 20.6 | 5.44 / 4.60 | 13.06 / 12.79 | 1.81 | 37.0 | 4.10 | 0.001 | {'tilt (Pi rule)': 4, 'gyro': 3, 'ended': 1, 'target jump > 0.12 rad': 1, 'heading': 1} |

## Window 2 (2026-12-15 18:22:26): pitch targets {'v106': 11.7, 'v107': 11.0}, runner speed floors {'v106': {'rug': 0.06, 'hard': 0.06}, 'v107': {'rug': 0.06, 'hard': 0.06}} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V106 w2 g0_54979k | 94.3 | 0.66 | 0.19 | 13.60 | 19.67 | 14.40 | 11.05 | 1.24 | 1.88 | 0.31 | 4.0 / 20.7 | 5.40 / 5.80 | 12.16 / 12.66 | 0.65 | 33.1 | 4.30 | 0.001 | {'tilt (Pi rule)': 5, 'heading': 4, 'target jump > 0.12 rad': 1, 'gyro': 1} |
| V107 w2 g0_72696k | 64.7 | 0.66 | 0.09 | 14.48 | 20.03 | 16.07 | 9.85 | 1.24 | 1.95 | 0.24 | 2.4 / 20.9 | 4.26 / 3.93 | 12.74 / 12.43 | 3.66 | 37.0 | 4.23 | 0.001 | {'tilt (Pi rule)': 3, 'target jump > 0.12 rad': 2, 'heading': 4, 'ended': 1, 'stale servo (Pi 120 ms)': 1} |
| V60.2 (parent) | 105.2 | 0.97 | 0.00 | 7.84 | 8.19 | 7.11 | 10.67 | 0.73 | 2.32 | 0.24 | 3.7 / 17.5 | 5.67 / 6.18 | 10.22 / 10.03 | 0.00 | 14.7 | 4.53 | 0.000 | {'stale servo (Pi 120 ms)': 1} |
| V101 w1 g0_48800k (ref) | 47.3 | 0.59 | 0.28 | 14.23 | 21.42 | 14.06 | 9.87 | 1.41 | 2.85 | 0.22 | 1.0 / 21.1 | 5.00 / 5.47 | 13.17 / 13.33 | 1.38 | 37.6 | 4.22 | 0.001 | {'tilt (Pi rule)': 7, 'gyro': 2, 'heading': 3, 'stale servo (Pi 120 ms)': 1} |
| V102 final g0_66476k (ref) | 36.4 | 0.69 | 0.22 | 14.65 | 20.36 | 15.06 | 9.04 | 1.29 | 2.53 | 0.20 | -9.6 / 20.6 | 5.44 / 4.60 | 13.06 / 12.79 | 1.81 | 37.0 | 4.10 | 0.001 | {'tilt (Pi rule)': 4, 'gyro': 3, 'ended': 1, 'target jump > 0.12 rad': 1, 'heading': 1} |

## FINAL held-out evaluation (seeds 83500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 87.7 | 0.87 | 0.04 | 6.75 | 7.64 | 5.77 | 10.55 | 0.79 | 2.97 | 0.20 | -9.2 / 18.4 | 4.13 / 4.34 | 8.92 / 8.80 | 0.00 | 10.8 | 4.62 | 0.000 | {'tilt (Pi rule)': 2, 'heading': 3, 'gyro': 1} |
| V101 w1 g0_48800k (ref) | 39.1 | 0.60 | 0.28 | 13.53 | 21.24 | 12.68 | 9.60 | 1.42 | 2.78 | 0.22 | -9.5 / 19.9 | 3.38 / 2.96 | 12.54 / 12.43 | 2.13 | 35.5 | 4.07 | 0.001 | {'tilt (Pi rule)': 14, 'heading': 5, 'gyro': 5, 'target jump > 0.12 rad': 1, 'ended': 2} |
| V102 final g0_66476k (ref) | 33.5 | 0.69 | 0.22 | 14.86 | 20.58 | 13.87 | 8.75 | 1.25 | 3.66 | 0.21 | -10.1 / 19.9 | 3.11 / 2.96 | 11.95 / 12.19 | 2.40 | 35.4 | 3.93 | 0.001 | {'tilt (Pi rule)': 9, 'heading': 3, 'gyro': 6, 'target jump > 0.12 rad': 2, 'ended': 1} |
| V106 w1 g0_52400k | 72.8 | 0.65 | 0.24 | 13.45 | 20.41 | 13.25 | 10.24 | 1.22 | 3.06 | 0.30 | -10.3 / 18.1 | 2.97 / 2.77 | 11.81 / 11.94 | 2.74 | 32.5 | 4.18 | 0.001 | {'tilt (Pi rule)': 12, 'gyro': 4, 'heading': 7, 'target jump > 0.12 rad': 1} |
| V106 w2 g0_54979k | 71.9 | 0.60 | 0.28 | 12.59 | 19.65 | 11.46 | 10.87 | 1.37 | 2.26 | 0.28 | -10.5 / 19.5 | 2.98 / 3.35 | 11.14 / 11.46 | 2.13 | 30.8 | 4.35 | 0.001 | {'gyro': 7, 'tilt (Pi rule)': 12, 'target jump > 0.12 rad': 2, 'heading': 4, 'ended': 2} |
| V107 w1 g0_70000k | 60.2 | 0.72 | 0.19 | 15.35 | 20.29 | 13.62 | 9.54 | 1.22 | 2.89 | 0.25 | -10.5 / 18.1 | 3.04 / 3.05 | 12.10 / 12.19 | 2.38 | 34.7 | 4.13 | 0.001 | {'tilt (Pi rule)': 7, 'gyro': 6, 'heading': 3, 'ended': 3} |
| V107 w2 g0_72696k | 57.7 | 0.65 | 0.25 | 13.77 | 20.07 | 12.94 | 9.83 | 1.17 | 2.08 | 0.26 | 0.5 / 18.4 | 2.97 / 3.21 | 12.09 / 12.22 | 2.28 | 36.6 | 3.94 | 0.001 | {'gyro': 8, 'tilt (Pi rule)': 9, 'heading': 2, 'target jump > 0.12 rad': 3, 'ended': 2} |

### Per surface (cm/s, good, share 9-11, lift L / R)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|60s |
|---|---|---|---|---|---|
| V60.2 (parent) | 9.4 / 1.00 / 0.05 / 6.9-7.0 | 5.4 / 0.75 / 0.28 / 1.5-1.1 | 7.4 / 0.92 / 0.28 / 12.5-13.1 | 5.8 / 0.83 / 0.22 / 2.6-2.8 | 6.9 / 0.88 / 0.15 / 1.5-1.9 |
| V101 w1 g0_48800k (ref) | 19.4 / 0.83 / 0.23 / 5.6-5.4 | 14.8 / 0.67 / 0.17 / 2.0-1.7 | 5.1 / 0.17 / 0.20 / 10.5-9.3 | 12.7 / 0.58 / 0.25 / 2.3-1.8 | 18.0 / 0.88 / 0.22 / 2.1-1.6 |
| V102 final g0_66476k (ref) | 20.7 / 0.92 / 0.22 / 4.9-4.6 | 17.1 / 0.83 / 0.09 / 1.9-1.9 | 7.2 / 0.25 / 0.27 / 9.2-8.9 | 13.9 / 0.67 / 0.23 / 2.3-2.1 | 17.2 / 0.88 / 0.27 / 1.5-1.5 |
| V106 w1 g0_52400k | 19.1 / 0.83 / 0.25 / 6.2-6.0 | 14.8 / 0.75 / 0.32 / 1.7-1.3 | 4.5 / 0.17 / 0.31 / 10.6-11.6 | 13.2 / 0.67 / 0.28 / 1.9-1.6 | 17.1 / 0.88 / 0.39 / 1.2-0.8 |
| V106 w2 g0_54979k | 19.1 / 0.83 / 0.25 / 5.7-6.0 | 14.4 / 0.75 / 0.38 / 1.0-0.9 | 4.4 / 0.17 / 0.22 / 10.6-11.0 | 11.5 / 0.58 / 0.22 / 2.4-3.5 | 15.8 / 0.75 / 0.39 / 0.8-0.6 |
| V107 w1 g0_70000k | 22.0 / 0.92 / 0.25 / 4.0-3.7 | 16.4 / 0.83 / 0.19 / 1.4-1.2 | 11.0 / 0.50 / 0.28 / 9.3-8.7 | 13.6 / 0.67 / 0.23 / 2.0-2.6 | 15.5 / 0.75 / 0.38 / 1.1-1.1 |
| V107 w2 g0_72696k | 19.6 / 0.83 / 0.25 / 3.7-3.7 | 13.7 / 0.67 / 0.20 / 1.7-1.6 | 8.5 / 0.33 / 0.25 / 8.3-8.5 | 12.9 / 0.67 / 0.24 / 2.4-3.2 | 15.5 / 0.75 / 0.42 / 1.4-1.3 |

## Events

- v106 2026-12-15 13:57:10: start initial: continue the chosen parent gen 0 from g0_48800k
- v106 2026-12-15 17:38:32: stop control sprint_stop_v106_1215: user 12-15 15:38: 'in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life' -> stopped at 17:38 for this run's FINAL; the pick continues alone as V108 (speedsters/sprint_20261215) 
- v107 2026-12-15 13:57:10: start initial: continue the chosen parent gen 0 from g0_66476k
- v107 2026-12-15 17:38:34: stop control sprint_stop_v107_1215: user 12-15 15:38: 'in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life' -> stopped at 17:38 for this run's FINAL; the pick continues alone as V108 (speedsters/sprint_20261215) 
- 2026-12-15 14:17:12 v106 reward cfg: pitch target T_R 9.5 -> 9.75 (goal 11.7, IMU frame; trained lean 9.37)
- 2026-12-15 14:17:12 v107 reward cfg: pitch target T_R 9.5 -> 9.75 (goal 11.7, IMU frame; trained lean 8.66)
- 2026-12-15 14:27:12 v106 reward cfg: simulated wire ASSIST_N 2.0 -> 1.75 N
- 2026-12-15 14:37:13 v106 reward cfg: pitch target T_R 9.75 -> 10.0 (goal 11.7, IMU frame; trained lean 8.99)
- 2026-12-15 14:37:13 v107 reward cfg: pitch target T_R 9.75 -> 10.0 (goal 11.7, IMU frame; trained lean 8.95)
- 2026-12-15 14:57:14 v106 reward cfg: pitch target T_R 10.0 -> 10.25 (goal 11.7, IMU frame; trained lean 9.24)
- 2026-12-15 14:57:14 v106 reward cfg: simulated wire ASSIST_N 1.75 -> 1.5 N
- 2026-12-15 15:17:15 v106 reward cfg: pitch target T_R 10.25 -> 10.5 (goal 11.7, IMU frame; trained lean 9.38)
- 2026-12-15 15:17:15 v107 reward cfg: pitch target T_R 10.0 -> 10.25 (goal 11.7, IMU frame; trained lean 8.85)
- 2026-12-15 15:27:15 v106 reward cfg: simulated wire ASSIST_N 1.5 -> 1.25 N
- 2026-12-15 15:37:16 v106 reward cfg: pitch target T_R 10.5 -> 10.75 (goal 11.7, IMU frame; trained lean 9.69)
- 2026-12-15 15:37:16 v107 reward cfg: pitch target T_R 10.25 -> 10.5 (goal 11.7, IMU frame; trained lean 9.00)
- 2026-12-15 15:57:17 v106 reward cfg: pitch target T_R 10.75 -> 11.0 (goal 11.7, IMU frame; trained lean 10.07)
- 2026-12-15 15:57:17 v106 reward cfg: simulated wire ASSIST_N 1.25 -> 1.0 N
- 2026-12-15 16:17:26 v106 reward cfg: pitch target T_R 11.0 -> 11.25 (goal 11.7, IMU frame; trained lean 10.01)
- 2026-12-15 16:17:26 v107 reward cfg: pitch target T_R 10.5 -> 10.75 (goal 11.7, IMU frame; trained lean 9.31)
- 2026-12-15 16:27:26 v106 reward cfg: simulated wire ASSIST_N 1.0 -> 0.75 N
- 2026-12-15 16:37:27 v106 reward cfg: pitch target T_R 11.25 -> 11.5 (goal 11.7, IMU frame; trained lean 10.04)
- 2026-12-15 16:57:28 v107 reward cfg: pitch target T_R 10.75 -> 11.0 (goal 11.7, IMU frame; trained lean 9.80)
- 2026-12-15 16:57:28 v106 reward cfg: simulated wire ASSIST_N 0.75 -> 0.5 N
- 2026-12-15 17:17:29 v106 reward cfg: pitch target T_R 11.5 -> 11.7 (goal 11.7, IMU frame; trained lean 10.33)
- 2026-12-15 17:27:29 v106 reward cfg: simulated wire ASSIST_N 0.5 -> 0.25 N
- 2026-12-15 17:57:34 v106 reward cfg: simulated wire ASSIST_N 0.25 -> 0.0 N
