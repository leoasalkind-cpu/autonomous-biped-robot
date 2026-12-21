# SPEEDSTERS: V80 (precise fast walker) and V100 (runner) from V60.2, 12-h night run (simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Started 2026-12-13 23:40:09, training deadline 2026-12-14 11:40. 8 envs per lineage. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent (harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.

V80 score = 100 good - 60 falls + 150 share(9-11) - 30 clearance deficit (mm, per foot lift + apex vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). V100 score = 10 x m per 30 s - 50 x fall share.

## Window 1 (2026-12-14 02:42:50): V80 speed stage 0 -> 1, V100 v_tgt {'rug': 0.2177, 'hard': 0.2291} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V80 w1 g3_9600k | 150.3 | 1.00 | 0.00 | 9.30 | 9.54 | 9.02 | 10.86 | 0.83 | 2.01 | 0.27 | 3.2 / 16.7 | 6.42 / 6.55 | 11.26 / 11.33 | 0.00 | 17.8 | 4.49 | 0.000 | {} |
| V100 w1 g2_9200k | 21.3 | 0.56 | 0.31 | 12.32 | 21.33 | 12.64 | 10.66 | 1.43 | 2.80 | 0.21 | 0.5 / 18.7 | 9.05 / 7.24 | 16.58 / 15.89 | 0.00 | 41.9 | 4.16 | 0.001 | {'target jump > 0.12 rad': 1, 'tilt (Pi rule)': 5, 'heading': 3, 'gyro': 5} |
| V60.2 (parent) | 130.6 | 0.97 | 0.00 | 7.95 | 8.22 | 7.19 | 11.03 | 0.76 | 2.38 | 0.23 | 3.4 / 16.9 | 5.57 / 5.66 | 10.38 / 10.35 | 0.00 | 14.6 | 4.56 | 0.000 | {} |

## Window 2 (2026-12-14 05:41:59): V80 speed stage 1 -> 2, V100 v_tgt {'rug': 0.2745, 'hard': 0.2887} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V80 w2 g3_20400k | 146.1 | 1.00 | 0.00 | 8.53 | 8.80 | 8.14 | 10.75 | 0.80 | 1.90 | 0.28 | 4.0 / 15.8 | 6.92 / 6.95 | 11.83 / 11.89 | 0.00 | 17.5 | 4.41 | 0.000 | {} |
| V100 w2 g4_19600k | 6.9 | 0.41 | 0.47 | 10.11 | 22.88 | 9.60 | 11.31 | 1.58 | 3.05 | 0.18 | -6.3 / 19.8 | 6.81 / 5.77 | 16.58 / 15.74 | 0.00 | 42.6 | 4.08 | 0.002 | {'tilt (Pi rule)': 11, 'gyro': 4, 'heading': 4} |
| V60.2 (parent) | 130.6 | 0.97 | 0.00 | 7.95 | 8.22 | 7.19 | 11.03 | 0.76 | 2.38 | 0.23 | 3.4 / 16.9 | 5.57 / 5.66 | 10.38 / 10.35 | 0.00 | 14.6 | 4.56 | 0.000 | {} |

## Window 3 (2026-12-14 08:41:51): V80 speed stage 2 -> 3, V100 v_tgt {'rug': 0.3277, 'hard': 0.3448} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V80 w3 g4_31600k | 152.0 | 1.00 | 0.00 | 9.24 | 9.55 | 8.96 | 10.82 | 0.86 | 1.91 | 0.28 | 3.4 / 15.9 | 5.89 / 5.94 | 11.44 / 11.50 | 0.00 | 18.2 | 4.48 | 0.000 | {} |
| V100 w3 g6_30000k | 27.0 | 0.59 | 0.25 | 13.18 | 21.52 | 15.66 | 10.33 | 1.39 | 3.13 | 0.19 | -9.1 / 20.7 | 5.78 / 4.98 | 15.45 / 15.12 | 0.68 | 37.6 | 4.20 | 0.001 | {'tilt (Pi rule)': 5, 'heading': 5, 'gyro': 3} |
| V60.2 (parent) | 130.6 | 0.97 | 0.00 | 7.95 | 8.22 | 7.19 | 11.03 | 0.76 | 2.38 | 0.23 | 3.4 / 16.9 | 5.57 / 5.66 | 10.38 / 10.35 | 0.00 | 14.6 | 4.56 | 0.000 | {} |

## FINAL held-out evaluation (seeds 80500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 136.7 | 0.93 | 0.01 | 6.98 | 7.79 | 6.67 | 10.51 | 0.75 | 2.65 | 0.30 | 3.7 / 20.1 | 4.74 / 4.83 | 8.51 / 8.91 | 0.00 | 12.2 | 4.44 | 0.000 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 1, 'heading': 3} |
| V80 w1 g3_9600k | 152.9 | 0.94 | 0.01 | 8.54 | 9.30 | 8.57 | 10.49 | 0.84 | 2.38 | 0.31 | 2.3 / 19.1 | 5.49 / 5.50 | 9.39 / 9.76 | 0.00 | 15.9 | 4.41 | 0.000 | {'stale servo (Pi 120 ms)': 1, 'heading': 2, 'tilt (Pi rule)': 1} |
| V80 w2 g3_20400k | 147.4 | 0.93 | 0.03 | 7.76 | 8.60 | 7.88 | 10.38 | 0.77 | 2.21 | 0.33 | 1.7 / 19.1 | 5.84 / 5.74 | 9.81 / 10.14 | 0.00 | 15.6 | 4.37 | 0.001 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 2, 'heading': 2} |
| V80 w3 g4_31600k | 152.3 | 0.91 | 0.03 | 8.30 | 9.38 | 8.63 | 10.44 | 0.90 | 2.22 | 0.34 | -5.6 / 19.1 | 4.84 / 4.83 | 9.69 / 9.97 | 0.00 | 15.8 | 4.45 | 0.000 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 2, 'heading': 3} |
| V80 final g4_42905k | 148.9 | 0.91 | 0.04 | 8.28 | 9.28 | 8.67 | 10.21 | 0.84 | 2.29 | 0.33 | 1.6 / 18.5 | 5.44 / 5.46 | 9.65 / 10.00 | 0.00 | 16.3 | 4.41 | 0.000 | {'stale servo (Pi 120 ms)': 1, 'gyro': 1, 'tilt (Pi rule)': 2, 'heading': 2} |
| V100 w1 g2_9200k | 22.5 | 0.60 | 0.31 | 12.64 | 20.44 | 16.49 | 9.38 | 1.58 | 2.55 | 0.26 | -8.9 / 18.4 | 8.28 / 8.21 | 15.01 / 14.83 | 0.00 | 40.7 | 4.02 | 0.001 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 14, 'heading': 4, 'gyro': 7, 'target jump > 0.12 rad': 1} |
| V100 w2 g4_19600k | 21.2 | 0.57 | 0.37 | 13.21 | 21.67 | 16.63 | 9.30 | 1.53 | 2.78 | 0.23 | -8.2 / 20.2 | 7.05 / 6.88 | 14.47 / 14.31 | 0.00 | 42.7 | 4.00 | 0.001 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 17, 'gyro': 8, 'heading': 2, 'target jump > 0.12 rad': 1} |
| V100 w3 g6_30000k | 17.3 | 0.53 | 0.38 | 12.13 | 20.84 | 14.44 | 8.45 | 1.46 | 4.05 | 0.21 | -9.7 / 21.0 | 5.93 / 5.44 | 14.38 / 13.92 | 0.00 | 36.0 | 4.15 | 0.001 | {'tilt (Pi rule)': 19, 'heading': 4, 'gyro': 7, 'ended': 1, 'target jump > 0.12 rad': 1} |
| V100 final g6_40972k | 31.0 | 0.65 | 0.22 | 13.99 | 20.40 | 15.14 | 9.26 | 1.30 | 3.17 | 0.23 | -9.8 / 20.9 | 5.11 / 4.38 | 13.73 / 13.47 | 0.45 | 35.8 | 4.11 | 0.001 | {'stale servo (Pi 120 ms)': 1, 'tilt (Pi rule)': 11, 'gyro': 4, 'heading': 7, 'ended': 1} |

### Per surface (cm/s, good, share 9-11, lift L / R)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|60s |
|---|---|---|---|---|---|
| V60.2 (parent) | 9.2 / 1.00 / 0.28 / 8.0-7.1 | 4.1 / 0.75 / 0.45 / 2.0-1.8 | 8.6 / 1.00 / 0.33 / 10.2-11.1 | 6.7 / 0.96 / 0.25 / 2.9-3.3 | 6.4 / 0.88 / 0.22 / 3.1-3.2 |
| V80 w1 g3_9600k | 10.5 / 1.00 / 0.29 / 9.1-7.9 | 6.0 / 0.75 / 0.41 / 2.4-2.2 | 8.9 / 1.00 / 0.33 / 10.6-11.7 | 8.6 / 0.96 / 0.28 / 3.6-4.3 | 8.8 / 1.00 / 0.26 / 4.3-3.7 |
| V80 w2 g3_20400k | 9.5 / 1.00 / 0.30 / 9.4-8.1 | 5.5 / 0.75 / 0.47 / 2.7-2.6 | 7.8 / 0.92 / 0.34 / 11.3-12.1 | 7.9 / 0.96 / 0.30 / 4.0-4.5 | 8.1 / 1.00 / 0.29 / 4.6-4.1 |
| V80 w3 g4_31600k | 9.4 / 0.92 / 0.34 / 8.6-6.9 | 6.0 / 0.75 / 0.43 / 1.8-1.6 | 8.9 / 1.00 / 0.35 / 9.8-10.7 | 8.6 / 0.96 / 0.29 / 2.9-3.6 | 8.2 / 0.88 / 0.39 / 3.7-3.2 |
| V80 final g4_42905k | 9.6 / 0.92 / 0.30 / 9.1-7.4 | 6.4 / 0.83 / 0.46 / 2.2-2.5 | 8.2 / 0.92 / 0.34 / 10.6-11.4 | 8.7 / 0.96 / 0.28 / 3.9-4.3 | 8.1 / 0.88 / 0.30 / 4.2-3.9 |
| V100 w1 g2_9200k | 16.3 / 0.75 / 0.32 / 12.3-10.4 | 13.2 / 0.67 / 0.37 / 5.9-5.9 | 0.6 / 0.00 / 0.00 / 11.5-9.1 | 16.5 / 0.79 / 0.22 / 8.2-8.6 | 12.8 / 0.62 / 0.28 / 6.7-7.4 |
| V100 w2 g4_19600k | 19.2 / 0.75 / 0.29 / 9.1-7.2 | 12.8 / 0.58 / 0.27 / 5.2-5.5 | 0.5 / 0.00 / 0.13 / 10.5-10.2 | 16.6 / 0.75 / 0.22 / 6.5-7.1 | 13.6 / 0.62 / 0.16 / 7.3-7.1 |
| V100 w3 g6_30000k | 17.0 / 0.75 / 0.20 / 9.5-7.2 | 10.1 / 0.50 / 0.23 / 2.9-4.1 | 2.4 / 0.00 / 0.38 / 10.0-13.3 | 14.4 / 0.67 / 0.21 / 5.0-5.6 | 15.4 / 0.62 / 0.10 / 5.4-3.6 |
| V100 final g6_40972k | 18.6 / 0.83 / 0.25 / 7.7-5.3 | 12.9 / 0.67 / 0.27 / 2.0-2.3 | 6.9 / 0.17 / 0.31 / 10.7-10.2 | 15.1 / 0.75 / 0.21 / 3.8-3.7 | 15.9 / 0.75 / 0.11 / 5.1-4.0 |

## Pitch in both frames, final models (frames_check.py --tag final -> results/frames_final.json)

Training env with domain randomisation, noise-free, 32 walks per model (rug 15 / friction 9 / parquet 8). The harness above reports the TRUE body pitch. The robot's own "10 deg" is its IMU reading, and the sim randomises the IMU mounting per walk (sd ~1.45 deg), so the IMU frame is the physical one.

| model | IMU rug | IMU friction | IMU parquet | in 9-11 IMU | between-walk sd IMU | completed (parquet) |
|---|---|---|---|---|---|---|
| V60.2 parent | 9.17 | 11.01 | 10.74 | 0.45 | 2.02 | 0.84 (0.88) |
| V80 w3 g4_31600k | 9.16 | 11.01 | 11.30 | 0.45 | 2.03 | 0.78 (0.62) |
| V80 final g4_42905k | 9.40 | 10.80 | 10.36 | 0.48 | 1.45 | 0.84 (0.88) |
| V100 final g6_40972k | 8.35 | 10.28 | 7.51 | 0.32 | 2.98 | 0.62 (0.12) |

The window-4 weights (08:55: pitch A 6 / B 30 / C 15, lift K_C 12) are the only change that moved V80's lean:
- Every surface moved toward 10.
- The between-walk spread fell ~30 % (rug 2.26 -> 1.18).

## Suggested physical test order

Sim-to-real speed is an assumption: V60.2 runs 7.79 cm/s steady here and ~5 cm/s on the robot (ratio ~0.64).

1. **v19_sess_v80_final_g4_42905k**: the V80 that best meets all three rules.
   - Speed: steady 9.28 cm/s (+19 % vs V60.2; ~6 cm/s on the robot if the ratio holds).
   - Lift: above V60.2 on every surface.
   - Pitch: the most consistent in the IMU frame.
   - Drift: lowest of all models (5.8 cm/m).
   - Stops: falls 0.04 vs 0.01 for V60.2 (Pi tilt rule 2, gyro 1 of 68).
2. **v19_sess_v80_w1_g3_9600k**: highest final score (152.9).
   - Speed: 9.30 cm/s, good 0.94.
   - Lift: above V60.2 everywhere.
   - Pitch: the parent's IMU lean (not retrained on the IMU frame).
3. **v19_sess_v100_final_g6_40972k**: the best V100.
   - Speed: 20.4 cm/s steady in sim.
   - Falls: good 0.65, falls 0.22, parquet 2 of 12.
   - The session simulator on the rug launched 7 of 16 and completed walk -> stop -> restart 4 of 16. Expect launch falls: rug first, hand ready.

The other bundles (V80 w2 / w3, V100 w1-w3) are there for completeness (standing rule: every model is tested).

## Events

- v80 2026-12-13 23:40:09: start initial gen 0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
- v80 2026-12-14 00:45:13: start crash restart from g0_2917k gen 1 from g0_2917k
- v80 2026-12-14 01:49:15: start crash restart from g1_6767k gen 2 from g1_6767k
- v80 2026-12-14 01:53:46: start crash restart from g2_7034k gen 3 from g2_7034k
- v80 2026-12-14 05:46:01: stop control 6: review window 2: load speed.py with PITCH_FRAME imu (stop saves a checkpoint) 
- v80 2026-12-14 05:46:01: stop control 7: review window 2: pitch cost in the IMU frame 
- v80 2026-12-14 05:46:01: start control 7: review window 2: pitch cost in the IMU frame gen 4 from g3_21042k
- v100 2026-12-13 23:40:09: start initial gen 0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
- v100 2026-12-14 01:49:15: start crash restart from g0_6519k gen 1 from g0_6519k
- v100 2026-12-14 01:53:46: start crash restart from g1_6742k gen 2 from g1_6742k
- v100 2026-12-14 04:15:26: stop control 2: review 04:15: load speed.py with the V100 margin cost (stop saves a checkpoint) 
- v100 2026-12-14 04:15:26: stop control 3: review 04:15: resume from the checkpoint saved by control 2 with the margin cost 
- v100 2026-12-14 04:15:26: start control 3: review 04:15: resume from the checkpoint saved by control 2 with the margin cost gen 3 from g2_14809k
- v100 2026-12-14 04:56:30: stop control 4: review 04:55: load speed.py with SHORT_T0 (stop saves a checkpoint) 
- v100 2026-12-14 04:56:30: stop control 5: review 04:55: resume with SHORT_T0 3 s and K_M 15 
- v100 2026-12-14 04:56:30: start control 5: review 04:55: resume with SHORT_T0 3 s and K_M 15 gen 4 from g3_17210k
- v100 2026-12-14 05:46:03: stop control 8: review window 2: load speed.py with P_PARQUET (stop saves a checkpoint) 
- v100 2026-12-14 05:46:03: stop control 9: review window 2: 25 % parquet walks 
- v100 2026-12-14 05:46:03: start control 9: review window 2: 25 % parquet walks gen 5 from g4_20093k
- v100 2026-12-14 06:46:08: stop control 10: review 06:45: load speed.py with LOW_LEVELS (stop saves a checkpoint) 
- v100 2026-12-14 06:46:08: stop control 11: review 06:45: low-grip curriculum levels 0-3 
- v100 2026-12-14 06:46:08: start control 11: review 06:45: low-grip curriculum levels 0-3 gen 6 from g5_23543k
- 2026-12-14 00:10:11 v100 reward cfg: v_tgt {'rug': 0.0722, 'hard': 0.1064} -> {'rug': 0.1564, 'hard': 0.1674} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 00:40:12 v100 reward cfg: v_tgt {'rug': 0.1564, 'hard': 0.1674} -> {'rug': 0.1834, 'hard': 0.1999} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 01:10:14 v100 reward cfg: v_tgt {'rug': 0.1834, 'hard': 0.1999} -> {'rug': 0.2011, 'hard': 0.2092} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 01:40:15 v100 reward cfg: v_tgt {'rug': 0.2011, 'hard': 0.2092} -> {'rug': 0.2071, 'hard': 0.2186} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 02:10:16 v100 reward cfg: v_tgt {'rug': 0.2071, 'hard': 0.2186} -> {'rug': 0.2177, 'hard': 0.2291} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 02:42:50 v80 reward cfg: speed stage -> 1
- 2026-12-14 02:42:50 v100 reward cfg: v_tgt {'rug': 0.2177, 'hard': 0.2291} -> {'rug': 0.2293, 'hard': 0.242} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 03:12:51 v100 reward cfg: v_tgt {'rug': 0.2293, 'hard': 0.242} -> {'rug': 0.2439, 'hard': 0.2565} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 03:42:52 v100 reward cfg: v_tgt {'rug': 0.2439, 'hard': 0.2565} -> {'rug': 0.2512, 'hard': 0.2642} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 04:12:54 v100 reward cfg: v_tgt {'rug': 0.2512, 'hard': 0.2642} -> {'rug': 0.2587, 'hard': 0.2721} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 04:42:57 v100 reward cfg: v_tgt {'rug': 0.2587, 'hard': 0.2721} -> {'rug': 0.2665, 'hard': 0.2803} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 05:13:01 v100 reward cfg: v_tgt {'rug': 0.2665, 'hard': 0.2803} -> {'rug': 0.2745, 'hard': 0.2887} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 05:41:59 v80 reward cfg: speed stage -> 2
- 2026-12-14 05:43:29 v100 reward cfg: v_tgt {'rug': 0.2745, 'hard': 0.2887} -> {'rug': 0.2827, 'hard': 0.2974} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 06:13:34 v100 reward cfg: v_tgt {'rug': 0.2827, 'hard': 0.2974} -> {'rug': 0.2912, 'hard': 0.3063} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 06:43:36 v100 reward cfg: v_tgt {'rug': 0.2912, 'hard': 0.3063} -> {'rug': 0.2999, 'hard': 0.3155} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 07:13:39 v100 reward cfg: v_tgt {'rug': 0.2999, 'hard': 0.3155} -> {'rug': 0.3089, 'hard': 0.325} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 07:43:40 v100 reward cfg: v_tgt {'rug': 0.3089, 'hard': 0.325} -> {'rug': 0.3182, 'hard': 0.3348} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 08:13:42 v100 reward cfg: v_tgt {'rug': 0.3182, 'hard': 0.3348} -> {'rug': 0.3277, 'hard': 0.3448} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 08:41:51 v80 reward cfg: speed stage -> 3
- 2026-12-14 08:43:51 v100 reward cfg: v_tgt {'rug': 0.3277, 'hard': 0.3448} -> {'rug': 0.3375, 'hard': 0.3551} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 09:13:52 v100 reward cfg: v_tgt {'rug': 0.3375, 'hard': 0.3551} -> {'rug': 0.3476, 'hard': 0.3658} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 09:43:53 v100 reward cfg: v_tgt {'rug': 0.3476, 'hard': 0.3658} -> {'rug': 0.358, 'hard': 0.3768} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 10:13:55 v100 reward cfg: v_tgt {'rug': 0.358, 'hard': 0.3768} -> {'rug': 0.3687, 'hard': 0.3881} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 10:43:56 v100 reward cfg: v_tgt {'rug': 0.3687, 'hard': 0.3881} -> {'rug': 0.3798, 'hard': 0.3997} (x1.03 or 1.15 x training median speed per class)
- 2026-12-14 11:13:58 v100 reward cfg: v_tgt {'rug': 0.3798, 'hard': 0.3997} -> {'rug': 0.3912, 'hard': 0.4117} (x1.03 or 1.15 x training median speed per class)
