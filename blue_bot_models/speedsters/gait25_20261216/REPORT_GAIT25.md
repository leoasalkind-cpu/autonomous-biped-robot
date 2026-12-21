# SPEEDSTERS GAIT25: V107 w1 / w2 taught a new gait for 25 cm/s on the robot (longer steps: V109S / V110S; running: V109R / V110R), simulation only

Started 2026-12-15 23:47:17, training deadline 2026-12-16 08:47. 3 envs per arm. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Score = 100 good - 60 falls + 2 x steady cm/s - drift cm/m (nominal walks only). '~robot' = rug steady x 0.75 (the only measured ratio, V60.2). Back push = rug walks with a 0.10 m/s backward push at 10 s (the harness push test). Launch pitch max = robot-equivalent pitch in the first 3 s.

Goal: 25 cm/s on the robot = ~33 cm/s sim rug steady. Parents: ~20 cm/s sim steady, ~36 mm harness steps at ~4 steps/s, flight share 0.001.

## Window 1 (2026-12-16 02:51:46): v_tgt {'v109s': {'rug': 0.2097, 'hard': 0.2355}, 'v109r': {'rug': 0.2073, 'hard': 0.2342}, 'v110s': {'rug': 0.2116, 'hard': 0.2313}, 'v110r': {'rug': 0.2191, 'hard': 0.2362}}, stride targets S_T {'v109s': 0.0994, 'v110s': 0.1006}

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V109S w1 g0_75200k | 65.2 | 0.56 | 0.28 | 0.22 / 0.03 | 19.5 | 18.5 | 13.9 | 34.8 | 4.14 | 0.002 | 14.2 | 0.19 | 0.62 / 0.38 | 10.6 | 1.25 | 13.2 | {'tilt (Pi rule)': 6, 'gyro': 3, 'heading': 3, 'ended': 2} |
| V109R w1 g1_74800k | 84.4 | 0.69 | 0.19 | 0.16 / 0.03 | 20.1 | 19.5 | 14.6 | 35.6 | 4.15 | 0.002 | 14.2 | 0.12 | 0.50 / 0.38 | 10.0 | 1.28 | 13.3 | {'gyro': 5, 'tilt (Pi rule)': 1, 'target jump > 0.12 rad': 1, 'heading': 2, 'ended': 1} |
| V110S w1 g0_77600k | 76.8 | 0.62 | 0.22 | 0.12 / 0.09 | 20.5 | 19.7 | 14.8 | 37.5 | 4.16 | 0.002 | 14.0 | 0.25 | 0.62 / 0.25 | 10.0 | 1.22 | 13.6 | {'tilt (Pi rule)': 5, 'target jump > 0.12 rad': 1, 'heading': 4, 'gyro': 2} |
| V110R w1 g1_77600k | 75.9 | 0.59 | 0.25 | 0.22 / 0.03 | 20.7 | 19.5 | 14.6 | 37.9 | 3.89 | 0.001 | 14.3 | 0.25 | 0.62 / 0.38 | 10.2 | 1.27 | 9.9 | {'tilt (Pi rule)': 5, 'gyro': 3, 'ended': 1, 'target jump > 0.12 rad': 2, 'heading': 2} |
| V60.2 (parent) | 90.3 | 0.88 | 0.09 | 0.03 / 0.06 | 8.3 | 7.2 | 5.4 | 14.8 | 4.29 | 0.000 | 11.5 | 0.03 | 0.88 / 0.12 | 10.2 | 0.81 | 8.2 | {'tilt (Pi rule)': 3, 'ended': 1} |
| V107 w1 g0_70000k (ref) | 92.5 | 0.72 | 0.12 | 0.03 / 0.09 | 20.4 | 19.3 | 14.5 | 38.3 | 4.00 | 0.002 | 13.5 | 0.12 | 0.62 / 0.25 | 9.3 | 1.29 | 12.7 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 2, 'heading': 3} |
| V107 w2 g0_72696k (ref) | 77.8 | 0.62 | 0.22 | 0.12 / 0.09 | 20.1 | 19.2 | 14.4 | 38.3 | 4.07 | 0.001 | 13.5 | 0.22 | 0.75 / 0.12 | 9.6 | 1.21 | 11.8 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1, 'heading': 3, 'gyro': 3, 'ended': 1} |

Training (last ~150k steps): v109s: {'completed': 0.5, 'v_ss_rug': 0.1839, 'v_ss_hard': 0.2072, 'adv_mm': 88.5308, 'run_share': 0.0, 'bounce': 0.1178, 'flight_share': 0.0005, 'pitch_mean_imu': 10.3117, 'pitch_start_max': 14.1373}; v109r: {'completed': 0.56, 'v_ss_rug': 0.1937, 'v_ss_hard': 0.2142, 'adv_mm': 92.9432, 'run_share': 0.0, 'bounce': 0.1311, 'flight_share': 0.0004, 'pitch_mean_imu': 9.8939, 'pitch_start_max': 14.7339}; v110s: {'completed': 0.5, 'v_ss_rug': 0.1955, 'v_ss_hard': 0.2183, 'adv_mm': 95.1547, 'run_share': 0.0, 'bounce': 0.1235, 'flight_share': 0.0003, 'pitch_mean_imu': 10.0132, 'pitch_start_max': 13.5062}; v110r: {'completed': 0.55, 'v_ss_rug': 0.1921, 'v_ss_hard': 0.2194, 'adv_mm': 94.055, 'run_share': 0.0, 'bounce': 0.1234, 'flight_share': 0.0007, 'pitch_mean_imu': 10.2707, 'pitch_start_max': 14.2931}

## Window 2 (2026-12-16 05:49:44): v_tgt {'v109s': {'rug': 0.2132, 'hard': 0.2355}, 'v109r': {'rug': 0.2168, 'hard': 0.2342}, 'v110s': {'rug': 0.2209, 'hard': 0.2353}, 'v110r': {'rug': 0.2401, 'hard': 0.2423}}, stride targets S_T {'v109s': 0.1005, 'v110s': 0.1009}

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V109S w2 g1_80000k | 77.8 | 0.62 | 0.28 | 0.19 / 0.06 | 20.7 | 19.7 | 14.8 | 37.0 | 4.10 | 0.001 | 14.1 | 0.22 | 0.50 / 0.50 | 10.1 | 1.15 | 9.2 | {'tilt (Pi rule)': 5, 'gyro': 4, 'heading': 1, 'ended': 1, 'target jump > 0.12 rad': 1} |
| V109R w2 g2_79600k | 69.9 | 0.53 | 0.19 | 0.16 / 0.03 | 20.0 | 19.2 | 14.4 | 33.2 | 4.23 | 0.001 | 12.4 | 0.19 | 0.50 / 0.50 | 10.1 | 1.27 | 12.1 | {'gyro': 4, 'tilt (Pi rule)': 2, 'ended': 4, 'heading': 3, 'target jump > 0.12 rad': 2} |
| V110S w2 g1_82800k | 61.0 | 0.56 | 0.38 | 0.31 / 0.06 | 21.0 | 20.0 | 15.0 | 37.8 | 4.07 | 0.001 | 13.8 | 0.28 | 0.50 / 0.50 | 10.1 | 1.28 | 14.6 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1, 'gyro': 8, 'ended': 1} |
| V110R w2 g2_82400k | 68.9 | 0.53 | 0.25 | 0.22 / 0.03 | 21.4 | 21.1 | 15.8 | 38.6 | 4.05 | 0.001 | 14.1 | 0.28 | 0.50 / 0.50 | 10.6 | 1.23 | 12.1 | {'gyro': 5, 'tilt (Pi rule)': 3, 'heading': 4, 'target jump > 0.12 rad': 3} |
| V60.2 (parent) | 90.3 | 0.88 | 0.09 | 0.03 / 0.06 | 8.3 | 7.2 | 5.4 | 14.8 | 4.29 | 0.000 | 11.5 | 0.03 | 0.88 / 0.12 | 10.2 | 0.81 | 8.2 | {'tilt (Pi rule)': 3, 'ended': 1} |
| V107 w1 g0_70000k (ref) | 92.5 | 0.72 | 0.12 | 0.03 / 0.09 | 20.4 | 19.3 | 14.5 | 38.3 | 4.00 | 0.002 | 13.5 | 0.12 | 0.62 / 0.25 | 9.3 | 1.29 | 12.7 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 2, 'heading': 3} |
| V107 w2 g0_72696k (ref) | 77.8 | 0.62 | 0.22 | 0.12 / 0.09 | 20.1 | 19.2 | 14.4 | 38.3 | 4.07 | 0.001 | 13.5 | 0.22 | 0.75 / 0.12 | 9.6 | 1.21 | 11.8 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1, 'heading': 3, 'gyro': 3, 'ended': 1} |

Training (last ~150k steps): v109s: {'completed': 0.58, 'v_ss_rug': 0.203, 'v_ss_hard': 0.2206, 'adv_mm': 95.0895, 'run_share': 0.0, 'bounce': 0.1283, 'flight_share': 0.0005, 'pitch_mean_imu': 10.2783, 'pitch_start_max': 13.6633}; v109r: {'completed': 0.52, 'v_ss_rug': 0.1931, 'v_ss_hard': 0.212, 'adv_mm': 93.6211, 'run_share': 0.0, 'bounce': 0.1308, 'flight_share': 0.0003, 'pitch_mean_imu': 10.3823, 'pitch_start_max': 13.1671}; v110s: {'completed': 0.51, 'v_ss_rug': 0.2039, 'v_ss_hard': 0.2178, 'adv_mm': 94.9419, 'run_share': 0.0, 'bounce': 0.1339, 'flight_share': 0.0005, 'pitch_mean_imu': 10.1399, 'pitch_start_max': 13.6234}; v110r: {'completed': 0.44, 'v_ss_rug': 0.2193, 'v_ss_hard': 0.2293, 'adv_mm': 99.1605, 'run_share': 0.0, 'bounce': 0.1387, 'flight_share': 0.0003, 'pitch_mean_imu': 10.5304, 'pitch_start_max': 14.0558}

## FINAL held-out evaluation (seeds 85500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s; + rug x 12 with a backward push)

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 88.2 | 0.87 | 0.04 | 0.01 / 0.03 | 7.5 | 7.1 | 5.3 | 10.8 | 4.66 | 0.000 | 12.7 | 0.03 | 0.92 / 0.00 | 11.0 | 0.81 | 10.9 | {'heading': 3, 'tilt (Pi rule)': 3, 'stale servo (Pi 120 ms)': 1} |
| V107 w1 g0_70000k (ref) | 70.7 | 0.56 | 0.28 | 0.19 / 0.09 | 19.8 | 19.1 | 14.3 | 33.6 | 4.16 | 0.001 | 14.7 | 0.19 | 0.50 / 0.42 | 10.2 | 1.26 | 8.0 | {'tilt (Pi rule)': 12, 'gyro': 7, 'heading': 7, 'ended': 2, 'target jump > 0.12 rad': 1, 'stale servo (Pi 120 ms)': 1} |
| V107 w2 g0_72696k (ref) | 74.7 | 0.59 | 0.25 | 0.21 / 0.04 | 19.7 | 18.7 | 14.0 | 35.1 | 4.05 | 0.001 | 14.8 | 0.21 | 0.67 / 0.25 | 10.3 | 1.24 | 8.5 | {'tilt (Pi rule)': 8, 'gyro': 9, 'heading': 6, 'ended': 3, 'target jump > 0.12 rad': 1, 'stale servo (Pi 120 ms)': 1} |
| V109S w1 g0_75200k | 62.5 | 0.53 | 0.31 | 0.29 / 0.01 | 18.6 | 17.5 | 13.1 | 32.7 | 4.07 | 0.001 | 15.7 | 0.26 | 0.50 / 0.17 | 11.2 | 1.17 | 9.2 | {'gyro': 9, 'tilt (Pi rule)': 12, 'heading': 8, 'ended': 2, 'target jump > 0.12 rad': 1} |
| V109S w2 g1_80000k | 69.2 | 0.53 | 0.28 | 0.26 / 0.01 | 19.9 | 19.1 | 14.3 | 33.5 | 4.17 | 0.001 | 15.0 | 0.29 | 0.75 / 0.25 | 10.8 | 1.07 | 6.8 | {'tilt (Pi rule)': 9, 'gyro': 10, 'heading': 10, 'ended': 2, 'stale servo (Pi 120 ms)': 1} |
| V109S final g2_85509k | 56.1 | 0.44 | 0.28 | 0.19 / 0.04 | 19.4 | 18.9 | 14.1 | 30.8 | 4.30 | 0.001 | 13.8 | 0.22 | 0.67 / 0.17 | 11.1 | 1.26 | 10.0 | {'tilt (Pi rule)': 9, 'heading': 6, 'gyro': 10, 'target jump > 0.12 rad': 12, 'stale servo (Pi 120 ms)': 1} |
| V109R w1 g1_74800k | 74.1 | 0.60 | 0.28 | 0.25 / 0.03 | 19.8 | 19.1 | 14.3 | 32.9 | 4.22 | 0.002 | 15.5 | 0.28 | 0.67 / 0.25 | 10.7 | 1.14 | 8.9 | {'tilt (Pi rule)': 12, 'heading': 5, 'gyro': 7, 'stale servo (Pi 120 ms)': 1, 'ended': 2} |
| V109R w2 g2_79600k | 71.2 | 0.59 | 0.31 | 0.26 / 0.01 | 19.2 | 18.3 | 13.7 | 29.6 | 4.21 | 0.001 | 13.9 | 0.21 | 0.75 / 0.17 | 10.7 | 1.18 | 7.5 | {'gyro': 14, 'tilt (Pi rule)': 7, 'ended': 2, 'heading': 3, 'target jump > 0.12 rad': 1, 'stale servo (Pi 120 ms)': 1} |
| V109R final g3_79904k | 59.9 | 0.53 | 0.37 | 0.35 / 0.01 | 19.0 | 17.6 | 13.2 | 27.7 | 4.39 | 0.001 | 14.8 | 0.29 | 0.67 / 0.25 | 10.5 | 1.16 | 9.0 | {'gyro': 16, 'tilt (Pi rule)': 9, 'heading': 4, 'ended': 1, 'target jump > 0.12 rad': 1, 'stale servo (Pi 120 ms)': 1} |
| V110S w1 g0_77600k | 67.0 | 0.53 | 0.31 | 0.21 / 0.09 | 20.4 | 19.6 | 14.7 | 34.1 | 4.10 | 0.001 | 14.7 | 0.25 | 0.75 / 0.17 | 10.5 | 1.44 | 8.1 | {'tilt (Pi rule)': 14, 'ended': 3, 'heading': 7, 'gyro': 7, 'stale servo (Pi 120 ms)': 1} |
| V110S w2 g1_82800k | 64.2 | 0.50 | 0.32 | 0.31 / 0.01 | 20.3 | 19.2 | 14.4 | 33.6 | 4.17 | 0.001 | 15.1 | 0.35 | 0.50 / 0.33 | 11.0 | 1.24 | 6.9 | {'gyro': 13, 'tilt (Pi rule)': 9, 'heading': 6, 'ended': 4, 'stale servo (Pi 120 ms)': 1, 'target jump > 0.12 rad': 1} |
| V110S final g2_82715k | 38.5 | 0.38 | 0.53 | 0.40 / 0.12 | 20.4 | 19.4 | 14.5 | 34.4 | 4.03 | 0.001 | 14.7 | 0.47 | 0.50 / 0.25 | 11.7 | 1.19 | 8.8 | {'gyro': 13, 'tilt (Pi rule)': 23, 'heading': 3, 'target jump > 0.12 rad': 1, 'stale servo (Pi 120 ms)': 1, 'ended': 1} |
| V110R w1 g1_77600k | 57.7 | 0.49 | 0.38 | 0.32 / 0.06 | 20.0 | 18.9 | 14.2 | 33.6 | 3.87 | 0.001 | 14.8 | 0.43 | 0.67 / 0.17 | 10.7 | 1.26 | 8.0 | {'gyro': 16, 'tilt (Pi rule)': 10, 'target jump > 0.12 rad': 3, 'heading': 5, 'stale servo (Pi 120 ms)': 1} |
| V110R w2 g2_82400k | 61.4 | 0.47 | 0.35 | 0.31 / 0.03 | 21.4 | 20.1 | 15.0 | 35.2 | 4.10 | 0.000 | 15.0 | 0.29 | 0.50 / 0.33 | 11.5 | 1.21 | 7.3 | {'tilt (Pi rule)': 7, 'gyro': 17, 'heading': 6, 'ended': 3, 'target jump > 0.12 rad': 2, 'stale servo (Pi 120 ms)': 1} |
| V110R final g3_82712k | 56.2 | 0.43 | 0.34 | 0.28 / 0.04 | 20.6 | 19.1 | 14.3 | 31.9 | 4.23 | 0.001 | 14.4 | 0.31 | 0.50 / 0.33 | 10.9 | 1.16 | 7.3 | {'tilt (Pi rule)': 12, 'gyro': 11, 'heading': 10, 'ended': 3, 'target jump > 0.12 rad': 2, 'stale servo (Pi 120 ms)': 1} |

### Per surface (steady cm/s / good / falls)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|30s|push_backward | rug|60s |
|---|---|---|---|---|---|---|
| V60.2 (parent) | 9.3 / 0.92 / 0.00 | 5.9 / 0.75 / 0.00 | 8.3 / 0.92 / 0.00 | 7.1 / 0.88 / 0.08 | 7.9 / 0.92 / 0.00 | 7.3 / 0.88 / 0.12 |
| V107 w1 g0_70000k (ref) | 22.0 / 0.67 / 0.08 | 18.1 / 0.58 / 0.33 | 20.9 / 0.17 / 0.42 | 19.1 / 0.62 / 0.33 | 20.1 / 0.50 / 0.42 | 20.1 / 0.75 / 0.12 |
| V107 w2 g0_72696k (ref) | 22.2 / 0.75 / 0.08 | 18.5 / 0.50 / 0.42 | 20.3 / 0.08 / 0.42 | 18.7 / 0.79 / 0.17 | 19.7 / 0.67 / 0.25 | 20.1 / 0.62 / 0.25 |
| V109S w1 g0_75200k | 21.3 / 0.75 / 0.17 | 17.4 / 0.67 / 0.17 | 19.0 / 0.25 / 0.42 | 17.5 / 0.54 / 0.33 | 19.1 / 0.50 / 0.17 | 18.6 / 0.38 / 0.50 |
| V109S w2 g1_80000k | 22.4 / 0.75 / 0.17 | 18.6 / 0.67 / 0.17 | 19.8 / 0.08 / 0.33 | 19.1 / 0.62 / 0.29 | 19.9 / 0.75 / 0.25 | 20.1 / 0.38 / 0.50 |
| V109S final g2_85509k | 20.8 / 0.42 / 0.08 | 19.0 / 0.50 / 0.25 | - / 0.00 / 0.67 | 18.9 / 0.67 / 0.21 | 20.0 / 0.67 / 0.17 | 20.4 / 0.38 / 0.25 |
| V109R w1 g1_74800k | 22.0 / 0.83 / 0.08 | 18.6 / 0.58 / 0.33 | 19.0 / 0.42 / 0.33 | 19.1 / 0.67 / 0.29 | 20.4 / 0.67 / 0.25 | 20.2 / 0.38 / 0.38 |
| V109R w2 g2_79600k | 21.4 / 0.83 / 0.08 | 18.3 / 0.58 / 0.25 | 18.0 / 0.33 / 0.50 | 18.3 / 0.62 / 0.33 | 19.7 / 0.75 / 0.17 | 20.1 / 0.50 / 0.38 |
| V109R final g3_79904k | 20.6 / 0.75 / 0.08 | 18.5 / 0.50 / 0.33 | 20.6 / 0.25 / 0.50 | 17.6 / 0.58 / 0.42 | 19.4 / 0.67 / 0.25 | 19.9 / 0.50 / 0.50 |
| V110S w1 g0_77600k | 22.6 / 0.75 / 0.17 | 18.8 / 0.58 / 0.25 | 20.9 / 0.17 / 0.50 | 19.6 / 0.58 / 0.33 | 20.0 / 0.75 / 0.17 | 20.3 / 0.50 / 0.25 |
| V110S w2 g1_82800k | 22.6 / 0.75 / 0.17 | 19.1 / 0.50 / 0.33 | 22.2 / 0.08 / 0.50 | 19.2 / 0.62 / 0.33 | 20.5 / 0.50 / 0.33 | 20.3 / 0.38 / 0.25 |
| V110S final g2_82715k | 22.1 / 0.67 / 0.25 | 19.7 / 0.42 / 0.58 | - / 0.00 / 0.75 | 19.4 / 0.42 / 0.50 | 20.5 / 0.50 / 0.25 | 20.5 / 0.38 / 0.62 |
| V110R w1 g1_77600k | 22.6 / 0.58 / 0.25 | 18.8 / 0.58 / 0.33 | 21.6 / 0.25 / 0.33 | 18.9 / 0.54 / 0.42 | 20.5 / 0.67 / 0.17 | 20.3 / 0.38 / 0.62 |
| V110R w2 g2_82400k | 23.5 / 0.83 / 0.00 | 20.4 / 0.42 / 0.42 | 22.4 / 0.08 / 0.50 | 20.1 / 0.58 / 0.33 | 21.7 / 0.50 / 0.33 | 22.3 / 0.25 / 0.62 |
| V110R final g3_82712k | 22.6 / 0.67 / 0.17 | 20.1 / 0.42 / 0.33 | 22.0 / 0.08 / 0.25 | 19.1 / 0.50 / 0.42 | 20.8 / 0.50 / 0.33 | 21.3 / 0.38 / 0.50 |

## Events

- v109s 2026-12-15 23:47:17: start initial: continue the chosen parent with the new gait terms gen 0 from g0_70000k
- v109s 2026-12-16 02:54:49: stop control r1_v109s: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 1 + 100k critic warm-up 
- v109s 2026-12-16 02:54:49: start control r1_v109s: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 1 + 100k critic warm-up gen 1 from g0_75200k
- v109s 2026-12-16 05:53:47: stop control r2_v109s: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; continue (window 2 77.8 > window 1 65.2) 
- v109s 2026-12-16 05:53:47: start control r2_v109s: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; continue (window 2 77.8 > window 1 65.2) gen 2 from g1_80400k
- v109r 2026-12-15 23:47:17: start initial: continue the chosen parent with the new gait terms gen 0 from g0_70000k
- v109r 2026-12-16 01:35:27: stop control r1a_v109r: review 1a 01:35: load the HANDOVER reward code (W_H 20) + launch lunge K_LF 40 
- v109r 2026-12-16 01:35:27: start control r1a_v109r: review 1a 01:35: load the HANDOVER reward code (W_H 20) + launch lunge K_LF 40 gen 1 from g0_72800k
- v109r 2026-12-16 02:54:53: stop control r1_v109r: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 2 + 100k critic warm-up 
- v109r 2026-12-16 02:54:53: start control r1_v109r: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 2 + 100k critic warm-up gen 2 from g1_74800k
- v109r 2026-12-16 05:53:49: stop control r2_v109r: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (84.4 > window 2 69.9) 
- v109r 2026-12-16 05:53:49: start control r2_v109r: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (84.4 > window 2 69.9) gen 3 from g1_74800k
- v110s 2026-12-15 23:47:17: start initial: continue the chosen parent with the new gait terms gen 0 from g0_72696k
- v110s 2026-12-16 02:54:51: stop control r1_v110s: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 1 + 100k critic warm-up 
- v110s 2026-12-16 02:54:51: start control r1_v110s: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 1 + 100k critic warm-up gen 1 from g0_78000k
- v110s 2026-12-16 05:53:51: stop control r2_v110s: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (76.8 > window 2 61.0) 
- v110s 2026-12-16 05:53:51: start control r2_v110s: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (76.8 > window 2 61.0) gen 2 from g0_77600k
- v110r 2026-12-15 23:47:17: start initial: continue the chosen parent with the new gait terms gen 0 from g0_72696k
- v110r 2026-12-16 01:35:29: stop control r1a_v110r: review 1a 01:35: load the HANDOVER reward code (W_H 20) + launch lunge K_LF 40 
- v110r 2026-12-16 01:35:29: start control r1a_v110r: review 1a 01:35: load the HANDOVER reward code (W_H 20) + launch lunge K_LF 40 gen 1 from g0_75600k
- v110r 2026-12-16 02:54:55: stop control r1_v110r: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 2 + 100k critic warm-up 
- v110r 2026-12-16 02:54:55: start control r1_v110r: review 1 03:00: stronger gait terms (new code for S arms) + exploration std +0.2 log at gen 2 + 100k critic warm-up gen 2 from g1_77600k
- v110r 2026-12-16 05:53:53: stop control r2_v110r: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (75.9 > window 2 68.9) 
- v110r 2026-12-16 05:53:53: start control r2_v110r: review 2 06:00: final reliability phase (K_M 40, launch cost from 11 deg, 03:00 gait terms reverted); no exploration bump; 100k critic warm-up; roll back to window 1 (75.9 > window 2 68.9) gen 3 from g1_77600k
- 2026-12-16 00:07:19 v109s reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2313} -> {'rug': 0.2073, 'hard': 0.2323} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.09 -> 0.0954 m (1.05 x training median foot advance 90.8 mm, goal 0.14) (completion 0.47)
- 2026-12-16 00:07:19 v110s reward cfg: S_T 0.09 -> 0.095 m (1.05 x training median foot advance 90.4 mm, goal 0.14) (completion 0.58)
- 2026-12-16 00:07:19 v110r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2313} -> {'rug': 0.2073, 'hard': 0.2343} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.56)
- 2026-12-16 00:27:20 v109s reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2323} -> {'rug': 0.2073, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.56)
- 2026-12-16 00:27:20 v110s reward cfg: S_T 0.095 -> 0.0974 m (1.05 x training median foot advance 92.7 mm, goal 0.14) (completion 0.58)
- 2026-12-16 00:47:22 v110s reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2313} -> {'rug': 0.2095, 'hard': 0.2313} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.59)
- 2026-12-16 00:47:22 v110r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2343} -> {'rug': 0.2191, 'hard': 0.2343} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.60)
- 2026-12-16 01:07:23 v110r reward cfg: v_tgt {'rug': 0.2191, 'hard': 0.2343} -> {'rug': 0.2191, 'hard': 0.2362} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.45)
- 2026-12-16 01:27:25 v109s reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2355} -> {'rug': 0.2077, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.0954 -> 0.0974 m (1.05 x training median foot advance 92.8 mm, goal 0.14) (completion 0.53)
- 2026-12-16 01:27:25 v109r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2313} -> {'rug': 0.2073, 'hard': 0.2333} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.47)
- 2026-12-16 01:27:25 v110s reward cfg: S_T 0.0974 -> 0.1006 m (1.05 x training median foot advance 95.8 mm, goal 0.14) (completion 0.55)
- 2026-12-16 01:47:30 v110s reward cfg: v_tgt {'rug': 0.2095, 'hard': 0.2313} -> {'rug': 0.2116, 'hard': 0.2313} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.60)
- 2026-12-16 02:07:32 v109r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2333} -> {'rug': 0.2073, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.51)
- 2026-12-16 02:27:33 v109s reward cfg: v_tgt {'rug': 0.2077, 'hard': 0.2355} -> {'rug': 0.2097, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.0974 -> 0.0994 m (1.05 x training median foot advance 94.6 mm, goal 0.14) (completion 0.60)
- 2026-12-16 02:51:46 v110s reward cfg: v_tgt {'rug': 0.2116, 'hard': 0.2313} -> {'rug': 0.2116, 'hard': 0.2314} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.50)
- 2026-12-16 03:11:56 v110s reward cfg: v_tgt {'rug': 0.2116, 'hard': 0.2314} -> {'rug': 0.2116, 'hard': 0.2346} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1006 -> 0.1009 m (1.05 x training median foot advance 96.1 mm, goal 0.14) (completion 0.57)
- 2026-12-16 03:11:56 v110r reward cfg: v_tgt {'rug': 0.2191, 'hard': 0.2362} -> {'rug': 0.2191, 'hard': 0.2397} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.44)
- 2026-12-16 03:31:58 v109s reward cfg: v_tgt {'rug': 0.2097, 'hard': 0.2355} -> {'rug': 0.2114, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.49)
- 2026-12-16 03:51:59 v110s reward cfg: v_tgt {'rug': 0.2116, 'hard': 0.2346} -> {'rug': 0.2127, 'hard': 0.2353} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.52)
- 2026-12-16 04:12:01 v109r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2342} -> {'rug': 0.2096, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.53)
- 2026-12-16 04:12:01 v110r reward cfg: v_tgt {'rug': 0.2191, 'hard': 0.2397} -> {'rug': 0.2198, 'hard': 0.2397} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.39)
- 2026-12-16 04:32:02 v109r reward cfg: v_tgt {'rug': 0.2096, 'hard': 0.2342} -> {'rug': 0.2168, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.55)
- 2026-12-16 04:32:02 v110r reward cfg: v_tgt {'rug': 0.2198, 'hard': 0.2397} -> {'rug': 0.2251, 'hard': 0.2397} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.35)
- 2026-12-16 05:12:05 v109s reward cfg: v_tgt {'rug': 0.2114, 'hard': 0.2355} -> {'rug': 0.2125, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.0994 -> 0.1005 m (1.05 x training median foot advance 95.7 mm, goal 0.14) (completion 0.56)
- 2026-12-16 05:32:07 v109s reward cfg: v_tgt {'rug': 0.2125, 'hard': 0.2355} -> {'rug': 0.2132, 'hard': 0.2355} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.60)
- 2026-12-16 05:32:07 v110s reward cfg: v_tgt {'rug': 0.2127, 'hard': 0.2353} -> {'rug': 0.2209, 'hard': 0.2353} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.51)
- 2026-12-16 05:32:07 v110r reward cfg: v_tgt {'rug': 0.2251, 'hard': 0.2397} -> {'rug': 0.2401, 'hard': 0.2423} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.37)
- 2026-12-16 05:52:14 v110r reward cfg: v_tgt {'rug': 0.2401, 'hard': 0.2423} -> {'rug': 0.2401, 'hard': 0.2431} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.44)
- 2026-12-16 06:12:24 v109s reward cfg: S_T 0.1005 -> 0.101 m (1.05 x training median foot advance 96.2 mm, goal 0.14) (completion 0.52)
- 2026-12-16 06:12:24 v109r reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2342} -> {'rug': 0.2115, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.53)
- 2026-12-16 06:12:24 v110s reward cfg: v_tgt {'rug': 0.2116, 'hard': 0.2314} -> {'rug': 0.2152, 'hard': 0.2369} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.60)
- 2026-12-16 06:12:24 v110r reward cfg: v_tgt {'rug': 0.2191, 'hard': 0.2362} -> {'rug': 0.2191, 'hard': 0.2374} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.56)
- 2026-12-16 06:32:26 v110s reward cfg: v_tgt {'rug': 0.2152, 'hard': 0.2369} -> {'rug': 0.2168, 'hard': 0.2369} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1006 -> 0.1014 m (1.05 x training median foot advance 96.5 mm, goal 0.14) (completion 0.46)
- 2026-12-16 06:32:26 v110r reward cfg: v_tgt {'rug': 0.2191, 'hard': 0.2374} -> {'rug': 0.2199, 'hard': 0.2375} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.48)
- 2026-12-16 06:52:27 v109s reward cfg: v_tgt {'rug': 0.2132, 'hard': 0.2355} -> {'rug': 0.2132, 'hard': 0.2357} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.101 -> 0.1024 m (1.05 x training median foot advance 97.6 mm, goal 0.14) (completion 0.64)
- 2026-12-16 06:52:27 v109r reward cfg: v_tgt {'rug': 0.2115, 'hard': 0.2342} -> {'rug': 0.2134, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.52)
- 2026-12-16 06:52:27 v110r reward cfg: v_tgt {'rug': 0.2199, 'hard': 0.2375} -> {'rug': 0.2199, 'hard': 0.24} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.55)
- 2026-12-16 07:32:30 v109s reward cfg: v_tgt {'rug': 0.2132, 'hard': 0.2357} -> {'rug': 0.2203, 'hard': 0.2357} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.46)
- 2026-12-16 07:52:32 v109s reward cfg: S_T 0.1024 -> 0.1027 m (1.05 x training median foot advance 97.8 mm, goal 0.14) (completion 0.56)
- 2026-12-16 08:32:35 v110r reward cfg: v_tgt {'rug': 0.2199, 'hard': 0.24} -> {'rug': 0.2199, 'hard': 0.2403} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.51)
