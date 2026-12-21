# SPEEDSTERS V111-V113 from V109R w1: footprint line (V111), running-like motion + walk command to 0.05 (V112), both (V113), simulation only

Started 2026-12-16 11:03:58, training deadline 2026-12-16 21:03. 3 envs per arm. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule; each checkpoint at the walk command it was trained with, ramped at 0.01 m/s^2 like the Pi). Score = 100 good - 60 falls + 2 x steady cm/s - drift cm/m (nominal walks only). '~robot' = rug steady x 0.75 (the only measured ratio, V60.2). Back push = rug walks with a 0.10 m/s backward push at 10 s (the harness push test). Launch pitch max = robot-equivalent pitch in the first 3 s.

Goal: 25 cm/s on the robot = ~33 cm/s sim rug steady. Parent V109R w1: ~20 cm/s sim steady, ~33 mm harness steps at ~4 steps/s, flight share 0.001.

## Window 1 (2026-12-16 14:06:38): v_tgt {'v111': {'rug': 0.2181, 'hard': 0.2358}, 'v112': {'rug': 0.2312, 'hard': 0.258}, 'v113': {'rug': 0.2349, 'hard': 0.2401}}, stride targets S_T {'v112': 0.1101, 'v113': 0.1055}, walk commands {'V111 w1 g0_81200k': 0.025, 'V112 w1 g0_81200k': 0.05, 'V113 w1 g0_81200k': 0.04, 'V109R w1 g1_74800k (parent)': 0.025, 'V107 w2 g0_72696k (ref)': 0.025}

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V111 w1 g0_81200k | 73.5 | 0.59 | 0.28 | 0.19 / 0.06 | 19.8 | 17.9 | 13.4 | 32.7 | 4.35 | 0.001 | 13.7 | 0.28 | 0.50 / 0.38 | 10.0 | 1.10 | 8.6 | {'tilt (Pi rule)': 4, 'gyro': 5, 'target jump > 0.12 rad': 1, 'heading': 2, 'ended': 1} |
| V112 w1 g0_81200k | 69.3 | 0.53 | 0.34 | 0.25 / 0.09 | 21.5 | 19.5 | 14.6 | 34.2 | 4.18 | 0.001 | 13.1 | 0.28 | 0.25 / 0.75 | 8.6 | 1.28 | 6.2 | {'tilt (Pi rule)': 7, 'heading': 3, 'gyro': 4, 'ended': 1} |
| V113 w1 g0_81200k | 78.9 | 0.56 | 0.22 | 0.16 / 0.03 | 21.5 | 20.0 | 15.0 | 36.1 | 4.26 | 0.002 | 13.2 | 0.19 | 0.38 / 0.50 | 9.1 | 1.39 | 7.3 | {'gyro': 5, 'tilt (Pi rule)': 2, 'ended': 3, 'heading': 3, 'target jump > 0.12 rad': 1} |
| V109R w1 g1_74800k (parent) | 74.8 | 0.56 | 0.22 | 0.19 / 0.00 | 19.8 | 18.3 | 13.7 | 33.0 | 4.16 | 0.001 | 14.9 | 0.31 | 0.75 / 0.25 | 9.7 | 1.16 | 7.9 | {'gyro': 3, 'tilt (Pi rule)': 4, 'ended': 1, 'heading': 4, 'target jump > 0.12 rad': 2} |
| V107 w2 g0_72696k (ref) | 89.9 | 0.69 | 0.16 | 0.06 / 0.03 | 20.0 | 18.6 | 14.0 | 37.2 | 4.09 | 0.001 | 14.0 | 0.22 | 0.50 / 0.25 | 9.1 | 1.16 | 9.5 | {'gyro': 4, 'tilt (Pi rule)': 1, 'heading': 4, 'ended': 1} |

Training (last ~150k steps): v111: {'completed': 0.4, 'v_ss_rug': 0.2033, 'v_ss_hard': 0.2187, 'adv_mm': 95.9115, 'run_share': 0.0, 'bounce': 0.1314, 'flight_share': 0.0003, 'pitch_mean_imu': 10.457, 'pitch_start_max': 13.9615, 'ln_med_cm': 24.4471, 'ln_p90_cm': 37.0434, 'kn_med_deg': 23.2238, 'cmd_v': 0.025, 'drift_cm_per_m': 9.7969, 'ds_med': 5.0}; v112: {'completed': 0.55, 'v_ss_rug': 0.2142, 'v_ss_hard': 0.2326, 'adv_mm': 102.3119, 'run_share': 0.0, 'bounce': 0.1434, 'flight_share': 0.0007, 'pitch_mean_imu': 8.7456, 'pitch_start_max': 12.9012, 'ln_med_cm': 32.3824, 'ln_p90_cm': 52.5083, 'kn_med_deg': 22.5768, 'cmd_v': 0.05, 'drift_cm_per_m': 10.8088, 'ds_med': 4.0}; v113: {'completed': 0.52, 'v_ss_rug': 0.2107, 'v_ss_hard': 0.2273, 'adv_mm': 97.5331, 'run_share': 0.0, 'bounce': 0.136, 'flight_share': 0.0005, 'pitch_mean_imu': 9.1425, 'pitch_start_max': 13.3186, 'ln_med_cm': 24.2658, 'ln_p90_cm': 35.2955, 'kn_med_deg': 23.2201, 'cmd_v': 0.04, 'drift_cm_per_m': 8.607, 'ds_med': 5.0}

## Window 2 (2026-12-16 17:05:49): v_tgt {'v111': {'rug': 0.2181, 'hard': 0.2358}, 'v112': {'rug': 0.237, 'hard': 0.258}, 'v113': {'rug': 0.2371, 'hard': 0.2488}}, stride targets S_T {'v112': 0.1101, 'v113': 0.1081}, walk commands {'V111 w2 g1_86800k': 0.025, 'V112 w2 g0_87200k': 0.05, 'V113 w2 g1_86800k': 0.045}

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V111 w2 g1_86800k | 74.6 | 0.62 | 0.31 | 0.28 / 0.00 | 19.7 | 18.6 | 14.0 | 33.5 | 4.20 | 0.001 | 13.9 | 0.28 | 0.75 / 0.12 | 10.2 | 1.19 | 8.4 | {'tilt (Pi rule)': 5, 'gyro': 5, 'heading': 1, 'target jump > 0.12 rad': 1} |
| V112 w2 g0_87200k | 79.6 | 0.56 | 0.19 | 0.12 / 0.03 | 20.6 | 18.6 | 14.0 | 35.8 | 4.16 | 0.002 | 13.3 | 0.22 | 0.62 / 0.38 | 9.5 | 1.27 | 6.5 | {'tilt (Pi rule)': 3, 'gyro': 3, 'ended': 1, 'heading': 5, 'target jump > 0.12 rad': 2} |
| V113 w2 g1_86800k | 64.7 | 0.50 | 0.38 | 0.22 / 0.09 | 21.8 | 20.3 | 15.3 | 33.8 | 4.37 | 0.002 | 13.1 | 0.28 | 0.38 / 0.50 | 8.9 | 1.35 | 6.3 | {'gyro': 7, 'tilt (Pi rule)': 5, 'heading': 3, 'target jump > 0.12 rad': 1} |
| V109R w1 g1_74800k (parent) | 74.8 | 0.56 | 0.22 | 0.19 / 0.00 | 19.8 | 18.3 | 13.7 | 33.0 | 4.16 | 0.001 | 14.9 | 0.31 | 0.75 / 0.25 | 9.7 | 1.16 | 7.9 | {'gyro': 3, 'tilt (Pi rule)': 4, 'ended': 1, 'heading': 4, 'target jump > 0.12 rad': 2} |
| V107 w2 g0_72696k (ref) | 89.9 | 0.69 | 0.16 | 0.06 / 0.03 | 20.0 | 18.6 | 14.0 | 37.2 | 4.09 | 0.001 | 14.0 | 0.22 | 0.50 / 0.25 | 9.1 | 1.16 | 9.5 | {'gyro': 4, 'tilt (Pi rule)': 1, 'heading': 4, 'ended': 1} |

Training (last ~150k steps): v111: {'completed': 0.52, 'v_ss_rug': 0.1966, 'v_ss_hard': 0.21, 'adv_mm': 94.6588, 'run_share': 0.0, 'bounce': 0.1369, 'flight_share': 0.0004, 'pitch_mean_imu': 10.5983, 'pitch_start_max': 13.5553, 'ln_med_cm': 20.3886, 'ln_p90_cm': 33.7967, 'kn_med_deg': 22.9882, 'cmd_v': 0.025, 'drift_cm_per_m': 7.8648, 'ds_med': 4.0}; v112: {'completed': 0.42, 'v_ss_rug': 0.1953, 'v_ss_hard': 0.2212, 'adv_mm': 97.0788, 'run_share': 0.0, 'bounce': 0.1386, 'flight_share': 0.0002, 'pitch_mean_imu': 9.7188, 'pitch_start_max': 13.0764, 'ln_med_cm': 15.1648, 'ln_p90_cm': 23.4741, 'kn_med_deg': 23.2383, 'cmd_v': 0.05, 'drift_cm_per_m': 7.9072, 'ds_med': 5.0}; v113: {'completed': 0.36, 'v_ss_rug': 0.2104, 'v_ss_hard': 0.2291, 'adv_mm': 97.3272, 'run_share': 0.0, 'bounce': 0.1328, 'flight_share': 0.0002, 'pitch_mean_imu': 9.2068, 'pitch_start_max': 13.1964, 'ln_med_cm': 16.0863, 'ln_p90_cm': 26.0574, 'kn_med_deg': 22.8449, 'cmd_v': 0.045, 'drift_cm_per_m': 8.4009, 'ds_med': 4.75}

## FINAL held-out evaluation (seeds 86500000+; walk commands {'V109R w1 g1_74800k (parent)': 0.025, 'V107 w2 g0_72696k (ref)': 0.025, 'V111 w1 g0_81200k': 0.025, 'V111 w2 g1_86800k': 0.025, 'V111 final g1_94747k': 0.025, 'V112 w1 g0_81200k': 0.05, 'V112 w2 g0_87200k': 0.05, 'V112 final g0_95479k': 0.05, 'V113 w1 g0_81200k': 0.04, 'V113 w2 g1_86800k': 0.045, 'V113 final g1_94919k': 0.045}; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s; + rug x 12 with a backward push)

| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V109R w1 g1_74800k (parent) | 96.3 | 0.75 | 0.16 | 0.15 / 0.01 | 20.1 | 20.2 | 15.1 | 36.2 | 4.08 | 0.001 | 15.0 | 0.16 | 0.92 / 0.00 | 9.9 | 1.15 | 9.2 | {'tilt (Pi rule)': 6, 'gyro': 5, 'heading': 4, 'target jump > 0.12 rad': 2} |
| V107 w2 g0_72696k (ref) | 94.8 | 0.71 | 0.12 | 0.09 / 0.01 | 20.0 | 20.0 | 15.0 | 38.3 | 3.97 | 0.001 | 14.1 | 0.22 | 1.00 / 0.00 | 9.6 | 1.13 | 8.8 | {'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 5, 'gyro': 4, 'heading': 6, 'ended': 1} |
| V111 w1 g0_81200k | 82.3 | 0.63 | 0.21 | 0.19 / 0.01 | 20.4 | 20.7 | 15.5 | 34.5 | 4.19 | 0.001 | 14.0 | 0.18 | 0.75 / 0.25 | 10.1 | 1.11 | 9.4 | {'gyro': 7, 'tilt (Pi rule)': 7, 'ended': 5, 'heading': 4, 'target jump > 0.12 rad': 2} |
| V111 w2 g1_86800k | 81.7 | 0.63 | 0.22 | 0.21 / 0.01 | 20.2 | 20.3 | 15.2 | 33.4 | 4.17 | 0.001 | 14.4 | 0.22 | 0.75 / 0.25 | 10.5 | 1.14 | 8.6 | {'tilt (Pi rule)': 10, 'ended': 4, 'gyro': 5, 'heading': 5, 'target jump > 0.12 rad': 1} |
| V111 final g1_94747k | 75.4 | 0.57 | 0.31 | 0.25 / 0.04 | 21.6 | 21.9 | 16.4 | 36.1 | 4.13 | 0.001 | 14.7 | 0.24 | 0.75 / 0.25 | 10.0 | 1.38 | 6.5 | {'gyro': 10, 'tilt (Pi rule)': 11, 'ended': 4, 'heading': 3, 'target jump > 0.12 rad': 1} |
| V112 w1 g0_81200k | 93.0 | 0.71 | 0.18 | 0.13 / 0.04 | 21.3 | 21.5 | 16.1 | 35.3 | 4.22 | 0.001 | 13.2 | 0.19 | 0.67 / 0.25 | 8.6 | 1.25 | 9.7 | {'tilt (Pi rule)': 7, 'gyro': 5, 'heading': 7, 'target jump > 0.12 rad': 1} |
| V112 w2 g0_87200k | 91.3 | 0.68 | 0.19 | 0.15 / 0.03 | 21.3 | 21.5 | 16.1 | 37.0 | 4.13 | 0.001 | 13.3 | 0.18 | 0.58 / 0.25 | 9.2 | 1.32 | 7.5 | {'tilt (Pi rule)': 7, 'gyro': 6, 'target jump > 0.12 rad': 4, 'heading': 3, 'ended': 2} |
| V112 final g0_95479k | 82.1 | 0.60 | 0.22 | 0.19 / 0.03 | 22.1 | 22.5 | 16.9 | 38.5 | 4.10 | 0.001 | 13.5 | 0.15 | 0.67 / 0.33 | 9.5 | 1.42 | 9.0 | {'tilt (Pi rule)': 6, 'heading': 5, 'target jump > 0.12 rad': 2, 'ended': 5, 'gyro': 9} |
| V113 w1 g0_81200k | 101.5 | 0.75 | 0.13 | 0.09 / 0.03 | 21.6 | 21.7 | 16.3 | 37.7 | 4.24 | 0.001 | 13.1 | 0.13 | 0.75 / 0.25 | 8.9 | 1.27 | 8.8 | {'tilt (Pi rule)': 4, 'gyro': 5, 'heading': 5, 'ended': 1, 'target jump > 0.12 rad': 2} |
| V113 w2 g1_86800k | 92.9 | 0.69 | 0.19 | 0.15 / 0.04 | 21.6 | 21.8 | 16.4 | 35.7 | 4.27 | 0.001 | 13.3 | 0.12 | 0.67 / 0.33 | 8.9 | 1.37 | 8.0 | {'tilt (Pi rule)': 6, 'gyro': 7, 'ended': 1, 'heading': 3, 'target jump > 0.12 rad': 4} |
| V113 final g1_94919k | 94.6 | 0.71 | 0.19 | 0.13 / 0.01 | 21.2 | 21.7 | 16.3 | 35.8 | 4.29 | 0.001 | 13.0 | 0.16 | 0.67 / 0.25 | 9.0 | 1.33 | 7.0 | {'tilt (Pi rule)': 5, 'gyro': 8, 'target jump > 0.12 rad': 3, 'heading': 4} |

### Per surface (steady cm/s / good / falls)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|30s|push_backward | rug|60s |
|---|---|---|---|---|---|---|
| V109R w1 g1_74800k (parent) | 21.3 / 0.75 / 0.08 | 18.7 / 0.67 / 0.33 | 20.3 / 0.50 / 0.17 | 20.2 / 0.83 / 0.17 | 19.9 / 0.92 / 0.00 | 19.9 / 1.00 / 0.00 |
| V107 w2 g0_72696k (ref) | 21.6 / 0.75 / 0.08 | 18.6 / 0.75 / 0.08 | 20.4 / 0.25 / 0.17 | 20.0 / 0.79 / 0.17 | 19.3 / 1.00 / 0.00 | 19.8 / 1.00 / 0.00 |
| V111 w1 g0_81200k | 20.3 / 0.75 / 0.17 | 19.3 / 0.50 / 0.33 | 21.1 / 0.42 / 0.00 | 20.7 / 0.67 / 0.29 | 20.5 / 0.75 / 0.25 | 20.2 / 0.88 / 0.12 |
| V111 w2 g1_86800k | 20.0 / 0.83 / 0.08 | 19.1 / 0.42 / 0.33 | 21.0 / 0.42 / 0.25 | 20.3 / 0.75 / 0.21 | 20.1 / 0.75 / 0.25 | 20.3 / 0.62 / 0.25 |
| V111 final g1_94747k | 21.7 / 0.92 / 0.00 | 19.5 / 0.25 / 0.50 | 21.2 / 0.17 / 0.58 | 21.9 / 0.71 / 0.25 | 21.4 / 0.75 / 0.25 | 21.8 / 0.75 / 0.25 |
| V112 w1 g0_81200k | 22.3 / 0.92 / 0.00 | 19.4 / 0.50 / 0.50 | 21.3 / 0.25 / 0.17 | 21.5 / 0.83 / 0.17 | 21.4 / 0.67 / 0.25 | 21.2 / 1.00 / 0.00 |
| V112 w2 g0_87200k | 22.2 / 0.92 / 0.00 | 19.5 / 0.58 / 0.33 | 22.1 / 0.25 / 0.33 | 21.5 / 0.79 / 0.21 | 21.2 / 0.58 / 0.25 | 21.0 / 0.75 / 0.00 |
| V112 final g0_95479k | 22.7 / 0.92 / 0.00 | 20.4 / 0.50 / 0.33 | 21.2 / 0.17 / 0.58 | 22.5 / 0.67 / 0.17 | 22.1 / 0.67 / 0.33 | 21.6 / 0.75 / 0.00 |
| V113 w1 g0_81200k | 22.7 / 0.83 / 0.00 | 20.1 / 0.67 / 0.33 | 22.3 / 0.33 / 0.17 | 21.7 / 0.88 / 0.12 | 21.3 / 0.75 / 0.25 | 21.5 / 1.00 / 0.00 |
| V113 w2 g1_86800k | 22.6 / 0.83 / 0.00 | 20.2 / 0.67 / 0.33 | 20.9 / 0.33 / 0.25 | 21.8 / 0.75 / 0.21 | 21.8 / 0.67 / 0.33 | 21.5 / 0.88 / 0.12 |
| V113 final g1_94919k | 21.6 / 0.92 / 0.00 | 20.0 / 0.67 / 0.17 | 21.7 / 0.17 / 0.67 | 21.7 / 0.83 / 0.12 | 21.2 / 0.67 / 0.25 | 20.7 / 0.88 / 0.00 |

## Events

- v111 2026-12-16 11:03:58: start initial: continue V109R w1 g1_74800k with the new terms (100k critic warm-up) gen 0 from g1_74800k
- v111 2026-12-16 14:16:11: stop control w1_v111_lnstop: window-1 review: line-cost stop charge fix (new speed.py code), resume from latest with critic warm-up 
- v111 2026-12-16 14:16:11: start control w1_v111_lnstop: window-1 review: line-cost stop charge fix (new speed.py code), resume from latest with critic warm-up gen 1 from g0_81600k
- v112 2026-12-16 11:03:58: start initial: continue V109R w1 g1_74800k with the new terms (100k critic warm-up) gen 0 from g1_74800k
- v113 2026-12-16 11:03:58: start initial: continue V109R w1 g1_74800k with the new terms (100k critic warm-up) gen 0 from g1_74800k
- v113 2026-12-16 14:16:13: stop control w1_v113_lnstop: window-1 review: line-cost stop charge fix (new speed.py code), resume from latest with critic warm-up 
- v113 2026-12-16 14:16:13: start control w1_v113_lnstop: window-1 review: line-cost stop charge fix (new speed.py code), resume from latest with critic warm-up gen 1 from g0_81600k
- 2026-12-16 11:24:00 v111 reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2342} -> {'rug': 0.2146, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.56)
- 2026-12-16 11:24:00 v112 reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2342} -> {'rug': 0.2094, 'hard': 0.2349} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); walk command CMD_V 0.03 -> 0.035 m/s (goal 0.05) (completion 0.54)
- 2026-12-16 11:24:00 v113 reward cfg: v_tgt {'rug': 0.2073, 'hard': 0.2342} -> {'rug': 0.2196, 'hard': 0.2363} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.105 -> 0.1055 m (1.05 x training median foot advance 100.4 mm, goal 0.16); walk command CMD_V 0.03 -> 0.035 m/s (goal 0.05) (completion 0.62)
- 2026-12-16 11:44:01 v112 reward cfg: v_tgt {'rug': 0.2094, 'hard': 0.2349} -> {'rug': 0.2246, 'hard': 0.2448} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); walk command CMD_V 0.035 -> 0.04 m/s (goal 0.05) (completion 0.47)
- 2026-12-16 12:04:02 v111 reward cfg: v_tgt {'rug': 0.2146, 'hard': 0.2342} -> {'rug': 0.2181, 'hard': 0.2342} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.51)
- 2026-12-16 12:04:02 v112 reward cfg: v_tgt {'rug': 0.2246, 'hard': 0.2448} -> {'rug': 0.2246, 'hard': 0.2543} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.105 -> 0.1066 m (1.05 x training median foot advance 101.5 mm, goal 0.16) (completion 0.44)
- 2026-12-16 12:04:02 v113 reward cfg: v_tgt {'rug': 0.2196, 'hard': 0.2363} -> {'rug': 0.2196, 'hard': 0.2367} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.52)
- 2026-12-16 12:24:03 v111 reward cfg: v_tgt {'rug': 0.2181, 'hard': 0.2342} -> {'rug': 0.2181, 'hard': 0.2358} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.49)
- 2026-12-16 12:24:03 v112 reward cfg: v_tgt {'rug': 0.2246, 'hard': 0.2543} -> {'rug': 0.2307, 'hard': 0.2543} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1066 -> 0.1088 m (1.05 x training median foot advance 103.6 mm, goal 0.16); walk command CMD_V 0.04 -> 0.045 m/s (goal 0.05) (completion 0.52)
- 2026-12-16 12:24:03 v113 reward cfg: v_tgt {'rug': 0.2196, 'hard': 0.2367} -> {'rug': 0.2242, 'hard': 0.2389} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); walk command CMD_V 0.035 -> 0.04 m/s (goal 0.05) (completion 0.53)
- 2026-12-16 12:44:04 v112 reward cfg: v_tgt {'rug': 0.2307, 'hard': 0.2543} -> {'rug': 0.2312, 'hard': 0.2554} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.41)
- 2026-12-16 13:04:05 v112 reward cfg: walk command CMD_V 0.045 -> 0.05 m/s (goal 0.05) (completion 0.47)
- 2026-12-16 13:04:05 v113 reward cfg: v_tgt {'rug': 0.2242, 'hard': 0.2389} -> {'rug': 0.2242, 'hard': 0.2401} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.45)
- 2026-12-16 13:24:06 v112 reward cfg: v_tgt {'rug': 0.2312, 'hard': 0.2554} -> {'rug': 0.2312, 'hard': 0.258} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1088 -> 0.1101 m (1.05 x training median foot advance 104.9 mm, goal 0.16) (completion 0.48)
- 2026-12-16 13:24:06 v113 reward cfg: v_tgt {'rug': 0.2242, 'hard': 0.2401} -> {'rug': 0.2349, 'hard': 0.2401} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.48)
- 2026-12-16 14:06:39 v113 reward cfg: v_tgt {'rug': 0.2349, 'hard': 0.2401} -> {'rug': 0.2349, 'hard': 0.2409} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.52)
- 2026-12-16 14:26:44 v113 reward cfg: v_tgt {'rug': 0.2349, 'hard': 0.2409} -> {'rug': 0.2349, 'hard': 0.2484} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.42)
- 2026-12-16 14:46:45 v113 reward cfg: v_tgt {'rug': 0.2349, 'hard': 0.2484} -> {'rug': 0.2349, 'hard': 0.2488} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1055 -> 0.1073 m (1.05 x training median foot advance 102.2 mm, goal 0.16) (completion 0.39)
- 2026-12-16 15:06:46 v113 reward cfg: v_tgt {'rug': 0.2349, 'hard': 0.2488} -> {'rug': 0.2369, 'hard': 0.2488} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.46)
- 2026-12-16 15:26:47 v113 reward cfg: v_tgt {'rug': 0.2369, 'hard': 0.2488} -> {'rug': 0.2371, 'hard': 0.2488} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}); S_T 0.1073 -> 0.1081 m (1.05 x training median foot advance 103.0 mm, goal 0.16) (completion 0.43)
- 2026-12-16 16:26:50 v112 reward cfg: v_tgt {'rug': 0.2312, 'hard': 0.258} -> {'rug': 0.237, 'hard': 0.258} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.48)
- 2026-12-16 16:46:51 v113 reward cfg: walk command CMD_V 0.04 -> 0.045 m/s (goal 0.05) (completion 0.53)
- 2026-12-16 17:47:21 v111 reward cfg: v_tgt {'rug': 0.2181, 'hard': 0.2358} -> {'rug': 0.2218, 'hard': 0.2358} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.39)
- 2026-12-16 18:47:24 v112 reward cfg: v_tgt {'rug': 0.237, 'hard': 0.258} -> {'rug': 0.2392, 'hard': 0.258} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.50)
- 2026-12-16 20:07:29 v111 reward cfg: v_tgt {'rug': 0.2218, 'hard': 0.2358} -> {'rug': 0.2251, 'hard': 0.2358} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.45)
- 2026-12-16 20:27:30 v112 reward cfg: v_tgt {'rug': 0.2392, 'hard': 0.258} -> {'rug': 0.2448, 'hard': 0.258} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.40)
- 2026-12-16 20:47:31 v111 reward cfg: v_tgt {'rug': 0.2251, 'hard': 0.2358} -> {'rug': 0.2302, 'hard': 0.2358} (1.06 x training median, goal {'rug': 0.33, 'hard': 0.36}) (completion 0.39)

## Result and recommendation (12-16 21:30)

Score noise at 68 walks is about +-8 points.

- **Best: V113 w1 g0_81200k (0.04 m/s)**, the only model above the parent: 101.5 vs 96.3.
  - Rug: 0.88 good at 21.7 cm/s steady, against the parent's 0.83 at 20.2 (+7 %).
  - Fewest falls (.13) and launch fails (.13).
  - Weaker: backward push recovery 0.75 (parent 0.92); rug stop + restart sequence 4/16 (parent 7/16).
- **V112 w2 g0_87200k (0.05 m/s):** 91.3; rug 0.79 at 21.5 cm/s; drift 7.5 cm/m. Rug stop + restart sequence 7/16, the same as the parent.
- **Straightness:** the footprint line itself was not learned, because the sideways position is not observable. 85-100 % of the offset is heading drift, so the heading cost was raised at 17:10. After that, the line arms' final checkpoints drift less: V111 final 6.5 cm/m (-29 %) and V113 final 7.0 (-24 %), against the parent's 9.2. V111 final pays with falls .31 (score 75.4); V113 final keeps 94.6.
- **Speed:** steady 21.2-22.1 cm/s sim vs 20.1 (+5-10 %), about 16-17 cm/s on the robot by the rug ratio. The 25 cm/s goal was not reached.
- **No running:** flight share 0.001 in every model. The leg swing now runs into the Pi's 0.12 rad per-tick target step stop: all arms are within about 0.3 deg of it in hip pitch and knee. V112 was riding it at 18:20 and K_J went back to 5 at 18:27. Together with the +-0.25 rad residual and k8 0.5 authority, this caps faster swing. These are Pi safety settings and stay unchanged.
- **Regressions:**
  - Backward push recovery is weaker in every new checkpoint (0.58-0.75 vs 0.92).
  - The V111 / V112 final checkpoints score below their window-1 / window-2 checkpoints; the last 4 h did not help them.

Rug order: RUG_ORDER_V111.md (the parent first as the same-day baseline, then by final score).
Rug Stop_and_Stand + restart check for all bundles: AGENT_SPEED.md. The V112 / V113 rows come from the 21:2x rerun; the first pass errored because of a prep script bug, now fixed.
