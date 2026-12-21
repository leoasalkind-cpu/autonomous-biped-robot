# SPEEDSTERS NIGHT 2: V82a / V82b (from V81 w2: no backward lean, +10 % speed), V102 (from V101 w1: perfect angle), V103 (from V100 final: avoid falls), simulation only

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Started 2026-12-14 21:21:17, training deadline 2026-12-15 07:21. 6 envs per lineage. Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent (harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.

V82 score = 100 good - 60 falls + 150 share(within 1 deg of the arm target: V82a 12.5, V82b 14.5, refs 10) - 30 clearance deficit (mm vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). Runner score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m. Pitch targets in training are in the IMU frame (robot-equivalent + random mount bias); the harness reports true pitch (~0.35 deg lower). Window seeds 83100000+, final seeds 83500000+ (new).

## Window 1 (2026-12-15 00:54:22): pitch targets {'v82a': 12.5, 'v82b': 12.5, 'v102': 8.7, 'v103': 7.0}, runner speed floors {'v102': {'rug': 0.2108, 'hard': 0.2291}, 'v103': {'rug': 0.215, 'hard': 0.2305}} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V82A w1 g0_63600k | 129.2 | 0.88 | 0.09 | 8.85 | 10.10 | 8.91 | 10.77 | 0.96 | 2.23 | 0.23 | -9.9 / 19.2 | 8.60 / 8.02 | 12.28 / 12.23 | 0.00 | 20.3 | 4.25 | 0.000 | {'tilt (Pi rule)': 2, 'heading': 1, 'gyro': 1} |
| V82B w1 g0_63200k | 99.7 | 0.81 | 0.03 | 8.47 | 10.18 | 9.02 | 10.30 | 0.85 | 2.28 | 0.07 | 3.0 / 18.4 | 9.49 / 8.17 | 12.38 / 12.08 | 0.00 | 20.8 | 4.19 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 2, 'ended': 2, 'target jump > 0.12 rad': 1} |
| V102 w1 g0_54000k | 80.6 | 0.59 | 0.22 | 13.70 | 20.84 | 14.90 | 9.16 | 1.16 | 3.13 | 0.20 | 1.5 / 19.1 | 5.71 / 5.77 | 13.60 / 13.77 | 1.22 | 35.7 | 4.30 | 0.001 | {'tilt (Pi rule)': 4, 'gyro': 3, 'target jump > 0.12 rad': 2, 'ended': 2, 'heading': 2} |
| V103 w1 g0_46400k | 61.6 | 0.47 | 0.38 | 11.86 | 22.46 | 13.00 | 8.15 | 1.37 | 3.10 | 0.20 | -9.5 / 17.2 | 5.46 / 5.17 | 14.23 / 14.09 | 2.07 | 35.7 | 4.21 | 0.001 | {'tilt (Pi rule)': 9, 'gyro': 3, 'heading': 2, 'target jump > 0.12 rad': 2, 'ended': 1} |
| V60.2 (parent) | 124.7 | 0.94 | 0.03 | 7.35 | 7.83 | 5.85 | 9.84 | 0.72 | 2.62 | 0.22 | 3.1 / 18.9 | 6.84 / 5.87 | 10.05 / 9.98 | 0.00 | 14.2 | 4.36 | 0.000 | {'tilt (Pi rule)': 1} |
| V81 w2 g1_58000k (ref) | 117.0 | 0.75 | 0.06 | 7.75 | 9.90 | 7.85 | 9.93 | 0.92 | 2.23 | 0.28 | 2.6 / 18.4 | 8.34 / 7.51 | 12.10 / 11.86 | 0.00 | 19.9 | 4.21 | 0.000 | {'tilt (Pi rule)': 1, 'target jump > 0.12 rad': 3, 'heading': 2, 'gyro': 1, 'ended': 1} |
| V101 w1 g0_48800k (ref) | 72.0 | 0.56 | 0.34 | 12.70 | 21.66 | 13.06 | 8.88 | 1.41 | 3.35 | 0.21 | -10.0 / 18.2 | 4.93 / 5.10 | 13.66 / 13.50 | 2.68 | 39.0 | 4.21 | 0.001 | {'tilt (Pi rule)': 7, 'gyro': 4, 'heading': 3} |
| V100 final g6_40972k (ref) | 68.7 | 0.56 | 0.38 | 12.63 | 21.67 | 14.15 | 9.92 | 1.38 | 3.05 | 0.22 | 1.4 / 20.5 | 5.29 / 4.99 | 14.62 / 14.34 | 2.43 | 36.6 | 4.33 | 0.002 | {'tilt (Pi rule)': 9, 'gyro': 3, 'heading': 2} |

## Window 2 (2026-12-15 04:04:33): pitch targets {'v82a': 12.5, 'v82b': 12.5, 'v102': 8.7, 'v103': 7.0}, runner speed floors {'v102': {'rug': 0.213, 'hard': 0.2352}, 'v103': {'rug': 0.215, 'hard': 0.236}} m/s

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V82A w2 g0_69600k | 137.9 | 0.88 | 0.03 | 9.70 | 10.90 | 9.99 | 10.68 | 0.87 | 2.31 | 0.22 | 1.9 / 18.9 | 8.42 / 7.85 | 11.76 / 11.91 | 0.00 | 22.9 | 4.20 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 2, 'ended': 1} |
| V82B w2 g0_69200k | 118.5 | 0.84 | 0.03 | 9.20 | 10.73 | 9.64 | 11.30 | 0.85 | 2.23 | 0.14 | 4.5 / 18.7 | 9.29 / 7.65 | 12.81 / 12.28 | 0.00 | 21.0 | 4.33 | 0.000 | {'tilt (Pi rule)': 1, 'heading': 3, 'ended': 1} |
| V102 w2 g0_60000k | 74.1 | 0.47 | 0.16 | 10.76 | 22.01 | 13.10 | 8.97 | 1.08 | 2.88 | 0.23 | 1.1 / 19.0 | 4.00 / 3.99 | 13.67 / 13.48 | 4.71 | 37.0 | 3.97 | 0.001 | {'target jump > 0.12 rad': 7, 'tilt (Pi rule)': 2, 'heading': 5, 'gyro': 3} |
| V103 w2 g0_52000k | 54.9 | 0.44 | 0.47 | 11.47 | 22.74 | 10.51 | 6.89 | 1.61 | 3.31 | 0.20 | -9.9 / 15.6 | 5.01 / 5.26 | 14.78 / 14.57 | 2.43 | 34.2 | 4.38 | 0.002 | {'tilt (Pi rule)': 10, 'target jump > 0.12 rad': 1, 'gyro': 5, 'heading': 2} |
| V60.2 (parent) | 124.7 | 0.94 | 0.03 | 7.35 | 7.83 | 5.85 | 9.84 | 0.72 | 2.62 | 0.22 | 3.1 / 18.9 | 6.84 / 5.87 | 10.05 / 9.98 | 0.00 | 14.2 | 4.36 | 0.000 | {'tilt (Pi rule)': 1} |
| V81 w2 g1_58000k (ref) | 117.0 | 0.75 | 0.06 | 7.75 | 9.90 | 7.85 | 9.93 | 0.92 | 2.23 | 0.28 | 2.6 / 18.4 | 8.34 / 7.51 | 12.10 / 11.86 | 0.00 | 19.9 | 4.21 | 0.000 | {'tilt (Pi rule)': 1, 'target jump > 0.12 rad': 3, 'heading': 2, 'gyro': 1, 'ended': 1} |
| V101 w1 g0_48800k (ref) | 72.0 | 0.56 | 0.34 | 12.70 | 21.66 | 13.06 | 8.88 | 1.41 | 3.35 | 0.21 | -10.0 / 18.2 | 4.93 / 5.10 | 13.66 / 13.50 | 2.68 | 39.0 | 4.21 | 0.001 | {'tilt (Pi rule)': 7, 'gyro': 4, 'heading': 3} |
| V100 final g6_40972k (ref) | 68.7 | 0.56 | 0.38 | 12.63 | 21.67 | 14.15 | 9.92 | 1.38 | 3.05 | 0.22 | 1.4 / 20.5 | 5.29 / 4.99 | 14.62 / 14.34 | 2.43 | 36.6 | 4.33 | 0.002 | {'tilt (Pi rule)': 9, 'gyro': 3, 'heading': 2} |

## FINAL held-out evaluation (seeds 83500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 125.8 | 0.91 | 0.07 | 6.52 | 7.39 | 6.07 | 10.69 | 0.83 | 2.75 | 0.26 | -10.2 / 19.4 | 4.11 / 4.00 | 8.12 / 8.22 | 0.00 | 9.9 | 4.71 | 0.000 | {'tilt (Pi rule)': 4, 'gyro': 1, 'heading': 1} |
| V81 w2 g1_58000k (ref) | 135.9 | 0.78 | 0.04 | 7.95 | 9.92 | 7.56 | 10.07 | 0.95 | 2.46 | 0.32 | -9.8 / 17.5 | 6.30 / 5.83 | 11.33 / 11.12 | 0.00 | 16.6 | 4.46 | 0.000 | {'target jump > 0.12 rad': 9, 'tilt (Pi rule)': 2, 'heading': 1, 'gyro': 1, 'ended': 2} |
| V101 w1 g0_48800k (ref) | 63.6 | 0.50 | 0.35 | 11.84 | 21.02 | 10.83 | 8.61 | 1.56 | 3.91 | 0.20 | -11.0 / 19.7 | 4.48 / 4.04 | 11.97 / 12.28 | 0.00 | 34.4 | 4.12 | 0.001 | {'tilt (Pi rule)': 19, 'ended': 2, 'heading': 8, 'gyro': 5} |
| V100 final g6_40972k (ref) | 65.5 | 0.53 | 0.32 | 11.73 | 20.98 | 10.92 | 9.46 | 1.50 | 3.58 | 0.23 | -11.0 / 19.2 | 5.11 / 4.52 | 13.73 / 13.61 | 0.00 | 36.0 | 3.99 | 0.001 | {'tilt (Pi rule)': 17, 'heading': 9, 'gyro': 5, 'target jump > 0.12 rad': 1} |
| V82A w1 g0_63600k | 148.9 | 0.87 | 0.07 | 8.67 | 10.07 | 8.93 | 10.91 | 0.98 | 2.71 | 0.31 | -10.2 / 18.3 | 6.33 / 5.95 | 10.85 / 10.70 | 0.00 | 17.1 | 4.51 | 0.000 | {'tilt (Pi rule)': 3, 'heading': 1, 'gyro': 2, 'target jump > 0.12 rad': 2, 'ended': 1} |
| V82A w2 g0_69600k | 158.6 | 0.88 | 0.06 | 9.63 | 10.84 | 9.77 | 10.87 | 0.99 | 2.81 | 0.30 | -11.0 / 18.7 | 6.48 / 6.01 | 10.75 / 10.72 | 0.00 | 19.9 | 4.35 | 0.000 | {'tilt (Pi rule)': 4, 'heading': 3, 'ended': 1} |
| V82A final g0_76034k | 158.0 | 0.87 | 0.04 | 9.46 | 10.83 | 9.75 | 11.26 | 0.95 | 2.68 | 0.31 | -10.0 / 20.0 | 6.38 / 6.07 | 11.22 / 11.12 | 0.00 | 20.3 | 4.36 | 0.000 | {'tilt (Pi rule)': 3, 'heading': 5, 'ended': 1} |
| V82B w1 g0_63200k | 121.6 | 0.88 | 0.06 | 8.90 | 10.12 | 8.92 | 10.37 | 0.99 | 2.63 | 0.10 | -9.9 / 17.3 | 7.12 / 6.59 | 11.43 / 11.18 | 0.00 | 17.9 | 4.44 | 0.000 | {'tilt (Pi rule)': 3, 'heading': 2, 'gyro': 1, 'ended': 1, 'target jump > 0.12 rad': 1} |
| V82B w2 g0_69200k | 140.3 | 0.90 | 0.07 | 9.54 | 10.62 | 9.89 | 11.64 | 0.93 | 2.13 | 0.18 | -10.1 / 19.3 | 6.68 / 6.32 | 11.40 / 11.27 | 0.00 | 18.5 | 4.47 | 0.000 | {'tilt (Pi rule)': 3, 'heading': 1, 'gyro': 2, 'ended': 1} |
| V82B final g0_75949k | 152.8 | 0.93 | 0.06 | 9.46 | 10.28 | 9.82 | 12.28 | 0.90 | 2.06 | 0.24 | -10.0 / 19.1 | 5.42 / 5.38 | 10.18 / 10.21 | 0.00 | 16.6 | 4.59 | 0.000 | {'gyro': 2, 'ended': 1, 'tilt (Pi rule)': 2} |
| V102 w1 g0_54000k | 73.5 | 0.57 | 0.31 | 12.46 | 20.81 | 12.82 | 9.02 | 1.36 | 2.88 | 0.26 | -11.0 / 18.3 | 4.55 / 3.95 | 12.65 / 12.47 | 0.06 | 31.7 | 4.17 | 0.001 | {'tilt (Pi rule)': 16, 'gyro': 5, 'heading': 3, 'ended': 1, 'target jump > 0.12 rad': 4} |
| V102 w2 g0_60000k | 76.2 | 0.57 | 0.28 | 13.57 | 21.54 | 13.78 | 8.76 | 1.25 | 3.22 | 0.23 | -10.6 / 17.8 | 4.24 / 3.73 | 12.87 / 12.77 | 0.27 | 35.1 | 4.07 | 0.001 | {'tilt (Pi rule)': 12, 'target jump > 0.12 rad': 6, 'gyro': 7, 'heading': 4} |
| V102 final g0_66476k | 86.4 | 0.69 | 0.24 | 14.45 | 20.09 | 12.91 | 8.24 | 1.37 | 3.76 | 0.27 | -10.1 / 20.9 | 4.22 / 3.94 | 12.32 / 12.30 | 0.06 | 34.6 | 3.93 | 0.001 | {'tilt (Pi rule)': 13, 'target jump > 0.12 rad': 1, 'heading': 2, 'gyro': 3, 'ended': 2} |
| V103 w1 g0_46400k | 71.8 | 0.54 | 0.32 | 12.89 | 21.89 | 11.17 | 8.36 | 1.52 | 3.72 | 0.19 | -10.4 / 19.6 | 4.90 / 4.51 | 13.28 / 13.28 | 0.00 | 35.8 | 4.10 | 0.001 | {'tilt (Pi rule)': 14, 'target jump > 0.12 rad': 2, 'heading': 6, 'gyro': 8, 'ended': 1} |
| V103 w2 g0_52000k | 71.8 | 0.56 | 0.34 | 12.88 | 21.89 | 10.73 | 7.88 | 1.44 | 3.21 | 0.22 | -10.4 / 18.1 | 5.04 / 4.51 | 13.25 / 13.28 | 0.00 | 35.3 | 4.07 | 0.001 | {'tilt (Pi rule)': 17, 'target jump > 0.12 rad': 2, 'heading': 5, 'gyro': 6} |
| V103 final g0_58603k | 76.8 | 0.59 | 0.29 | 13.66 | 21.66 | 14.01 | 8.00 | 1.45 | 3.22 | 0.20 | -9.8 / 19.1 | 4.75 / 4.33 | 13.44 / 13.33 | 0.00 | 34.6 | 4.12 | 0.001 | {'target jump > 0.12 rad': 4, 'tilt (Pi rule)': 14, 'gyro': 6, 'heading': 3, 'ended': 1} |

### Per surface (cm/s, good, share 9-11, lift L / R)

| model | fric8|30s | high|30s | parquet|30s | rug|30s | rug|60s |
|---|---|---|---|---|---|
| V60.2 (parent) | 8.4 / 0.92 / 0.35 / 8.7-7.3 | 5.1 / 0.92 / 0.38 / 1.2-0.9 | 7.0 / 0.83 / 0.22 / 10.8-11.5 | 6.1 / 0.96 / 0.21 / 2.3-2.4 | 6.5 / 0.88 / 0.16 / 2.8-2.6 |
| V81 w2 g1_58000k (ref) | 9.9 / 0.92 / 0.44 / 10.6-9.2 | 8.8 / 0.92 / 0.34 / 2.3-2.5 | 6.2 / 0.58 / 0.34 / 12.9-12.7 | 7.6 / 0.75 / 0.25 / 4.7-4.4 | 7.6 / 0.75 / 0.28 / 5.3-3.9 |
| V101 w1 g0_48800k (ref) | 18.8 / 0.75 / 0.22 / 7.2-5.5 | 10.2 / 0.50 / 0.21 / 1.9-2.0 | 4.1 / 0.08 / 0.25 / 10.5-12.1 | 10.8 / 0.46 / 0.15 / 3.8-3.4 | 18.3 / 0.88 / 0.23 / 3.2-2.8 |
| V100 final g6_40972k (ref) | 20.4 / 0.92 / 0.24 / 7.9-6.4 | 9.8 / 0.42 / 0.32 / 1.8-1.5 | 5.7 / 0.17 / 0.24 / 9.4-10.8 | 10.9 / 0.54 / 0.18 / 4.1-3.6 | 13.1 / 0.62 / 0.13 / 4.0-3.5 |
| V82A w1 g0_63600k | 10.4 / 1.00 / 0.21 / 10.8-9.7 | 9.7 / 1.00 / 0.43 / 2.5-2.4 | 5.2 / 0.50 / 0.41 / 12.6-13.2 | 8.9 / 0.92 / 0.27 / 5.0-4.8 | 8.9 / 0.88 / 0.28 / 5.9-4.8 |
| V82A w2 g0_69600k | 11.2 / 1.00 / 0.21 / 10.5-9.5 | 10.4 / 1.00 / 0.41 / 2.2-2.2 | 6.9 / 0.67 / 0.43 / 13.8-13.9 | 9.8 / 0.88 / 0.25 / 4.7-4.6 | 9.8 / 0.88 / 0.26 / 5.9-4.3 |
| V82A final g0_76034k | 11.1 / 1.00 / 0.24 / 10.8-9.6 | 10.4 / 1.00 / 0.43 / 2.3-2.3 | 6.2 / 0.50 / 0.41 / 12.9-14.4 | 9.8 / 0.92 / 0.25 / 4.7-4.6 | 9.5 / 0.88 / 0.30 / 5.9-4.3 |
| V82B w1 g0_63200k | 10.2 / 0.92 / 0.06 / 11.6-10.0 | 9.6 / 1.00 / 0.13 / 2.7-2.8 | 6.8 / 0.67 / 0.13 / 13.7-13.6 | 8.9 / 0.92 / 0.10 / 5.6-5.3 | 8.9 / 0.88 / 0.07 / 6.8-5.4 |
| V82B w2 g0_69200k | 10.2 / 0.92 / 0.07 / 11.6-9.8 | 10.1 / 1.00 / 0.22 / 2.4-2.2 | 6.9 / 0.67 / 0.24 / 13.5-13.2 | 9.9 / 0.92 / 0.18 / 5.1-5.2 | 10.5 / 1.00 / 0.20 / 6.1-5.5 |
| V82B final g0_75949k | 10.0 / 0.92 / 0.10 / 10.1-8.9 | 9.7 / 1.00 / 0.33 / 1.6-1.7 | 7.4 / 0.75 / 0.29 / 11.4-12.2 | 9.8 / 1.00 / 0.24 / 3.9-4.0 | 10.2 / 0.88 / 0.26 / 4.7-4.2 |
| V102 w1 g0_54000k | 14.6 / 0.67 / 0.33 / 8.2-6.4 | 9.7 / 0.42 / 0.28 / 1.7-1.7 | 8.6 / 0.33 / 0.32 / 9.2-9.4 | 12.8 / 0.62 / 0.20 / 3.3-2.9 | 18.1 / 0.88 / 0.26 / 3.2-2.5 |
| V102 w2 g0_60000k | 16.5 / 0.67 / 0.28 / 6.2-4.6 | 13.9 / 0.58 / 0.21 / 2.3-2.5 | 6.5 / 0.17 / 0.28 / 9.3-10.2 | 13.8 / 0.62 / 0.18 / 3.6-3.0 | 18.7 / 0.88 / 0.27 / 3.5-2.7 |
| V102 final g0_66476k | 18.4 / 0.83 / 0.32 / 6.3-5.2 | 15.5 / 0.83 / 0.28 / 1.7-1.6 | 10.2 / 0.33 / 0.33 / 9.0-9.9 | 12.9 / 0.67 / 0.23 / 4.0-3.6 | 17.9 / 0.88 / 0.24 / 2.6-2.2 |
| V103 w1 g0_46400k | 20.3 / 0.83 / 0.21 / 6.7-5.6 | 13.0 / 0.58 / 0.19 / 2.5-2.3 | 6.2 / 0.17 / 0.34 / 9.1-11.2 | 11.2 / 0.50 / 0.10 / 4.2-3.2 | 16.6 / 0.75 / 0.21 / 4.2-4.1 |
| V103 w2 g0_52000k | 19.8 / 0.83 / 0.23 / 7.4-5.9 | 13.0 / 0.58 / 0.25 / 2.5-2.3 | 5.9 / 0.25 / 0.42 / 9.3-11.7 | 10.7 / 0.46 / 0.13 / 3.9-3.0 | 19.1 / 0.88 / 0.22 / 4.6-4.0 |
| V103 final g0_58603k | 18.9 / 0.75 / 0.23 / 7.1-6.0 | 14.0 / 0.67 / 0.21 / 2.6-2.4 | 4.0 / 0.08 / 0.25 / 11.4-14.8 | 14.0 / 0.62 / 0.13 / 3.3-2.8 | 18.9 / 0.88 / 0.25 / 4.7-3.8 |

## Events

- v82a 2026-12-14 21:21:17: start initial: continue the chosen parent gen 0 from g1_58000k
- v82b 2026-12-14 21:21:17: start initial: continue the chosen parent gen 0 from g1_58000k
- v102 2026-12-14 21:21:17: start initial: continue the chosen parent gen 0 from g0_48800k
- v103 2026-12-14 21:21:17: start initial: continue the chosen parent gen 0 from g6_40972k
- 2026-12-14 21:41:19 v82a reward cfg: pitch target T 10.0 -> 10.5 (goal 12.5, IMU frame)
- 2026-12-14 21:41:19 v82b reward cfg: pitch target T 10.0 -> 10.5 (goal 14.5, IMU frame)
- 2026-12-14 21:41:19 v103 reward cfg: pitch target T_R 9.0 -> 8.5 (goal 7.0, IMU frame)
- 2026-12-14 22:01:21 v82a reward cfg: pitch target T 10.5 -> 11.0 (goal 12.5, IMU frame)
- 2026-12-14 22:01:21 v82b reward cfg: pitch target T 10.5 -> 11.0 (goal 14.5, IMU frame)
- 2026-12-14 22:01:21 v103 reward cfg: pitch target T_R 8.5 -> 8.0 (goal 7.0, IMU frame)
- 2026-12-14 22:21:23 v82a reward cfg: pitch target T 11.0 -> 11.5 (goal 12.5, IMU frame)
- 2026-12-14 22:21:23 v82b reward cfg: pitch target T 11.0 -> 11.5 (goal 14.5, IMU frame)
- 2026-12-14 22:21:23 v103 reward cfg: pitch target T_R 8.0 -> 7.5 (goal 7.0, IMU frame)
- 2026-12-14 22:21:23 v103 reward cfg: speed floor v_tgt {'rug': 0.2029, 'hard': 0.2209} -> {'rug': 0.2029, 'hard': 0.2246} (raised to the training median speed per class)
- 2026-12-14 22:41:24 v82a reward cfg: pitch target T 11.5 -> 11.75 (goal 12.5, IMU frame)
- 2026-12-14 22:41:24 v82b reward cfg: pitch target T 11.5 -> 11.75 (goal 14.5, IMU frame)
- 2026-12-14 22:41:24 v103 reward cfg: pitch target T_R 7.5 -> 7.0 (goal 7.0, IMU frame)
- 2026-12-14 22:51:25 v103 reward cfg: speed floor v_tgt {'rug': 0.2029, 'hard': 0.2246} -> {'rug': 0.2029, 'hard': 0.2254} (raised to the training median speed per class)
- 2026-12-14 23:01:26 v82a reward cfg: pitch target T 11.75 -> 12.0 (goal 12.5, IMU frame)
- 2026-12-14 23:01:26 v82b reward cfg: pitch target T 11.75 -> 12.0 (goal 14.5, IMU frame)
- 2026-12-14 23:21:27 v82a reward cfg: pitch target T 12.0 -> 12.25 (goal 12.5, IMU frame)
- 2026-12-14 23:21:27 v82b reward cfg: pitch target T 12.0 -> 12.25 (goal 14.5, IMU frame)
- 2026-12-14 23:21:27 v102 reward cfg: speed floor v_tgt {'rug': 0.2101, 'hard': 0.2291} -> {'rug': 0.2108, 'hard': 0.2291} (raised to the training median speed per class)
- 2026-12-14 23:41:29 v82a reward cfg: pitch target T 12.25 -> 12.5 (goal 12.5, IMU frame)
- 2026-12-14 23:41:29 v82b reward cfg: pitch target T 12.25 -> 12.5 (goal 12.5, IMU frame)
- 2026-12-14 23:51:30 v103 reward cfg: speed floor v_tgt {'rug': 0.2029, 'hard': 0.2254} -> {'rug': 0.2029, 'hard': 0.2265} (raised to the training median speed per class)
- 2026-12-15 00:21:32 v103 reward cfg: speed floor v_tgt {'rug': 0.2029, 'hard': 0.2265} -> {'rug': 0.215, 'hard': 0.2305} (raised to the training median speed per class)
- 2026-12-15 01:24:24 v103 reward cfg: speed floor v_tgt {'rug': 0.215, 'hard': 0.2305} -> {'rug': 0.215, 'hard': 0.2343} (raised to the training median speed per class)
- 2026-12-15 02:24:29 v102 reward cfg: speed floor v_tgt {'rug': 0.2108, 'hard': 0.2291} -> {'rug': 0.213, 'hard': 0.2291} (raised to the training median speed per class)
- 2026-12-15 02:54:31 v103 reward cfg: speed floor v_tgt {'rug': 0.215, 'hard': 0.2343} -> {'rug': 0.215, 'hard': 0.2358} (raised to the training median speed per class)
- 2026-12-15 03:24:34 v103 reward cfg: speed floor v_tgt {'rug': 0.215, 'hard': 0.2358} -> {'rug': 0.215, 'hard': 0.236} (raised to the training median speed per class)
- 2026-12-15 03:54:36 v102 reward cfg: speed floor v_tgt {'rug': 0.213, 'hard': 0.2291} -> {'rug': 0.213, 'hard': 0.2352} (raised to the training median speed per class)
- 2026-12-15 04:15:04 v82b reward cfg: pitch target T 12.5 -> 12.75 (goal 13.5, IMU frame)
- 2026-12-15 04:35:06 v82b reward cfg: pitch target T 12.75 -> 13.0 (goal 13.5, IMU frame)
- 2026-12-15 04:55:08 v82b reward cfg: pitch target T 13.0 -> 13.25 (goal 13.5, IMU frame)
- 2026-12-15 05:15:10 v82b reward cfg: pitch target T 13.25 -> 13.5 (goal 13.5, IMU frame)
- 2026-12-15 05:25:11 v103 reward cfg: speed floor v_tgt {'rug': 0.215, 'hard': 0.236} -> {'rug': 0.215, 'hard': 0.2373} (raised to the training median speed per class)
- 2026-12-15 05:55:13 v103 reward cfg: speed floor v_tgt {'rug': 0.215, 'hard': 0.2373} -> {'rug': 0.2158, 'hard': 0.2373} (raised to the training median speed per class)
