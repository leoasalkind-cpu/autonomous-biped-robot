# V7 baseline: frozen V06-B3-A on the 1.806 kg simulation (before training; V7 = V06 here)

## Native V06 ramp: 0 -> 0.070 m/s at 0.014 m/s^2, 10 s

| metric | V06 @ 1.806 kg | V06 @ 1.711 kg | 1.806 - 1.711 (95 % CI) |
|---|---|---|---|
| good forward walking | 82 % | 86 % | -0.042 [-0.082, -0.001] |
| walk score | 0.62 | 0.71 | -0.085 [-0.140, -0.031] |
| sim stops (falls) | 14 % | 11 % | +0.021 [-0.008, +0.050] |
| Pi floor-limit trips | 0 % | 2 % | -0.021 [-0.050, +0.008] |
| fwd pitch, first 2 steps [deg] | 3.04 | 3.15 | -0.109 [-0.318, +0.100] |
| back pitch, first 2 steps [deg] | -3.19 | -3.15 | -0.036 [-0.307, +0.235] |
| fwd pitch 0-3 s [deg] | 3.93 | 4.18 | -0.253 [-0.372, -0.135] |
| back pitch 0-3 s [deg] | -4.46 | -4.59 | +0.129 [+0.024, +0.235] |
| peak pitch rate, 2 steps [deg/s] | 33.62 | 34.20 | -0.582 [-1.517, +0.353] |
| first lift [s] | 0.55 | 0.60 | -0.008 [-0.035, +0.019] |
| swing clearance, 2 steps [mm] | 6.44 | 6.58 | -0.145 [-0.681, +0.391] |
| swing clearance, all [mm] | 7.52 | 8.18 | -0.657 [-0.848, -0.467] |
| shuffled swings (< 3 mm) | 13 % | 11 % | +0.030 [+0.014, +0.045] |
| toe drag, 2 steps [s] | 0.14 | 0.15 | -0.008 [-0.018, +0.002] |
| toe drag share of time | 12 % | 9 % | +0.024 [+0.021, +0.028] |
| cmd - measured RMS, 2 steps [deg] | 3.19 | 3.14 | +0.042 [+0.019, +0.065] |
| cmd - measured RMS [deg] | 3.71 | 3.68 | +0.027 [+0.013, +0.041] |
| forward travel | 564 mm | 584 mm | -0.020 [-0.034, -0.006] |
| travel / commanded (whole profile) | 1.07 | 1.11 | -0.038 [-0.064, -0.012] |
| cruise speed 6-10 s [m/s] | 0.0766 | 0.0770 | -0.001 [-0.003, +0.000] |

Episodes: 96 at 1.806 kg, 96 at 1.711 kg (unstandable starts dropped: 0 / 0). Stop reasons at 1.806 kg: {'gyro': 3, 'heading': 2, 'tilt': 8}.

## Pi trial replay: 0 -> 0.025 m/s at 0.010 m/s^2, 5 s

| metric | V06 @ 1.806 kg | V06 @ 1.711 kg | Goal V2 @ 1.806 kg | 1.806 - 1.711 (95 % CI) | Goal V2 - V06 (95 % CI) |
|---|---|---|---|---|---|
| good forward walking | 85 % | 90 % | 78 % | -0.042 [-0.099, +0.016] | -0.073 [-0.125, -0.021] |
| walk score | 0.71 | 0.80 | 0.49 | -0.095 [-0.163, -0.027] | -0.217 [-0.350, -0.085] |
| sim stops (falls) | 8 % | 6 % | 19 % | +0.021 [-0.008, +0.050] | +0.104 [+0.043, +0.166] |
| Pi floor-limit trips | 0 % | 0 % | 7 % | +0.000 [+0.000, +0.000] | +0.073 [+0.021, +0.125] |
| fwd pitch, first 2 steps [deg] | 3.02 | 3.13 | 3.69 | -0.112 [-0.320, +0.097] | +0.677 [+0.306, +1.049] |
| back pitch, first 2 steps [deg] | -3.21 | -3.22 | -4.06 | +0.009 [-0.281, +0.300] | -0.849 [-1.193, -0.504] |
| fwd pitch 0-3 s [deg] | 3.93 | 4.18 | 4.36 | -0.252 [-0.356, -0.148] | +0.431 [+0.180, +0.682] |
| back pitch 0-3 s [deg] | -4.45 | -4.59 | -4.86 | +0.144 [+0.034, +0.255] | -0.414 [-0.599, -0.228] |
| peak pitch rate, 2 steps [deg/s] | 33.55 | 34.48 | 42.87 | -0.928 [-1.853, -0.003] | +9.319 [+7.256, +11.383] |
| first lift [s] | 0.55 | 0.60 | 0.45 | -0.012 [-0.040, +0.016] | -0.082 [-0.118, -0.045] |
| swing clearance, 2 steps [mm] | 6.38 | 6.60 | 6.78 | -0.224 [-0.767, +0.319] | +0.399 [-0.156, +0.953] |
| swing clearance, all [mm] | 7.34 | 8.17 | 7.95 | -0.837 [-1.064, -0.611] | +0.617 [+0.377, +0.858] |
| shuffled swings (< 3 mm) | 17 % | 11 % | 15 % | +0.060 [+0.027, +0.094] | -0.015 [-0.039, +0.010] |
| toe drag, 2 steps [s] | 0.14 | 0.15 | 0.13 | -0.010 [-0.019, -0.001] | -0.014 [-0.029, +0.001] |
| toe drag share of time | 9 % | 8 % | 10 % | +0.013 [+0.009, +0.017] | +0.005 [-0.002, +0.012] |
| cmd - measured RMS, 2 steps [deg] | 3.18 | 3.14 | 3.40 | +0.041 [+0.019, +0.063] | +0.225 [+0.190, +0.261] |
| cmd - measured RMS [deg] | 3.38 | 3.36 | 3.56 | +0.025 [+0.011, +0.039] | +0.172 [+0.151, +0.193] |
| forward travel | 150 mm | 156 mm | 135 mm | -0.006 [-0.011, -0.001] | -0.016 [-0.022, -0.009] |
| travel / commanded (whole profile) | 1.60 | 1.67 | 1.44 | -0.064 [-0.118, -0.009] | -0.167 [-0.237, -0.098] |

Episodes: 96 at 1.806 kg, 96 at 1.711 kg (unstandable starts dropped: 0 / 0). Stop reasons at 1.806 kg: {'heading': 2, 'tilt': 6}.

## Physical anchor: Goal V2 on the floor vs simulated Goal V2 (Pi profile, 1.806 kg)

| | forward pitch peak 0-3 s | at | backward pitch peak 0-3 s | at | cmd - read-back RMS |
|---|---|---|---|---|---|
| robot, ppo_floor_20261127_175745.json (Goal V2, 0.025 m/s) | +13.3 deg | 0.92 s | -5.4 deg | 1.90 s | 3.74 deg |
| simulation, mean (p10..p90) of 96 | +8.1 (5.0..11.2) | 0.57 s | -1.0 (-4.0..0.0) | 0.35 s | 4.41 deg |

