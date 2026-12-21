# V63 forward pitch 10 / 11 deg with foot-clearance preservation, from V60.2 (12-13, simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9, verified). Training env = V60.2's own + the measured Pi servo bus (one controller). Pitch: robot-equivalent x = sim pitch + 3.2 + 2.59 deg (V60.2 reads its physical ~10 deg on the rug), penalty lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, lambda = 0.578. Clearance: per-foot running means vs V60.2 (same surface class), lambda_clear 7.37 per step (= 0.578 per tick per mm^2 sustained), + streak / premature contact / asymmetry / high-step / drag / flight terms.

Started 2026-12-13 00:52:08; training deadline 03:12.

| arm | target | best | training: pitch (robot eq.) | rug | abs err | lift L / R mm | apex L / R mm | low-step share | completed | rug dist m | entropy | KL | expl. var | dev from anchor deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v63_1_pitch_10 | 10 | g0_5200k | 9.7 | 9.4 | 1.65 | 8.2 / 7.8 | 9.8 / 10.1 | 0.58 | 0.90 | 1.77 | -7.88 | 0.0040 | 0.93 | 0.75 |
| v63_2_pitch_11 | 11 | g0_5427k | 9.8 | 9.8 | 1.78 | 6.6 / 6.7 | 9.2 / 8.9 | 0.69 | 0.89 | 1.71 | -8.29 | 0.0047 | 0.90 | 0.81 |

## Rounds (candidate / best-so-far, same seeds; V60.2 on the same seeds is the clearance reference)

| arm | round | candidate | steps | score cand / best | pitch | abs err | good | cm/s | falls | lift L/R (V60.2) | apex L/R (V60.2) | push rec. | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v63_1_pitch_10 | 1 | g0_2000k | 2.00M | 92.6 / 89.2 | 10.5 / 10.5 | 1.83 / 1.81 | 0.90 / 0.90 | 7.25 / 6.75 | 0.04 / 0.04 | 4.9/4.8 (4.7/4.7) | 9.1/9.1 (8.7/8.8) | 0.92 / 0.92 | promote |
| v63_1_pitch_10 | 2 | g0_3600k | 3.60M | 107.4 / 108.1 | 10.6 / 10.4 | 2.53 / 2.45 | 1.00 / 1.00 | 8.08 / 7.91 | 0.00 / 0.00 | 4.9/5.2 (4.6/5.0) | 9.0/9.0 (8.4/8.4) | 1.00 / 1.00 | keep |
| v63_1_pitch_10 | 3 | g0_5200k | 5.20M | 101.4 / 88.1 | 10.1 / 10.2 | 2.43 / 2.39 | 0.96 / 0.90 | 8.35 / 7.39 | 0.00 / 0.02 | 5.4/5.4 (4.9/5.0) | 9.3/9.3 (8.7/8.6) | 1.00 / 0.92 | promote |
| v63_1_pitch_10 | 4 | g0_5421k | 5.42M | 96.1 / 97.8 | 10.0 / 10.2 | 2.10 / 2.02 | 0.92 / 0.92 | 7.87 / 8.04 | 0.04 / 0.04 | 5.4/5.8 (4.9/5.2) | 8.9/9.4 (8.2/8.7) | 1.00 / 1.00 | keep |
| v63_2_pitch_11 | 1 | g0_2000k | 2.00M | 95.3 / 89.2 | 10.7 / 10.5 | 1.80 / 1.80 | 0.90 / 0.90 | 7.58 / 6.75 | 0.04 / 0.04 | 4.8/4.8 (4.7/4.7) | 9.6/9.6 (8.7/8.8) | 0.83 / 0.92 | promote |
| v63_2_pitch_11 | 2 | g0_3600k | 3.60M | 110.7 / 110.0 | 10.9 / 10.7 | 2.64 / 2.54 | 1.00 / 1.00 | 8.46 / 8.38 | 0.00 / 0.00 | 4.8/5.2 (4.6/5.0) | 9.3/9.4 (8.4/8.4) | 1.00 / 1.00 | promote |
| v63_2_pitch_11 | 3 | g0_5200k | 5.20M | 94.1 / 92.2 | 10.6 / 10.6 | 2.55 / 2.58 | 0.92 / 0.90 | 7.91 / 7.88 | 0.00 / 0.00 | 5.4/5.2 (4.9/5.0) | 9.5/9.4 (8.7/8.6) | 0.92 / 0.92 | promote |
| v63_2_pitch_11 | 4 | g0_5427k | 5.43M | 97.9 / 95.4 | 10.7 / 10.6 | 2.19 / 2.21 | 0.92 / 0.92 | 7.80 / 7.71 | 0.02 / 0.04 | 5.1/5.3 (4.9/5.2) | 9.1/9.5 (8.2/8.7) | 1.00 / 1.00 | promote |

## FINAL held-out evaluation (seeds 65500000+, never used in training or selection; harness: Pi bus A, Pi protections, 1.839 kg)

Pitch = robot-equivalent (harness sim + 3.2 + 2.24, V60.2 calibrated to its physical ~10 deg on the rug); raw_mean = the V62-comparable harness value. Steady state = after 3 s. Pitch-error columns vs each model's own target (V60.2 / V62 vs 10 deg).

### All 30 s walks without pushes (rug, parquet, friction 8, high friction, weak-right robot on rug)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 10.40 | 10.40 | 0.85 | 2.11 | 1.85 | 2.03 | 0.17 | 0.34 | 0.62 | 2.63 | 20.16 | 0.03 | 0.00 | 0.00 | 8.16 |
| V63.2 (11 deg) | None | 10.84 | 10.84 | 0.82 | 2.25 | 1.95 | 2.11 | 0.16 | 0.31 | 0.59 | 3.57 | 20.68 | 0.05 | 0.01 | 0.00 | 8.60 |
| V60.2 (parent) | None | 10.30 | 10.30 | 0.76 | 2.14 | 1.83 | 1.98 | 0.17 | 0.34 | 0.62 | 3.00 | 18.89 | 0.02 | 0.00 | 0.00 | 8.06 |
| V62.1 (13 deg) | None | 12.06 | 12.05 | 0.77 | 2.06 | 2.47 | 2.60 | 0.12 | 0.24 | 0.46 | 5.34 | 20.97 | 0.10 | 0.01 | 0.00 | 9.82 |
| V62.2 (14 deg) | None | 12.30 | 12.30 | 0.75 | 2.06 | 2.63 | 2.74 | 0.10 | 0.22 | 0.43 | 5.47 | 19.87 | 0.12 | 0.01 | 0.00 | 10.06 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 79.0 | PASS (0.00 mm) | 0.91 | 0.91 | 0.91 | 2.20 | 7.33 | 8.30 | 0.00 | 0.02 | 0.00 | 0.03 | 4.24 | 12.80 | 8.78 | 6.15 | 3.24 | 1.64 |
| V63.2 (11 deg) | 66.6 | FAIL (0.12 mm) | 0.84 | 0.86 | 0.84 | 2.11 | 7.03 | 8.30 | 0.00 | 0.01 | 0.00 | 0.01 | 4.44 | 13.05 | 9.50 | 7.94 | 3.21 | 1.63 |
| V60.2 (parent) | 66.8 | PASS (0.00 mm) | 0.89 | 0.89 | 0.91 | 1.89 | 6.30 | 7.18 | 0.00 | 0.01 | 0.00 | 0.01 | 4.27 | 11.73 | 12.70 | 7.68 | 3.05 | 1.53 |
| V62.1 (13 deg) | 30.3 | FAIL (1.23 mm) | 0.88 | 0.88 | 0.89 | 2.08 | 6.95 | 7.99 | 0.02 | 0.00 | 0.00 | 0.00 | 4.54 | 13.67 | 10.05 | 8.03 | 3.17 | 1.57 |
| V62.2 (14 deg) | 18.7 | FAIL (1.26 mm) | 0.81 | 0.82 | 0.84 | 1.89 | 6.31 | 7.53 | 0.03 | 0.00 | 0.00 | 0.02 | 4.55 | 14.36 | 10.38 | 9.06 | 3.10 | 1.56 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 4.40 / 2.79 / 0.00 / 11.57 | 8.97 / 7.38 / 3.65 / 17.23 | 0.070 | 6218 | 12.5 | 4.55 | 24.6 |
| V63.1 (10 deg) | right | 4.82 / 3.30 / 0.00 / 12.66 | 9.13 / 7.36 / 3.33 / 17.75 | 0.081 | 6100 | 12.5 | 4.55 | 24.6 |
| V63.2 (11 deg) | left | 4.21 / 2.22 / 0.00 / 11.34 | 9.19 / 7.65 / 3.69 / 17.61 | 0.062 | 6083 | 12.1 | 4.56 | 24.6 |
| V63.2 (11 deg) | right | 4.58 / 2.90 / 0.00 / 12.34 | 9.27 / 7.38 / 3.56 / 18.01 | 0.067 | 5978 | 12.1 | 4.56 | 24.6 |
| V60.2 (parent) | left | 4.33 / 3.07 / 0.00 / 10.76 | 8.51 / 7.05 / 3.07 / 16.75 | 0.095 | 6153 | 10.0 | 4.52 | 23.7 |
| V60.2 (parent) | right | 4.50 / 3.23 / 0.00 / 12.02 | 8.44 / 6.48 / 2.78 / 17.25 | 0.117 | 6206 | 10.0 | 4.52 | 23.7 |
| V62.1 (13 deg) | left | 3.61 / 1.37 / 0.00 / 10.15 | 8.94 / 7.34 / 3.55 / 17.14 | 0.068 | 6308 | 11.4 | 4.64 | 25.0 |
| V62.1 (13 deg) | right | 3.99 / 2.04 / 0.00 / 11.18 | 8.96 / 7.10 / 3.30 / 17.41 | 0.078 | 6192 | 11.4 | 4.64 | 25.0 |
| V62.2 (14 deg) | left | 3.59 / 1.45 / 0.00 / 9.94 | 8.83 / 7.47 / 3.34 / 16.98 | 0.081 | 6033 | 10.5 | 4.58 | 25.0 |
| V62.2 (14 deg) | right | 3.98 / 2.15 / 0.00 / 11.28 | 8.80 / 6.86 / 2.90 / 17.22 | 0.108 | 5937 | 10.5 | 4.58 | 25.0 |

### Rug, 30 s

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 10.10 | 10.10 | 0.88 | 2.01 | 1.71 | 1.90 | 0.19 | 0.38 | 0.70 | 2.63 | 20.16 | 0.03 | 0.01 | 0.00 | 7.86 |
| V63.2 (11 deg) | None | 10.44 | 10.44 | 0.82 | 2.22 | 1.89 | 2.06 | 0.18 | 0.36 | 0.66 | 3.57 | 20.68 | 0.03 | 0.01 | 0.00 | 8.20 |
| V60.2 (parent) | None | 9.97 | 9.97 | 0.72 | 2.17 | 1.76 | 1.90 | 0.19 | 0.38 | 0.68 | 3.00 | 18.89 | 0.02 | 0.00 | 0.00 | 7.73 |
| V62.1 (13 deg) | None | 11.73 | 11.74 | 0.75 | 2.11 | 2.36 | 2.49 | 0.10 | 0.21 | 0.46 | 5.69 | 20.97 | 0.06 | 0.02 | 0.00 | 9.49 |
| V62.2 (14 deg) | None | 11.83 | 11.82 | 0.68 | 1.95 | 2.37 | 2.48 | 0.08 | 0.19 | 0.44 | 5.47 | 17.48 | 0.04 | 0.00 | 0.00 | 9.59 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 67.1 | PASS (0.00 mm) | 0.84 | 0.84 | 0.84 | 2.04 | 6.79 | 8.26 | 0.00 | 0.06 | 0.00 | 0.09 | 3.40 | 12.50 | 10.10 | 7.39 | 3.16 | 1.61 |
| V63.2 (11 deg) | 53.4 | FAIL (0.36 mm) | 0.81 | 0.84 | 0.81 | 1.97 | 6.56 | 8.06 | 0.00 | 0.03 | 0.00 | 0.03 | 3.86 | 12.64 | 9.87 | 9.28 | 3.12 | 1.59 |
| V60.2 (parent) | 65.1 | PASS (0.00 mm) | 0.88 | 0.88 | 0.88 | 1.76 | 5.86 | 6.88 | 0.00 | 0.03 | 0.00 | 0.03 | 3.61 | 11.29 | 12.02 | 9.91 | 2.96 | 1.47 |
| V62.1 (13 deg) | 14.2 | FAIL (1.62 mm) | 0.84 | 0.84 | 0.84 | 1.93 | 6.44 | 7.72 | 0.03 | 0.00 | 0.00 | 0.00 | 4.16 | 13.53 | 10.05 | 9.97 | 3.08 | 1.52 |
| V62.2 (14 deg) | -0.7 | FAIL (1.70 mm) | 0.78 | 0.78 | 0.78 | 1.68 | 5.59 | 7.18 | 0.06 | 0.00 | 0.00 | 0.06 | 4.16 | 14.19 | 10.89 | 10.82 | 3.03 | 1.51 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 3.64 / 2.42 / 0.00 / 9.25 | 6.68 / 6.49 / 4.26 / 9.53 | 0.027 | 1996 | 10.6 | 4.45 | 24.1 |
| V63.1 (10 deg) | right | 3.01 / 1.83 / 0.00 / 7.85 | 6.47 / 6.29 / 3.83 / 9.73 | 0.051 | 1894 | 10.6 | 4.45 | 24.1 |
| V63.2 (11 deg) | left | 3.34 / 1.90 / 0.00 / 8.88 | 6.80 / 6.68 / 4.09 / 9.71 | 0.036 | 1999 | 10.1 | 4.53 | 24.3 |
| V63.2 (11 deg) | right | 2.57 / 1.09 / 0.00 / 7.23 | 6.40 / 6.20 / 3.80 / 9.59 | 0.047 | 1951 | 10.1 | 4.53 | 24.3 |
| V60.2 (parent) | left | 3.64 / 3.10 / 0.00 / 8.74 | 5.98 / 5.89 / 3.32 / 8.77 | 0.074 | 2057 | 7.8 | 4.54 | 23.4 |
| V60.2 (parent) | right | 2.63 / 1.38 / 0.00 / 7.00 | 5.56 / 5.37 / 3.13 / 8.68 | 0.090 | 2057 | 7.8 | 4.54 | 23.4 |
| V62.1 (13 deg) | left | 2.62 / 0.95 / 0.00 / 7.69 | 6.40 / 6.34 / 3.76 / 9.17 | 0.041 | 2109 | 9.4 | 4.72 | 24.7 |
| V62.1 (13 deg) | right | 2.02 / 0.40 / 0.00 / 6.29 | 6.03 / 5.86 / 3.70 / 8.91 | 0.049 | 2045 | 9.4 | 4.72 | 24.7 |
| V62.2 (14 deg) | left | 2.53 / 0.98 / 0.00 / 7.37 | 6.14 / 5.94 / 3.61 / 9.14 | 0.053 | 1984 | 8.5 | 4.65 | 25.3 |
| V62.2 (14 deg) | right | 2.03 / 0.50 / 0.00 / 6.03 | 5.58 / 5.48 / 3.29 / 8.09 | 0.081 | 1914 | 8.5 | 4.65 | 25.3 |

### Rug, 60 s (good = >= 2 m, no stop)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 11.61 | 11.60 | 0.83 | 2.60 | 2.58 | 2.71 | 0.12 | 0.23 | 0.42 | 3.68 | 19.87 | 0.09 | 0.03 | 0.00 | 9.37 |
| V63.2 (11 deg) | None | 12.23 | 12.22 | 0.82 | 2.61 | 2.44 | 2.57 | 0.13 | 0.25 | 0.46 | 4.84 | 20.57 | 0.14 | 0.04 | 0.01 | 9.99 |
| V60.2 (parent) | None | 11.70 | 11.69 | 0.75 | 2.51 | 2.54 | 2.65 | 0.13 | 0.24 | 0.42 | 3.93 | 19.43 | 0.09 | 0.03 | 0.00 | 9.46 |
| V62.1 (13 deg) | None | 13.07 | 13.06 | 0.77 | 2.06 | 3.33 | 3.44 | 0.05 | 0.11 | 0.27 | 6.51 | 19.01 | 0.20 | 0.01 | 0.00 | 10.83 |
| V62.2 (14 deg) | None | 13.36 | 13.35 | 0.73 | 2.00 | 3.56 | 3.65 | 0.05 | 0.11 | 0.22 | 6.95 | 18.36 | 0.24 | 0.01 | 0.00 | 11.12 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 85.6 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 2.57 | 8.57 | 8.70 | 0.00 | 0.00 | 0.00 | 0.00 | 6.33 | 14.16 | 9.73 | 4.61 | 3.29 | 1.60 |
| V63.2 (11 deg) | 73.7 | PASS (0.00 mm) | 0.94 | 0.94 | 0.94 | 2.32 | 7.75 | 8.34 | 0.06 | 0.00 | 0.00 | 0.00 | 6.52 | 14.31 | 10.02 | 5.74 | 3.21 | 1.59 |
| V60.2 (parent) | 80.3 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 2.11 | 7.03 | 7.17 | 0.00 | 0.00 | 0.00 | 0.00 | 6.09 | 13.00 | 10.20 | 6.45 | 3.02 | 1.43 |
| V62.1 (13 deg) | 45.4 | FAIL (0.75 mm) | 0.94 | 0.94 | 0.94 | 2.22 | 7.39 | 8.00 | 0.06 | 0.00 | 0.00 | 0.06 | 6.49 | 15.02 | 8.84 | 6.25 | 3.17 | 1.52 |
| V62.2 (14 deg) | 12.7 | FAIL (1.10 mm) | 0.81 | 0.88 | 0.81 | 1.90 | 6.32 | 7.63 | 0.12 | 0.00 | 0.00 | 0.12 | 6.55 | 15.82 | 9.24 | 6.76 | 3.05 | 1.53 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 2.49 / 1.05 / 0.00 / 7.47 | 7.06 / 7.10 / 4.34 / 9.89 | 0.040 | 2340 | 12.9 | 4.73 | 25.5 |
| V63.1 (10 deg) | right | 2.78 / 1.69 / 0.00 / 7.51 | 7.01 / 7.30 / 3.90 / 9.60 | 0.071 | 2197 | 12.9 | 4.73 | 25.5 |
| V63.2 (11 deg) | left | 2.16 / 0.80 / 0.00 / 6.87 | 7.01 / 7.04 / 4.46 / 9.67 | 0.030 | 2268 | 11.6 | 4.79 | 26.1 |
| V63.2 (11 deg) | right | 2.58 / 1.39 / 0.00 / 7.09 | 7.02 / 7.30 / 3.91 / 9.75 | 0.070 | 2113 | 11.6 | 4.79 | 26.1 |
| V60.2 (parent) | left | 2.10 / 0.57 / 0.00 / 6.58 | 6.07 / 6.00 / 4.05 / 8.39 | 0.030 | 2422 | 8.1 | 4.91 | 25.3 |
| V60.2 (parent) | right | 2.54 / 1.42 / 0.00 / 6.66 | 6.10 / 6.38 / 3.14 / 8.61 | 0.093 | 2292 | 8.1 | 4.91 | 25.3 |
| V62.1 (13 deg) | left | 1.82 / 0.45 / 0.00 / 6.22 | 6.40 / 6.49 / 4.16 / 8.68 | 0.045 | 2268 | 10.0 | 4.86 | 26.8 |
| V62.1 (13 deg) | right | 2.07 / 0.99 / 0.00 / 5.90 | 6.57 / 6.74 / 3.88 / 9.13 | 0.073 | 2205 | 10.0 | 4.86 | 26.8 |
| V62.2 (14 deg) | left | 1.53 / 0.27 / 0.00 / 5.42 | 6.00 / 6.04 / 4.03 / 8.00 | 0.032 | 2002 | 9.7 | 4.64 | 28.4 |
| V62.2 (14 deg) | right | 2.07 / 0.93 / 0.00 / 5.67 | 6.16 / 6.40 / 3.28 / 8.71 | 0.089 | 1956 | 9.7 | 4.64 | 28.4 |

### Pushes on the rug (0.10 m/s at 10 s) and other conditions

| model | forward push recovered | backward push recovered | peak pitch excursion deg | back within 2 deg s | parquet good | friction 8 good | high friction good | weak-right robot good |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 0.92 | 1.00 | 3.23 | 0.48 / 0.55 | 1.00 | 0.94 | 0.94 | 0.88 |
| V63.2 (11 deg) | 0.92 | 1.00 | 3.23 | 0.46 / 0.50 | 0.94 | 0.94 | 0.81 | 0.75 |
| V60.2 (parent) | 1.00 | 1.00 | 2.91 | 0.45 / 0.37 | 1.00 | 0.94 | 0.75 | 0.88 |
| V62.1 (13 deg) | 0.92 | 1.00 | 2.80 | 0.44 / 0.41 | 1.00 | 0.94 | 0.81 | 0.81 |
| V62.2 (14 deg) | 0.92 | 1.00 | 2.80 | 0.44 / 0.33 | 1.00 | 0.94 | 0.56 | 0.81 |

Stop reasons (all final walks): V63.1 (10 deg): {'heading': 6, 'tilt (Pi rule)': 4, 'stale servo (Pi 120 ms)': 1}; V63.2 (11 deg): {'heading': 9, 'ended': 4, 'tilt (Pi rule)': 4, 'stale servo (Pi 120 ms)': 1}; V60.2 (parent): {'heading': 7, 'tilt (Pi rule)': 2, 'stale servo (Pi 120 ms)': 1}; V62.1 (13 deg): {'heading': 7, 'tilt (Pi rule)': 5, 'stale servo (Pi 120 ms)': 1, 'ended': 1}; V62.2 (14 deg): {'tilt (Pi rule)': 6, 'heading': 10, 'stale servo (Pi 120 ms)': 1, 'ended': 2}

Stop_and_Stand and walking restart: AGENT_V63.md (session launch check, written by prep_v63.py).

## Requirements check

- V63.1 (10 deg): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): met; clearance maintained, each foot, rug: met; pitch error better than V60.2 vs 10 deg: met; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met
- V63.2 (11 deg): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): MISSED; clearance maintained, each foot, rug: MISSED; pitch error better than V60.2 vs 11 deg: met; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met

## Arm history

- v63_1_pitch_10: status final, selected g0_5200k, best trained g0_3600k (round 2); events: 00:52:08 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 03:17:29 stop (deadline (still running))
- v63_2_pitch_11: status final, selected g0_5427k, best trained g0_3600k (round 2); events: 00:52:08 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 03:17:31 stop (deadline (still running))
