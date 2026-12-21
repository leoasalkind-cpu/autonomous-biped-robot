# V63 forward pitch 10 / 11 deg with foot-clearance preservation, from V60.2 (12-13, simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9, verified). Training env = V60.2's own + the measured Pi servo bus (one controller). Pitch: robot-equivalent x = sim pitch + 3.2 + 2.59 deg (V60.2 reads its physical ~10 deg on the rug), penalty lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, lambda = 0.578. Clearance: per-foot running means vs V60.2 (same surface class), lambda_clear 7.37 per step (= 0.578 per tick per mm^2 sustained), + streak / premature contact / asymmetry / high-step / drag / flight terms.

Started 2026-12-13 00:46:00; training deadline 00:51.

| arm | target | best | training: pitch (robot eq.) | rug | abs err | lift L / R mm | apex L / R mm | low-step share | completed | rug dist m | entropy | KL | expl. var | dev from anchor deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v63_1_pitch_10 | 10 | g1_32k | 10.6 | 10.8 | 1.79 | 8.5 / 7.7 | 13.1 / 12.4 | 0.55 | 0.91 | 1.80 | -6.92 | 0.0000 | 0.52 | 0.56 |
| v63_2_pitch_11 | 11 | V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) | 9.9 | 10.0 | 1.41 | 5.8 / 6.3 | 8.3 / 8.8 | 0.71 | 0.93 | 1.86 | -6.93 | 0.0038 | 0.64 | 0.56 |

## Rounds (candidate / best-so-far, same seeds; V60.2 on the same seeds is the clearance reference)

| arm | round | candidate | steps | score cand / best | pitch | abs err | good | cm/s | falls | lift L/R (V60.2) | apex L/R (V60.2) | push rec. | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v63_1_pitch_10 | 1 | g0_49k | 0.05M | 58.3 / 58.3 | 11.0 / 11.0 | 1.13 / 1.13 | 0.80 / 0.80 | 6.90 / 6.90 | 0.20 / 0.20 | 5.8/4.7 (5.8/4.7) | 10.9/9.2 (10.9/9.2) | 0.50 / 0.50 | rollback |
| v63_1_pitch_10 | 2 | g1_32k | 0.03M | 108.2 / 108.2 | 9.8 / 9.8 | 1.35 / 1.36 | 1.00 / 1.00 | 7.26 / 7.26 | 0.00 / 0.00 | 5.6/6.2 (5.6/6.2) | 9.0/9.1 (9.0/9.1) | 1.00 / 1.00 | promote |
| v63_1_pitch_10 | 3 | g1_94k | 0.09M | 118.2 / 119.8 | 10.9 / 10.9 | 1.18 / 1.18 | 1.00 / 1.00 | 8.11 / 8.05 | 0.00 / 0.00 | 5.6/7.2 (5.6/7.1) | 10.6/11.5 (10.6/11.4) | 1.00 / 1.00 | keep |
| v63_2_pitch_11 | 1 | g0_49k | 0.05M | 61.9 / 61.9 | 11.0 / 11.0 | 0.69 / 0.69 | 0.80 / 0.80 | 6.90 / 6.90 | 0.20 / 0.20 | 5.8/4.7 (5.8/4.7) | 10.9/9.2 (10.9/9.2) | 0.50 / 0.50 | keep |
| v63_2_pitch_11 | 2 | g0_90k | 0.09M | 101.0 / 104.4 | 9.9 / 9.8 | 1.80 / 1.82 | 1.00 / 1.00 | 7.35 / 7.26 | 0.00 / 0.00 | 5.7/6.1 (5.6/6.2) | 9.2/9.2 (9.0/9.1) | 1.00 / 1.00 | keep (clearance below V60.2 (deficit 0.13 mm)) |
| v63_2_pitch_11 | 3 | g0_147k | 0.15M | 120.6 / 121.1 | 10.9 / 10.9 | 1.02 / 1.01 | 1.00 / 1.00 | 8.12 / 8.05 | 0.00 / 0.00 | 5.6/7.3 (5.6/7.1) | 10.7/11.6 (10.6/11.4) | 1.00 / 1.00 | keep |

## FINAL held-out evaluation (seeds 65500000+, never used in training or selection; harness: Pi bus A, Pi protections, 1.839 kg)

Pitch = robot-equivalent (harness sim + 3.2 + 2.24, V60.2 calibrated to its physical ~10 deg on the rug); raw_mean = the V62-comparable harness value. Steady state = after 3 s. Pitch-error columns vs each model's own target (V60.2 / V62 vs 10 deg).

### All 30 s walks without pushes (rug, parquet, friction 8, high friction, weak-right robot on rug)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 9.58 | 9.60 | 0.80 | 1.42 | 1.46 | 1.64 | 0.14 | 0.33 | 0.75 | 5.35 | 13.92 | 0.00 | 0.00 | 0.00 | 7.34 |
| V63.2 (11 deg) | None | 9.56 | 9.57 | 0.78 | 1.41 | 1.79 | 1.92 | 0.19 | 0.34 | 0.56 | 5.38 | 13.91 | 0.00 | 0.00 | 0.00 | 7.32 |
| V60.2 (parent) | None | 9.58 | 9.60 | 0.80 | 1.42 | 1.46 | 1.64 | 0.14 | 0.33 | 0.75 | 5.35 | 13.92 | 0.00 | 0.00 | 0.00 | 7.34 |
| V62.1 (13 deg) | None | 11.31 | 11.31 | 0.76 | 1.44 | 1.67 | 1.81 | 0.23 | 0.41 | 0.62 | 6.50 | 15.43 | 0.00 | 0.00 | 0.00 | 9.07 |
| V62.2 (14 deg) | None | 11.53 | 11.54 | 0.77 | 1.36 | 1.78 | 1.93 | 0.18 | 0.36 | 0.61 | 6.56 | 15.57 | 0.00 | 0.00 | 0.00 | 9.29 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 81.3 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.84 | 6.13 | 6.47 | 0.00 | 0.00 | 0.00 | 0.00 | 2.54 | 10.98 | 12.72 | 11.35 | 2.89 | 1.36 |
| V63.2 (11 deg) | 78.6 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.86 | 6.21 | 6.54 | 0.00 | 0.00 | 0.00 | 0.00 | 2.54 | 10.98 | 12.86 | 10.65 | 2.91 | 1.37 |
| V60.2 (parent) | 81.3 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.84 | 6.13 | 6.47 | 0.00 | 0.00 | 0.00 | 0.00 | 2.54 | 10.98 | 12.72 | 11.35 | 2.89 | 1.36 |
| V62.1 (13 deg) | 52.7 | FAIL (1.24 mm) | 1.00 | 1.00 | 1.00 | 2.05 | 6.84 | 7.16 | 0.00 | 0.00 | 0.00 | 0.00 | 2.54 | 12.66 | 8.60 | 13.04 | 2.97 | 1.38 |
| V62.2 (14 deg) | 38.6 | FAIL (1.11 mm) | 0.80 | 0.80 | 1.00 | 1.91 | 6.38 | 6.69 | 0.00 | 0.00 | 0.00 | 0.00 | 2.54 | 13.02 | 6.42 | 7.59 | 2.89 | 1.35 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 4.10 / 3.19 / 0.00 / 11.06 | 9.57 / 9.29 / 3.25 / 17.34 | 0.065 | 309 | 10.0 | 4.41 | 25.6 |
| V63.1 (10 deg) | right | 5.44 / 4.13 / 0.00 / 13.81 | 9.20 / 7.47 / 2.76 / 16.75 | 0.129 | 352 | 10.0 | 4.41 | 25.6 |
| V63.2 (11 deg) | left | 4.11 / 2.95 / 0.00 / 12.06 | 9.76 / 9.36 / 3.42 / 17.97 | 0.059 | 317 | 10.4 | 4.41 | 25.5 |
| V63.2 (11 deg) | right | 5.75 / 4.34 / 0.00 / 14.37 | 9.20 / 7.41 / 2.82 / 16.70 | 0.116 | 345 | 10.4 | 4.41 | 25.5 |
| V60.2 (parent) | left | 4.10 / 3.19 / 0.00 / 11.06 | 9.57 / 9.29 / 3.25 / 17.34 | 0.065 | 309 | 10.0 | 4.41 | 25.6 |
| V60.2 (parent) | right | 5.44 / 4.13 / 0.00 / 13.81 | 9.20 / 7.47 / 2.76 / 16.75 | 0.129 | 352 | 10.0 | 4.41 | 25.6 |
| V62.1 (13 deg) | left | 3.24 / 0.83 / 0.00 / 10.40 | 9.55 / 9.45 / 3.55 / 17.71 | 0.060 | 335 | 10.8 | 4.63 | 26.6 |
| V62.1 (13 deg) | right | 5.07 / 3.31 / 0.00 / 13.77 | 9.52 / 7.28 / 3.08 / 17.12 | 0.079 | 359 | 10.8 | 4.63 | 26.6 |
| V62.2 (14 deg) | left | 3.41 / 1.08 / 0.00 / 11.13 | 9.71 / 9.31 / 3.81 / 17.35 | 0.064 | 332 | 10.0 | 4.52 | 26.4 |
| V62.2 (14 deg) | right | 5.02 / 3.52 / 0.00 / 12.71 | 9.56 / 7.31 / 3.79 / 16.94 | 0.069 | 346 | 10.0 | 4.52 | 26.4 |

### Rug, 30 s

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 11.18 | 11.15 | 0.68 | 0.00 | 1.19 | 1.36 | 0.16 | 0.41 | 0.88 | 9.36 | 13.31 | 0.00 | 0.00 | 0.00 | 8.94 |
| V63.2 (11 deg) | None | 11.21 | 11.19 | 0.68 | 0.00 | 0.56 | 0.71 | 0.53 | 0.84 | 0.99 | 9.40 | 13.49 | 0.00 | 0.00 | 0.00 | 8.97 |
| V60.2 (parent) | None | 11.18 | 11.15 | 0.68 | 0.00 | 1.19 | 1.36 | 0.16 | 0.41 | 0.88 | 9.36 | 13.31 | 0.00 | 0.00 | 0.00 | 8.94 |
| V62.1 (13 deg) | None | 13.06 | 13.02 | 0.67 | 0.00 | 3.06 | 3.14 | 0.00 | 0.00 | 0.05 | 11.38 | 15.43 | 0.01 | 0.00 | 0.00 | 10.82 |
| V62.2 (14 deg) | None | 13.28 | 13.26 | 0.67 | 0.00 | 3.28 | 3.35 | 0.00 | 0.00 | 0.01 | 11.59 | 15.57 | 0.01 | 0.00 | 0.00 | 11.04 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 80.8 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.77 | 5.91 | 6.28 | 0.00 | 0.00 | 0.00 | 0.00 | 3.82 | 11.80 | 13.72 | 13.68 | 2.61 | 1.05 |
| V63.2 (11 deg) | 79.7 | PASS (0.17 mm) | 1.00 | 1.00 | 1.00 | 1.81 | 6.04 | 6.42 | 0.00 | 0.00 | 0.00 | 0.00 | 3.82 | 11.85 | 14.47 | 13.92 | 2.65 | 1.05 |
| V60.2 (parent) | 80.8 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.77 | 5.91 | 6.28 | 0.00 | 0.00 | 0.00 | 0.00 | 3.82 | 11.80 | 13.72 | 13.68 | 2.61 | 1.05 |
| V62.1 (13 deg) | -17.1 | FAIL (2.48 mm) | 1.00 | 1.00 | 1.00 | 1.95 | 6.49 | 6.78 | 0.00 | 0.00 | 0.00 | 0.00 | 3.82 | 14.20 | 18.92 | 13.19 | 2.68 | 1.05 |
| V62.2 (14 deg) | -6.7 | FAIL (1.93 mm) | 1.00 | 1.00 | 1.00 | 1.84 | 6.14 | 6.41 | 0.00 | 0.00 | 0.00 | 0.00 | 3.82 | 13.79 | 20.43 | 13.83 | 2.67 | 1.03 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 3.19 / 3.49 / 0.05 / 5.07 | 4.11 / 4.20 / 3.15 / 5.19 | 0.057 | 60 | 9.5 | 3.93 | 23.2 |
| V63.1 (10 deg) | right | 4.47 / 4.52 / 2.93 / 5.89 | 6.26 / 6.49 / 4.85 / 7.47 | 0.018 | 58 | 9.5 | 3.93 | 23.2 |
| V63.2 (11 deg) | left | 3.09 / 3.55 / 0.06 / 5.22 | 4.33 / 4.29 / 3.41 / 5.32 | 0.056 | 61 | 9.6 | 3.97 | 22.8 |
| V63.2 (11 deg) | right | 4.41 / 4.48 / 2.92 / 5.92 | 6.34 / 6.47 / 5.15 / 7.42 | 0.018 | 58 | 9.6 | 3.97 | 22.8 |
| V60.2 (parent) | left | 3.19 / 3.49 / 0.05 / 5.07 | 4.11 / 4.20 / 3.15 / 5.19 | 0.057 | 60 | 9.5 | 3.93 | 23.2 |
| V60.2 (parent) | right | 4.47 / 4.52 / 2.93 / 5.89 | 6.26 / 6.49 / 4.85 / 7.47 | 0.018 | 58 | 9.5 | 3.93 | 23.2 |
| V62.1 (13 deg) | left | 1.33 / 0.24 / 0.00 / 3.86 | 4.71 / 4.73 / 3.54 / 5.65 | 0.038 | 72 | 9.5 | 4.37 | 21.7 |
| V62.1 (13 deg) | right | 3.86 / 3.95 / 1.78 / 5.62 | 6.39 / 6.50 / 5.33 / 7.27 | 0.000 | 59 | 9.5 | 4.37 | 21.7 |
| V62.2 (14 deg) | left | 2.28 / 2.66 / 0.00 / 4.75 | 4.54 / 4.63 / 3.34 / 5.67 | 0.093 | 66 | 9.2 | 4.13 | 23.6 |
| V62.2 (14 deg) | right | 3.67 / 3.75 / 2.02 / 5.25 | 6.04 / 6.10 / 4.96 / 6.95 | 0.000 | 58 | 9.2 | 4.13 | 23.6 |

### Rug, 60 s (good = >= 2 m, no stop)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | None | 7.33 | 7.35 | 0.64 | 0.00 | 2.67 | 2.75 | 0.00 | 0.00 | 0.14 | 5.00 | 9.46 | 0.00 | 0.00 | 0.00 | 5.09 |
| V63.2 (11 deg) | None | 7.26 | 7.29 | 0.63 | 0.00 | 3.74 | 3.79 | 0.00 | 0.00 | 0.00 | 4.90 | 9.37 | 0.00 | 0.00 | 0.00 | 5.02 |
| V60.2 (parent) | None | 7.33 | 7.35 | 0.64 | 0.00 | 2.67 | 2.75 | 0.00 | 0.00 | 0.14 | 5.00 | 9.46 | 0.00 | 0.00 | 0.00 | 5.09 |
| V62.1 (13 deg) | None | 9.47 | 9.48 | 0.62 | 0.00 | 0.66 | 0.81 | 0.44 | 0.78 | 0.99 | 7.65 | 11.46 | 0.00 | 0.00 | 0.00 | 7.23 |
| V62.2 (14 deg) | None | 9.78 | 9.78 | 0.62 | 0.00 | 0.53 | 0.66 | 0.54 | 0.87 | 1.00 | 7.81 | 11.80 | 0.00 | 0.00 | 0.00 | 7.54 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 86.6 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.72 | 5.74 | 5.95 | 0.00 | 0.00 | 0.00 | 0.00 | -0.75 | 8.55 | 4.59 | 9.45 | 3.48 | 1.45 |
| V63.2 (11 deg) | 76.3 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.74 | 5.79 | 6.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.75 | 9.13 | 5.58 | 9.19 | 3.52 | 1.47 |
| V60.2 (parent) | 86.6 | PASS (0.00 mm) | 1.00 | 1.00 | 1.00 | 1.72 | 5.74 | 5.95 | 0.00 | 0.00 | 0.00 | 0.00 | -0.75 | 8.55 | 4.59 | 9.45 | 3.48 | 1.45 |
| V62.1 (13 deg) | 54.1 | FAIL (1.38 mm) | 1.00 | 1.00 | 1.00 | 1.84 | 6.13 | 6.31 | 0.00 | 0.00 | 0.00 | 0.00 | -0.75 | 10.84 | 8.84 | 10.54 | 3.56 | 1.42 |
| V62.2 (14 deg) | 50.4 | FAIL (1.51 mm) | 1.00 | 1.00 | 1.00 | 1.83 | 6.09 | 6.28 | 0.00 | 0.00 | 0.00 | 0.00 | -0.75 | 11.73 | 9.24 | 11.45 | 3.59 | 1.42 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | left | 7.99 / 8.09 / 5.83 / 10.00 | 6.27 / 6.33 / 5.21 / 7.19 | 0.000 | 116 | 10.6 | 3.92 | 19.6 |
| V63.1 (10 deg) | right | 6.66 / 6.84 / 4.42 / 8.93 | 4.79 / 4.78 / 3.75 / 6.00 | 0.043 | 119 | 10.6 | 3.92 | 19.6 |
| V63.2 (11 deg) | left | 8.14 / 8.32 / 5.96 / 10.08 | 6.35 / 6.39 / 5.28 / 7.31 | 0.000 | 116 | 10.8 | 3.92 | 19.6 |
| V63.2 (11 deg) | right | 6.88 / 7.09 / 4.82 / 9.48 | 4.97 / 4.92 / 3.88 / 6.26 | 0.034 | 119 | 10.8 | 3.92 | 19.6 |
| V60.2 (parent) | left | 7.99 / 8.09 / 5.83 / 10.00 | 6.27 / 6.33 / 5.21 / 7.19 | 0.000 | 116 | 10.6 | 3.92 | 19.6 |
| V60.2 (parent) | right | 6.66 / 6.84 / 4.42 / 8.93 | 4.79 / 4.78 / 3.75 / 6.00 | 0.043 | 119 | 10.6 | 3.92 | 19.6 |
| V62.1 (13 deg) | left | 7.67 / 7.86 / 5.82 / 9.38 | 6.93 / 7.00 / 5.86 / 7.92 | 0.000 | 116 | 11.2 | 4.03 | 20.8 |
| V62.1 (13 deg) | right | 5.61 / 6.22 / 0.87 / 8.21 | 5.48 / 5.45 / 4.36 / 6.77 | 0.026 | 126 | 11.2 | 4.03 | 20.8 |
| V62.2 (14 deg) | left | 7.00 / 7.08 / 5.01 / 9.03 | 6.83 / 6.84 / 5.75 / 7.88 | 0.000 | 117 | 11.0 | 3.97 | 21.1 |
| V62.2 (14 deg) | right | 6.14 / 6.34 / 4.23 / 8.62 | 5.56 / 5.50 / 4.46 / 6.83 | 0.009 | 121 | 11.0 | 3.97 | 21.1 |

### Pushes on the rug (0.10 m/s at 10 s) and other conditions

| model | forward push recovered | backward push recovered | peak pitch excursion deg | back within 2 deg s | parquet good | friction 8 good | high friction good | weak-right robot good |
|---|---|---|---|---|---|---|---|---|
| V63.1 (10 deg) | 1.00 | 1.00 | 3.72 | 0.74 / 0.32 | 1.00 | 1.00 | 1.00 | 1.00 |
| V63.2 (11 deg) | 0.00 | 1.00 | 1.63 | - / 0.50 | 1.00 | 1.00 | 1.00 | 1.00 |
| V60.2 (parent) | 1.00 | 1.00 | 3.72 | 0.74 / 0.32 | 1.00 | 1.00 | 1.00 | 1.00 |
| V62.1 (13 deg) | 1.00 | 1.00 | 2.66 | 0.20 / 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
| V62.2 (14 deg) | 1.00 | 1.00 | 2.64 | 0.20 / 0.32 | 1.00 | 1.00 | 1.00 | 0.00 |

Stop reasons (all final walks): V63.1 (10 deg): {'tilt (Pi rule)': 1}; V63.2 (11 deg): {'tilt (Pi rule)': 1}; V60.2 (parent): {'tilt (Pi rule)': 1}; V62.1 (13 deg): {'tilt (Pi rule)': 1}; V62.2 (14 deg): {}

Stop_and_Stand and walking restart: AGENT_V63.md (session launch check, written by prep_v63.py).

## Requirements check

- V63.1 (10 deg): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): met; clearance maintained, each foot, rug: met; pitch error better than V60.2 vs 10 deg: met; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met
- V63.2 (11 deg): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): met; clearance maintained, each foot, rug: met; pitch error better than V60.2 vs 11 deg: met; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met

## Arm history

- v63_1_pitch_10: status final, selected g1_32k, best trained g1_94k (round 3); events: 00:46:00 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 00:47:46 stop (rollback after round 1); 00:47:46 start g1 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
- v63_2_pitch_11: status final, selected V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk), best trained g0_147k (round 3); events: 00:46:00 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
