# V66 forward pitch band 8-12 deg (centre 10) with foot-clearance preservation, from V60.2 (12-13, simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9, verified). Training env = V60.2's own + the measured Pi servo bus (one controller). Pitch: robot-equivalent x = sim pitch + 3.2 + 2.59 deg (V60.2 reads its physical ~10 deg on the rug), penalty lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, lambda = 0.578. Clearance: per-foot running means vs V60.2 (same surface class), lambda_clear 7.37 per step (= 0.578 per tick per mm^2 sustained), + streak / premature contact / asymmetry / high-step / drag / flight terms.

Started 2026-12-13 13:08:19; training deadline 14:08.

| arm | target | best | training: pitch (robot eq.) | rug | abs err | lift L / R mm | apex L / R mm | low-step share | completed | rug dist m | entropy | KL | expl. var | dev from anchor deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v66_1_band_8_12 | 10 | g0_1000k | 9.6 | 9.9 | 1.45 | 7.8 / 6.9 | 9.6 / 9.0 | 0.71 | 0.90 | 1.67 | -7.10 | 0.0044 | 0.59 | 0.65 |
| v66_2_band_8_12_strong | 10 | V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) | 10.0 | 10.0 | 1.38 | 7.3 / 6.9 | 9.1 / 9.3 | 0.65 | 0.91 | 1.79 | -6.93 | 0.0037 | 0.79 | 0.61 |

## Rounds (candidate / best-so-far, same seeds; V60.2 on the same seeds is the clearance reference)

| arm | round | candidate | steps | score cand / best | pitch | abs err | good | cm/s | falls | lift L/R (V60.2) | apex L/R (V60.2) | push rec. | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v66_1_band_8_12 | 1 | g0_1000k | 1.00M | 139.3 / 137.4 | 10.8 / 10.9 | 2.33 / 2.35 | 0.92 / 0.92 | 7.92 / 7.04 | 0.00 / 0.02 | 4.8/4.7 (4.6/4.7) | 8.7/8.9 (8.4/8.5) | 1.00 / 1.00 | promote |
| v66_1_band_8_12 | 2 | g0_2000k | 2.00M | 129.5 / 137.8 | 10.7 / 10.5 | 2.37 / 2.42 | 0.92 / 0.96 | 7.55 / 8.02 | 0.04 / 0.00 | 5.1/4.4 (5.2/4.3) | 8.6/8.4 (8.4/8.3) | 0.92 / 1.00 | rollback |
| v66_1_band_8_12 | 3 | g1_1921k | 1.92M | 135.1 / 142.0 | 10.3 / 10.2 | 2.12 / 2.07 | 0.88 / 0.90 | 7.02 / 7.46 | 0.00 / 0.00 | 4.6/5.0 (4.4/4.9) | 8.3/8.3 (8.2/8.1) | 0.92 / 0.92 | rollback |
| v66_2_band_8_12_strong | 1 | g0_1000k | 1.00M | 127.1 / 137.4 | 11.1 / 10.9 | 2.31 / 2.35 | 0.90 / 0.92 | 7.41 / 7.04 | 0.02 / 0.02 | 4.5/4.5 (4.6/4.7) | 8.5/8.6 (8.4/8.5) | 1.00 / 1.00 | rollback (clearance below V60.2 (deficit 0.26 mm)) |
| v66_2_band_8_12_strong | 2 | g1_1000k | 1.00M | 112.5 / 130.2 | 10.9 / 10.6 | 2.45 / 2.45 | 0.88 / 0.94 | 7.26 / 7.15 | 0.02 / 0.04 | 5.0/4.2 (5.2/4.3) | 8.5/8.4 (8.4/8.3) | 0.83 / 0.92 | rollback (clearance below V60.2 (deficit 0.39 mm)) |
| v66_2_band_8_12_strong | 3 | g2_921k | 0.92M | 125.6 / 137.4 | 10.6 / 10.3 | 2.15 / 2.10 | 0.90 / 0.92 | 7.15 / 6.81 | 0.00 / 0.00 | 4.2/4.5 (4.4/4.9) | 8.5/8.4 (8.2/8.1) | 0.92 / 0.92 | rollback (clearance below V60.2 (deficit 0.47 mm)) |

## FINAL held-out evaluation (seeds 66500000+, never used in training or selection; harness: Pi bus A, Pi protections, 1.839 kg)

Pitch = robot-equivalent (harness sim + 3.2 + 2.24, V60.2 calibrated to its physical ~10 deg on the rug); raw_mean = the V62-comparable harness value. Steady state = after 3 s. Pitch-error columns vs each model's own target (V60.2 / V62 vs 10 deg).

### All 30 s walks without pushes (rug, parquet, friction 8, high friction, weak-right robot on rug)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | None | 10.11 | 10.10 | 0.82 | 2.70 | 2.31 | 2.46 | 0.13 | 0.25 | 0.48 | -9.47 | 19.04 | 0.04 | 0.00 | 0.00 | 7.87 |
| V66.2 (band 8-12, k 8) | None | 10.32 | 10.32 | 0.80 | 2.59 | 2.27 | 2.41 | 0.12 | 0.25 | 0.48 | 1.98 | 18.17 | 0.04 | 0.00 | 0.00 | 8.08 |
| V60.2 (parent) | None | 10.10 | 10.09 | 0.77 | 2.67 | 2.30 | 2.43 | 0.13 | 0.25 | 0.48 | 2.63 | 19.36 | 0.03 | 0.00 | 0.00 | 7.86 |
| V63.1 (10 deg) | None | 9.95 | 9.96 | 0.90 | 2.82 | 2.38 | 2.55 | 0.13 | 0.25 | 0.47 | -10.41 | 18.59 | 0.03 | 0.00 | 0.00 | 7.71 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | 101.1 | FAIL (0.13 mm) | 0.88 | 0.89 | 0.89 | 2.08 | 6.95 | 7.95 | 0.01 | 0.02 | 0.00 | 0.03 | 4.12 | 12.27 | 10.72 | 6.75 | 3.24 | 1.62 |
| V66.2 (band 8-12, k 8) | 95.7 | FAIL (0.18 mm) | 0.86 | 0.89 | 0.89 | 2.01 | 6.70 | 7.68 | 0.02 | 0.00 | 0.00 | 0.02 | 4.29 | 12.46 | 12.22 | 6.69 | 3.13 | 1.57 |
| V60.2 (parent) | 99.5 | PASS (0.00 mm) | 0.88 | 0.89 | 0.90 | 1.92 | 6.39 | 7.30 | 0.02 | 0.00 | 0.00 | 0.03 | 4.23 | 11.72 | 13.06 | 6.79 | 3.13 | 1.54 |
| V63.1 (10 deg) | 102.0 | PASS (0.03 mm) | 0.88 | 0.89 | 0.89 | 2.20 | 7.33 | 8.40 | 0.02 | 0.04 | 0.00 | 0.04 | 4.21 | 12.83 | 10.89 | 5.53 | 3.34 | 1.67 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | left | 4.24 / 1.93 / 0.00 / 12.41 | 8.62 / 7.12 / 3.10 / 17.01 | 0.090 | 6026 | 11.9 | 4.59 | 25.0 |
| V66.1 (band 8-12, k 2) | right | 4.69 / 2.93 / 0.00 / 12.84 | 8.76 / 7.23 / 3.54 / 17.75 | 0.068 | 6128 | 11.9 | 4.59 | 25.0 |
| V66.2 (band 8-12, k 8) | left | 4.10 / 1.79 / 0.00 / 11.86 | 8.58 / 7.07 / 2.86 / 16.90 | 0.110 | 6050 | 11.1 | 4.53 | 25.0 |
| V66.2 (band 8-12, k 8) | right | 4.72 / 3.04 / 0.00 / 12.80 | 8.64 / 7.08 / 3.16 / 17.67 | 0.092 | 6109 | 11.1 | 4.53 | 25.0 |
| V60.2 (parent) | left | 4.18 / 2.29 / 0.00 / 11.83 | 8.46 / 6.91 / 2.76 / 17.00 | 0.121 | 6068 | 10.5 | 4.52 | 24.5 |
| V60.2 (parent) | right | 4.82 / 3.41 / 0.00 / 12.66 | 8.50 / 6.88 / 3.17 / 17.63 | 0.092 | 6114 | 10.5 | 4.52 | 24.5 |
| V63.1 (10 deg) | left | 4.41 / 2.23 / 0.00 / 12.52 | 8.72 / 7.36 / 3.31 / 17.26 | 0.072 | 5984 | 13.1 | 4.54 | 25.4 |
| V63.1 (10 deg) | right | 4.80 / 3.09 / 0.00 / 12.72 | 9.01 / 7.57 / 3.78 / 17.89 | 0.059 | 6048 | 13.1 | 4.54 | 25.4 |

### Rug, 30 s

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | None | 10.14 | 10.13 | 0.82 | 2.62 | 2.37 | 2.51 | 0.08 | 0.18 | 0.42 | 2.52 | 18.50 | 0.03 | 0.00 | 0.00 | 7.90 |
| V66.2 (band 8-12, k 8) | None | 10.38 | 10.37 | 0.79 | 2.56 | 2.33 | 2.47 | 0.08 | 0.18 | 0.44 | 1.98 | 18.11 | 0.03 | 0.00 | 0.00 | 8.14 |
| V60.2 (parent) | None | 10.11 | 10.11 | 0.77 | 2.65 | 2.37 | 2.50 | 0.09 | 0.18 | 0.42 | 2.92 | 18.27 | 0.03 | 0.00 | 0.00 | 7.87 |
| V63.1 (10 deg) | None | 9.84 | 9.84 | 1.00 | 3.11 | 2.61 | 2.79 | 0.09 | 0.18 | 0.42 | -10.41 | 18.56 | 0.03 | 0.00 | 0.00 | 7.60 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | 96.3 | FAIL (0.12 mm) | 0.91 | 0.94 | 0.91 | 2.06 | 6.87 | 7.63 | 0.03 | 0.00 | 0.00 | 0.03 | 4.65 | 12.55 | 12.25 | 8.22 | 3.05 | 1.58 |
| V66.2 (band 8-12, k 8) | 86.3 | FAIL (0.47 mm) | 0.91 | 0.94 | 0.91 | 1.93 | 6.44 | 7.24 | 0.03 | 0.00 | 0.00 | 0.03 | 4.76 | 12.63 | 12.03 | 10.17 | 2.93 | 1.52 |
| V60.2 (parent) | 99.4 | PASS (0.00 mm) | 0.91 | 0.94 | 0.91 | 1.82 | 6.06 | 6.80 | 0.03 | 0.00 | 0.00 | 0.03 | 4.70 | 11.89 | 11.13 | 8.27 | 2.92 | 1.49 |
| V63.1 (10 deg) | 88.5 | PASS (0.06 mm) | 0.84 | 0.88 | 0.84 | 2.11 | 7.05 | 8.24 | 0.03 | 0.06 | 0.00 | 0.03 | 4.71 | 13.10 | 11.00 | 6.59 | 3.15 | 1.63 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | left | 2.78 / 1.31 / 0.00 / 7.77 | 5.92 / 5.89 / 2.82 / 9.09 | 0.121 | 2183 | 9.5 | 4.85 | 24.4 |
| V66.1 (band 8-12, k 2) | right | 2.77 / 0.95 / 0.00 / 8.31 | 6.26 / 6.26 / 3.87 / 8.78 | 0.047 | 2211 | 9.5 | 4.85 | 24.4 |
| V66.2 (band 8-12, k 8) | left | 2.54 / 1.13 / 0.00 / 6.97 | 5.54 / 5.64 / 2.48 / 8.53 | 0.160 | 2176 | 8.2 | 4.80 | 24.9 |
| V66.2 (band 8-12, k 8) | right | 2.64 / 0.79 / 0.00 / 7.99 | 5.94 / 5.89 / 3.60 / 8.54 | 0.061 | 2201 | 8.2 | 4.80 | 24.9 |
| V60.2 (parent) | left | 2.76 / 1.56 / 0.00 / 7.23 | 5.44 / 5.45 / 2.42 / 8.33 | 0.170 | 2150 | 7.8 | 4.76 | 24.5 |
| V60.2 (parent) | right | 2.88 / 1.14 / 0.00 / 8.11 | 5.77 / 5.75 / 3.45 / 8.29 | 0.067 | 2184 | 7.8 | 4.76 | 24.5 |
| V63.1 (10 deg) | left | 2.90 / 1.46 / 0.00 / 7.98 | 6.39 / 6.24 / 3.29 / 9.83 | 0.070 | 2043 | 10.8 | 4.72 | 24.3 |
| V63.1 (10 deg) | right | 2.82 / 1.12 / 0.00 / 8.21 | 6.62 / 6.61 / 4.06 / 9.19 | 0.034 | 2064 | 10.8 | 4.72 | 24.3 |

### Rug, 60 s (good = >= 2 m, no stop)

| model | target | p_mean | p_median | p_std | p_between_sd | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | p_above15 | p_above17 | p_above19 | raw_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | None | 9.93 | 9.94 | 0.84 | 2.17 | 1.95 | 2.12 | 0.13 | 0.27 | 0.54 | -9.12 | 15.87 | 0.00 | 0.00 | 0.00 | 7.69 |
| V66.2 (band 8-12, k 8) | None | 10.20 | 10.21 | 0.81 | 2.11 | 1.90 | 2.07 | 0.13 | 0.28 | 0.57 | -9.66 | 15.89 | 0.00 | 0.00 | 0.00 | 7.96 |
| V60.2 (parent) | None | 9.91 | 9.93 | 0.80 | 2.15 | 1.91 | 2.07 | 0.14 | 0.28 | 0.56 | -9.57 | 15.56 | 0.00 | 0.00 | 0.00 | 7.67 |
| V63.1 (10 deg) | None | 9.79 | 9.79 | 0.86 | 2.20 | 1.98 | 2.15 | 0.13 | 0.27 | 0.54 | -8.53 | 16.06 | 0.00 | 0.00 | 0.00 | 7.55 |

| model | score | clearance gate | good | one_m | completed | dist_m_per_30s | speed_cm_s | v_ss_cm_s | fall_forward | fall_backward | fall_sideways | startup_fail | su_p_min | su_p_max | drift_cm_per_m | head_end_abs_deg | roll_rms | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | 109.9 | PASS (0.00 mm) | 0.81 | 0.88 | 0.81 | 1.82 | 6.06 | 7.32 | 0.00 | 0.12 | 0.00 | 0.06 | 3.35 | 10.76 | 4.97 | 4.01 | 2.75 | 1.56 |
| V66.2 (band 8-12, k 8) | 93.7 | FAIL (0.50 mm) | 0.81 | 0.88 | 0.81 | 1.66 | 5.52 | 6.73 | 0.00 | 0.12 | 0.00 | 0.06 | 3.44 | 10.92 | 6.09 | 4.40 | 2.62 | 1.49 |
| V60.2 (parent) | 106.7 | PASS (0.00 mm) | 0.81 | 0.88 | 0.81 | 1.60 | 5.32 | 6.46 | 0.00 | 0.12 | 0.00 | 0.06 | 3.35 | 10.48 | 6.11 | 4.64 | 2.64 | 1.48 |
| V63.1 (10 deg) | 118.8 | PASS (0.00 mm) | 0.88 | 0.94 | 0.88 | 2.07 | 6.89 | 7.81 | 0.00 | 0.12 | 0.00 | 0.06 | 3.41 | 11.14 | 4.51 | 2.62 | 2.87 | 1.64 |

| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |
|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | left | 2.81 / 1.68 / 0.00 / 7.41 | 5.69 / 5.71 / 2.26 / 9.08 | 0.180 | 2121 | 8.6 | 4.83 | 22.8 |
| V66.1 (band 8-12, k 2) | right | 2.53 / 1.72 / 0.00 / 6.60 | 5.41 / 5.12 / 2.94 / 8.37 | 0.106 | 2093 | 8.6 | 4.83 | 22.8 |
| V66.2 (band 8-12, k 8) | left | 2.51 / 1.47 / 0.00 / 6.90 | 5.27 / 5.33 / 1.69 / 8.77 | 0.217 | 2109 | 6.9 | 4.88 | 23.3 |
| V66.2 (band 8-12, k 8) | right | 2.12 / 1.19 / 0.00 / 5.79 | 4.83 / 4.63 / 2.34 / 7.69 | 0.209 | 2149 | 6.9 | 4.88 | 23.3 |
| V60.2 (parent) | left | 2.77 / 1.90 / 0.00 / 7.15 | 5.24 / 5.18 / 1.87 / 8.74 | 0.213 | 2082 | 7.0 | 4.81 | 22.9 |
| V60.2 (parent) | right | 2.36 / 1.82 / 0.00 / 6.04 | 4.83 / 4.58 / 2.39 / 7.73 | 0.209 | 2119 | 7.0 | 4.81 | 22.9 |
| V63.1 (10 deg) | left | 2.81 / 1.81 / 0.00 / 7.41 | 5.88 / 5.88 / 2.41 / 9.35 | 0.158 | 2257 | 9.8 | 4.76 | 23.5 |
| V63.1 (10 deg) | right | 2.88 / 2.19 / 0.00 / 7.41 | 5.84 / 5.61 / 3.26 / 8.86 | 0.078 | 2175 | 9.8 | 4.76 | 23.5 |

### Pushes on the rug (0.10 m/s at 10 s) and other conditions

| model | forward push recovered | backward push recovered | peak pitch excursion deg | back within 2 deg s | parquet good | friction 8 good | high friction good | weak-right robot good |
|---|---|---|---|---|---|---|---|---|
| V66.1 (band 8-12, k 2) | 1.00 | 0.75 | 3.71 | 0.48 / 0.58 | 0.81 | 0.94 | 0.88 | 0.81 |
| V66.2 (band 8-12, k 8) | 1.00 | 0.75 | 3.24 | 0.46 / 0.54 | 0.88 | 1.00 | 0.75 | 0.75 |
| V60.2 (parent) | 1.00 | 0.75 | 3.23 | 0.46 / 0.58 | 0.88 | 1.00 | 0.75 | 0.81 |
| V63.1 (10 deg) | 1.00 | 0.75 | 3.53 | 0.59 / 0.48 | 0.81 | 1.00 | 0.94 | 0.81 |

Stop reasons (all final walks): V66.1 (band 8-12, k 2): {'tilt (Pi rule)': 8, 'heading': 9, 'stale servo (Pi 120 ms)': 1}; V66.2 (band 8-12, k 8): {'tilt (Pi rule)': 6, 'heading': 10, 'stale servo (Pi 120 ms)': 1, 'ended': 1}; V60.2 (parent): {'tilt (Pi rule)': 5, 'heading': 9, 'stale servo (Pi 120 ms)': 1, 'gyro': 1, 'ended': 1}; V63.1 (10 deg): {'tilt (Pi rule)': 11, 'ended': 1, 'stale servo (Pi 120 ms)': 1, 'heading': 4}

Stop_and_Stand and walking restart: AGENT_V66.md (session launch check, written by prep_v66.py).

## Requirements check

- V66.1 (band 8-12, k 2): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): MISSED; clearance maintained, each foot, rug: MISSED; pitch error better than V60.2 vs 10 deg: MISSED; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met
- V66.2 (band 8-12, k 8): walking without falling (falls <= V60.2 + 0.03, all 30 s): met; clearance maintained, each foot, all 30 s (lift and sole apex): MISSED; clearance maintained, each foot, rug: MISSED; pitch error better than V60.2 vs 10 deg: MISSED; forward displacement >= 0.9 x V60.2 (all 30 s): met; forward displacement >= 0.9 x V60.2 (rug): met; no more forward falls than V60.2 on the rug (60 s): met

## Arm history

- v66_1_band_8_12: status final, selected g0_1000k, best trained g0_1000k (round 1); events: 13:08:19 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 13:50:40 stop (rollback after round 2); 13:50:40 start g1 from g0_1000k
- v66_2_band_8_12_strong: status final, selected V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk), best trained g0_1000k (round 1); events: 13:08:19 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 13:29:48 stop (rollback after round 1); 13:29:48 start g1 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 13:50:42 stop (rollback after round 2); 13:50:42 start g2 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
