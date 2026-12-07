# V06-A2 review

Run `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v06_A2_startup`; candidates ['checkpoint_400k', 'checkpoint_300k', 'checkpoint_350k']; selected **checkpoint_400k** (flags: none; selection surge ratio 0.49 x V05-A, pitch +2.41 deg lower). Selection on V06A2_SELECT, locked final on V06A2_FINAL (40 seeds / cell); 29.0 min.

Robot protocol excludes 94 starts that cannot stand (identical across policies: True). Legacy protocol keeps every start.

## Promotion gate: **PASS** -> V06-B (progressive speed) unlocked

| condition | ok | detail |
|---|---|---|
| startup: forward surge -50 % | yes | -20.8 mm [-21.4, -20.3] vs V05-A 39.7 mm |
| startup: forward pitch peak -2 deg | yes | -2.59 deg [-2.75, -2.43] |
| startup: pitch rate or pitch RMS reduced | yes | rate -12.9 dps [-13.9, -12.0]; RMS -1.13 deg (V05-A 4.34) |
| startup: backward pitch not deeper by > 1.5 deg | yes | -0.40 deg |
| startup: roll <= +1 deg, roll rate <= +10 dps | yes | roll -0.81 deg, rate -2.7 dps |
| startup: stops 0-2 s not credibly worse | yes | -0.005 [-0.015, +0.005] |
| startup: first-step success >= V05-A - 0.03 | yes | 0.936 vs 0.911 |
| startup: stall <= V05-A + 0.02 | yes | 0.038 vs 0.056 |
| startup: slip <= V05-A + 2 mm/s | yes | 12.0 vs 12.0 |
| startup: peak impact <= V05-A + 0.2 BW | yes | 1.74 vs 1.78 |
| robot: unsafe not worse than V05-A | yes | +0.000 [-0.016, +0.016] |
| robot: unsafe not worse than Goal V2 @0.05 | yes | -0.005 [-0.027, +0.017] |
| robot: stiff/slow not worse | yes | -0.010 [-0.056, +0.035] |
| robot: hard landings <= 1 % and <= V05-A + 0.003 | yes | 0.0008 vs 0.0008 |
| robot: 3 BW stops <= V05-A + 0.01 | yes | 0.000 vs 0.000 |
| robot: late failures <= V05-A + 0.02 | yes | 0.053 vs 0.048 |
| robot: walking progress kept | yes | forward 1.230/1.216, cruise 0.071/0.071, cadence 3.35/3.34, 1 m 0.532/0.537 in 14.4/14.5 s |
| legacy: unsafe not worse than V05-A | yes | -0.021 [-0.041, -0.001] |
| legacy: unsafe not worse than Goal V2 @0.05 | yes | -0.029 [-0.052, -0.006] |
| legacy: stiff/slow not worse | yes | -0.025 [-0.074, +0.024] |
| legacy: hard landings <= 1 % and <= V05-A + 0.003 | yes | 0.0014 vs 0.0010 |
| legacy: 3 BW stops <= V05-A + 0.01 | yes | 0.000 vs 0.000 |
| legacy: late failures <= V05-A + 0.02 | yes | 0.073 vs 0.096 |
| legacy: walking progress kept | yes | forward 1.087/1.065, cruise 0.070/0.070, cadence 3.19/3.26, 1 m 0.481/0.471 in 14.5/14.7 s |
| handover: pitch-rate peak <= V05-A + 5 dps | yes | 31.46 vs 34.75 |
| handover: roll-rate peak <= V05-A + 10 dps | yes | 93.11 vs 94.27 |
| handover: pitch-rate oscillations <= V05-A + 0.3 | yes | 3.75 vs 4.38 |
| handover: roll-rate oscillations <= V05-A + 0.3 | yes | 8.74 vs 8.89 |

## robot protocol - startup (0-2 s) and handover (1.4-3.0 s)

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| st_stop2s | 0.013 | 0.008 | 0.003 | 0.003 |
| st_pitch_max | 8.271 | 8.103 | 6.463 | 5.509 |
| st_pitch_min | -0.406 | -0.415 | -0.468 | -0.810 |
| st_pitch_rms | 4.311 | 4.344 | 3.793 | 3.213 |
| st_roll_absmax | 5.862 | 5.797 | 5.291 | 4.987 |
| st_roll_rms | 2.657 | 2.621 | 2.389 | 2.257 |
| st_rate_p_peak | 48.528 | 48.180 | 42.415 | 35.244 |
| st_rate_r_peak | 96.746 | 96.558 | 95.614 | 93.820 |
| st_rate_p_rms | 18.187 | 17.803 | 14.706 | 12.582 |
| st_osc_p | 0.132 | 0.132 | 0.038 | 0.059 |
| st_osc_r | 5.142 | 5.247 | 5.059 | 4.748 |
| st_surge_mm_06 | 40.783 | 39.746 | 35.066 | 18.916 |
| st_vx_peak_06 | 0.122 | 0.121 | 0.122 | 0.100 |
| st_t_first_lift | 0.264 | 0.271 | 0.261 | 0.343 |
| st_single_frac | 0.631 | 0.624 | 0.647 | 0.629 |
| st_stance_load_max | 1.587 | 1.596 | 1.581 | 1.546 |
| st_slip_mm_s | 12.188 | 12.034 | 12.148 | 11.962 |
| st_impact_max_bw | 1.774 | 1.784 | 1.789 | 1.739 |
| st_err_sag_06 | 1.818 | 1.787 | 1.698 | 1.599 |
| st_res_sag_06 | 3.805 | 3.693 | 3.341 | 2.818 |
| first_step_success | 0.903 | 0.911 | 0.919 | 0.936 |
| stall | 0.046 | 0.056 | 0.051 | 0.038 |
| ho_rate_p_peak | 35.658 | 34.750 | 32.444 | 31.460 |
| ho_rate_r_peak | 94.905 | 94.269 | 92.680 | 93.113 |
| ho_pitch_range | 3.893 | 3.825 | 3.498 | 3.386 |
| ho_roll_range | 9.527 | 9.463 | 8.920 | 8.783 |
| ho_osc_p | 4.729 | 4.382 | 4.046 | 3.751 |
| ho_osc_r | 8.832 | 8.890 | 9.148 | 8.740 |

## robot protocol - full-walk safety and touchdowns

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| unsafe_goal | 0.061 | 0.056 | 0.046 | 0.056 |
| unsafe_stress | 0.071 | 0.065 | 0.055 | 0.065 |
| unsafe_stiffslow3 | 0.104 | 0.083 | 0.073 | 0.073 |
| unsafe_early | 0.012 | 0.008 | 0.003 | 0.003 |
| unsafe_late | 0.047 | 0.048 | 0.043 | 0.053 |
| broke_rate | 0.000 | 0.000 | 0.003 | 0.000 |
| hard25_per_td | 0.001 | 0.001 | 0.001 | 0.001 |
| peak_p99_bw | 2.209 | 2.219 | 2.216 | 2.219 |
| peak_max_bw | 2.922 | 2.749 | 2.784 | 2.759 |
| ds_med_ms | 44.000 | 45.000 | 45.000 | 45.000 |
| ds_lt30_frac | 0.109 | 0.114 | 0.115 | 0.111 |

## robot protocol - walking

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| forward_m | 1.234 | 1.216 | 1.239 | 1.230 |
| cruise_mps | 0.058 | 0.071 | 0.071 | 0.071 |
| avg_speed_mps | 0.055 | 0.064 | 0.065 | 0.065 |
| cadence_steps_s | 3.462 | 3.342 | 3.363 | 3.353 |
| step_len_mm | 14.508 | 16.576 | 16.755 | 17.297 |
| reached_1m | 0.450 | 0.537 | 0.532 | 0.532 |
| time_to_1m_s | 17.119 | 14.543 | 14.409 | 14.377 |
| slip_mm_s | 13.055 | 12.949 | 12.990 | 12.905 |
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.741 | 0.738 | 0.737 | 0.735 |

## legacy protocol - startup (0-2 s) and handover (1.4-3.0 s)

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| st_stop2s | 0.085 | 0.067 | 0.065 | 0.067 |
| st_pitch_max | 4.996 | 5.054 | 4.149 | 3.304 |
| st_pitch_min | -2.727 | -2.645 | -3.485 | -4.155 |
| st_pitch_rms | 3.296 | 3.238 | 3.276 | 3.242 |
| st_roll_absmax | 5.847 | 5.864 | 5.333 | 5.239 |
| st_roll_rms | 2.598 | 2.602 | 2.361 | 2.288 |
| st_rate_p_peak | 47.124 | 47.590 | 45.524 | 42.671 |
| st_rate_r_peak | 98.028 | 98.068 | 94.311 | 92.839 |
| st_rate_p_rms | 17.952 | 18.017 | 16.930 | 15.677 |
| st_osc_p | 0.333 | 0.410 | 0.425 | 0.425 |
| st_osc_r | 4.760 | 4.825 | 4.483 | 4.138 |
| st_surge_mm_06 | 24.875 | 24.034 | 18.737 | 7.719 |
| st_vx_peak_06 | 0.165 | 0.167 | 0.170 | 0.161 |
| st_t_first_lift | 0.128 | 0.129 | 0.120 | 0.148 |
| st_single_frac | 0.625 | 0.625 | 0.629 | 0.604 |
| st_stance_load_max | 1.671 | 1.674 | 1.648 | 1.610 |
| st_slip_mm_s | 13.421 | 13.234 | 13.257 | 12.723 |
| st_impact_max_bw | 1.873 | 1.877 | 1.851 | 1.804 |
| st_err_sag_06 | 1.854 | 1.848 | 1.815 | 1.712 |
| st_res_sag_06 | 3.508 | 3.424 | 3.085 | 2.603 |
| first_step_success | 0.848 | 0.869 | 0.865 | 0.877 |
| stall | 0.083 | 0.081 | 0.102 | 0.077 |
| ho_rate_p_peak | 36.605 | 36.614 | 32.906 | 32.932 |
| ho_rate_r_peak | 96.560 | 96.070 | 94.004 | 93.086 |
| ho_pitch_range | 4.061 | 4.146 | 3.705 | 3.651 |
| ho_roll_range | 9.580 | 9.520 | 9.024 | 8.879 |
| ho_osc_p | 4.655 | 4.358 | 4.148 | 3.961 |
| ho_osc_r | 8.774 | 8.584 | 9.007 | 8.355 |

## legacy protocol - full-walk safety and touchdowns

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| unsafe_goal | 0.169 | 0.160 | 0.150 | 0.140 |
| unsafe_stress | 0.180 | 0.170 | 0.163 | 0.145 |
| unsafe_stiffslow3 | 0.258 | 0.217 | 0.225 | 0.192 |
| unsafe_early | 0.081 | 0.065 | 0.062 | 0.067 |
| unsafe_late | 0.081 | 0.096 | 0.087 | 0.073 |
| broke_rate | 0.004 | 0.000 | 0.000 | 0.000 |
| hard25_per_td | 0.001 | 0.001 | 0.001 | 0.001 |
| peak_p99_bw | 2.221 | 2.230 | 2.231 | 2.236 |
| peak_max_bw | 3.063 | 2.889 | 2.767 | 2.926 |
| ds_med_ms | 43.000 | 43.250 | 44.000 | 44.000 |
| ds_lt30_frac | 0.111 | 0.120 | 0.116 | 0.113 |

## legacy protocol - walking

| metric | goal_v2 @0.050 | v05a_450k @0.065 | v06a_350k @0.065 | v06a2 @0.065 |
|---|---|---|---|---|
| forward_m | 1.066 | 1.065 | 1.083 | 1.087 |
| cruise_mps | 0.057 | 0.070 | 0.070 | 0.070 |
| avg_speed_mps | 0.047 | 0.055 | 0.052 | 0.052 |
| cadence_steps_s | 3.321 | 3.258 | 3.203 | 3.186 |
| step_len_mm | 11.857 | 14.338 | 11.645 | 11.823 |
| reached_1m | 0.425 | 0.471 | 0.465 | 0.481 |
| time_to_1m_s | 17.091 | 14.678 | 14.348 | 14.512 |
| slip_mm_s | 13.162 | 13.156 | 13.078 | 12.842 |
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.733 | 0.735 | 0.728 | 0.727 |

## Paired differences (identical episodes; 95 % CI). Default reference V05-A; "vs_v06a350k" rows vs V06-A 350K

| comparison | mean | 95 % CI | n |
|---|---|---|---|
| robot|st_surge_mm_06 | -20.8300 | [-21.3825, -20.2775] | 393 |
| robot|st_pitch_max | -2.5944 | [-2.7548, -2.4340] | 393 |
| robot|st_pitch_min | -0.3958 | [-0.4926, -0.2989] | 393 |
| robot|st_rate_p_peak | -12.9353 | [-13.8888, -11.9817] | 393 |
| robot|st_pitch_rms | -1.1309 | [-1.1773, -1.0845] | 393 |
| robot|st_roll_absmax | -0.8104 | [-0.9024, -0.7184] | 393 |
| robot|st_rate_r_peak | -2.7384 | [-3.9253, -1.5515] | 393 |
| robot|st_stop2s | -0.0051 | [-0.0151, +0.0049] | 393 |
| robot|first_step_success | +0.0254 | [-0.0009, +0.0517] | 393 |
| robot|stall | -0.0178 | [-0.0383, +0.0027] | 393 |
| robot|st_slip_mm_s | -0.0718 | [-0.3250, +0.1813] | 393 |
| robot|st_impact_max_bw | -0.0442 | [-0.0680, -0.0204] | 393 |
| robot|unsafe | +0.0000 | [-0.0158, +0.0158] | 393 |
| legacy|unsafe | -0.0208 | [-0.0408, -0.0009] | 480 |
| legacy|st_pitch_max | -1.7498 | [-1.9102, -1.5893] | 480 |
| legacy|st_surge_mm_06 | -16.3151 | [-17.0979, -15.5323] | 480 |
| legacy|st_stop2s | +0.0000 | [-0.0183, +0.0183] | 480 |
| robot|unsafe_vs_v2 | -0.0051 | [-0.0274, +0.0172] | 393 |
| robot|stiffslow | -0.0104 | [-0.0563, +0.0354] | 96 |
| robot|forward | +0.0141 | [-0.0032, +0.0315] | 393 |
| robot|reached | -0.0051 | [-0.0274, +0.0172] | 393 |
| legacy|unsafe_vs_v2 | -0.0292 | [-0.0521, -0.0062] | 480 |
| legacy|stiffslow | -0.0250 | [-0.0740, +0.0240] | 120 |
| legacy|forward | +0.0219 | [+0.0020, +0.0419] | 480 |
| legacy|reached | +0.0104 | [-0.0116, +0.0324] | 480 |
| robot|ho_rate_p_peak | -3.3327 | [-4.0833, -2.5820] | 390 |
| robot|ho_rate_r_peak | -1.1187 | [-2.0270, -0.2105] | 390 |
| robot|ho_osc_p | -0.6436 | [-0.8255, -0.4616] | 390 |
| robot|ho_osc_r | -0.1513 | [-0.3493, +0.0467] | 390 |
| robot|st_vx_peak_06 | -0.0217 | [-0.0251, -0.0184] | 393 |
| robot|st_t_first_lift | +0.0721 | [+0.0580, +0.0862] | 393 |
| robot|st_surge_mm_06|vs_v06a350k | -16.1503 | [-16.6435, -15.6572] | 393 |
| robot|st_pitch_max|vs_v06a350k | -0.9541 | [-1.0668, -0.8413] | 393 |
| robot|st_vx_peak_06|vs_v06a350k | -0.0223 | [-0.0251, -0.0196] | 393 |
| robot|unsafe|vs_v06a350k | +0.0102 | [-0.0020, +0.0224] | 393 |
| robot|ho_rate_p_peak|vs_v06a350k | -0.9839 | [-1.5786, -0.3893] | 393 |
| legacy|unsafe|vs_v06a350k | -0.0104 | [-0.0262, +0.0054] | 480 |
