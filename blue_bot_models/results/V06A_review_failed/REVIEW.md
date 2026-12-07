# V06-A review

Run `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v06_A_startup`; candidates ['checkpoint_350k', 'checkpoint_450k', 'checkpoint_300k', 'checkpoint_500k']; selected **checkpoint_350k** (selection flags: none). Selection on V06_SELECT, locked final on V06_FINAL (40 seeds / cell). Evaluation time 30.5 min.

**Start protocols.** *robot* = the servos hold the home pose for 1.5 s, then gait phase 0 (what the Pi does after homing); starts in which the robot cannot even stand still are excluded from robot-protocol numbers (identical for every policy, 91 of them; identical across policies: True). *legacy* = the start of every earlier review (reset joint noise, random gait phase), all starts kept.

## Promotion gate: **FAIL**

| condition | ok | detail |
|---|---|---|
| startup: forward surge -50 % | **NO** | -5.0 mm [-5.4, -4.7] vs V05-A 39.7 mm |
| startup: forward pitch peak -2 deg | **NO** | -1.52 deg [-1.62, -1.43] |
| startup: pitch rate or pitch RMS reduced | yes | rate -5.0 dps [-5.6, -4.3]; RMS -0.52 deg (V05-A 4.26) |
| startup: backward pitch not deeper by > 1.5 deg | yes | -0.13 deg |
| startup: roll <= +1 deg, roll rate <= +10 dps | yes | roll -0.53 deg, rate -0.9 dps |
| startup: stops 0-2 s not credibly worse | yes | -0.008 [-0.019, +0.003] |
| startup: first-step success >= V05-A - 0.03 | yes | 0.886 vs 0.881 |
| startup: stall <= V05-A + 0.02 | yes | 0.089 vs 0.089 |
| startup: slip <= V05-A + 2 mm/s | yes | 12.2 vs 12.1 |
| startup: peak impact <= V05-A + 0.2 BW | yes | 1.79 vs 1.79 |
| robot: unsafe not worse than V05-A | yes | -0.008 [-0.021, +0.006] |
| robot: unsafe not worse than Goal V2 @0.05 | yes | -0.023 [-0.043, -0.002] |
| robot: stiff/slow not worse | yes | -0.040 [-0.088, +0.008] |
| robot: hard landings <= 1 % and <= V05-A + 0.003 | yes | 0.0016 vs 0.0018 |
| robot: 3 BW stops <= V05-A + 0.01 | yes | 0.000 vs 0.000 |
| robot: late failures <= V05-A + 0.02 | yes | 0.048 vs 0.048 |
| robot: walking progress kept | yes | forward 1.208/1.183, cruise 0.071/0.071, cadence 3.26/3.24, 1 m 0.538/0.530 in 14.4/14.6 s |
| legacy: unsafe not worse than V05-A | yes | -0.013 [-0.032, +0.007] |
| legacy: unsafe not worse than Goal V2 @0.05 | yes | -0.021 [-0.045, +0.003] |
| legacy: stiff/slow not worse | yes | -0.042 [-0.096, +0.012] |
| legacy: hard landings <= 1 % and <= V05-A + 0.003 | yes | 0.0020 vs 0.0019 |
| legacy: 3 BW stops <= V05-A + 0.01 | yes | 0.002 vs 0.002 |
| legacy: late failures <= V05-A + 0.02 | yes | 0.085 vs 0.092 |
| legacy: walking progress kept | yes | forward 1.063/1.041, cruise 0.068/0.068, cadence 3.11/3.15, 1 m 0.456/0.460 in 14.6/14.8 s |

## robot protocol - startup (first 2 s; surge = CoM ahead of the commanded distance at 0-0.6 s)

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| st_stop2s | 0.015 | 0.010 | 0.013 | 0.005 |
| st_pitch_max | 8.113 | 8.269 | 7.930 | 6.405 |
| st_pitch_min | -0.453 | -0.400 | -0.387 | -0.518 |
| st_pitch_rms | 4.222 | 4.372 | 4.256 | 3.740 |
| st_roll_absmax | 5.806 | 5.695 | 5.703 | 5.169 |
| st_roll_rms | 2.643 | 2.576 | 2.602 | 2.353 |
| st_rate_p_peak | 48.635 | 48.690 | 47.610 | 42.650 |
| st_rate_r_peak | 95.520 | 94.704 | 95.062 | 94.121 |
| st_rate_p_rms | 18.048 | 18.035 | 17.594 | 14.874 |
| st_osc_p | 0.142 | 0.150 | 0.099 | 0.071 |
| st_osc_r | 5.218 | 5.086 | 5.216 | 4.997 |
| st_surge_mm_06 | 40.997 | 40.832 | 39.739 | 34.694 |
| st_vx_peak_06 | 0.124 | 0.125 | 0.123 | 0.121 |
| st_t_first_lift | 0.265 | 0.276 | 0.286 | 0.274 |
| st_single_frac | 0.625 | 0.619 | 0.618 | 0.635 |
| st_stance_load_max | 1.586 | 1.563 | 1.587 | 1.574 |
| st_slip_mm_s | 12.168 | 12.001 | 12.065 | 12.173 |
| st_impact_max_bw | 1.783 | 1.766 | 1.790 | 1.788 |
| st_err_sag_06 | 1.820 | 1.818 | 1.784 | 1.690 |
| st_res_sag_06 | 3.810 | 3.848 | 3.703 | 3.353 |
| first_step_success | 0.886 | 0.860 | 0.881 | 0.886 |
| stall | 0.071 | 0.081 | 0.089 | 0.089 |

## robot protocol - full-walk safety and touchdowns

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| unsafe_goal | 0.076 | 0.063 | 0.061 | 0.053 |
| unsafe_stress | 0.088 | 0.073 | 0.070 | 0.058 |
| unsafe_stiffslow3 | 0.150 | 0.119 | 0.130 | 0.091 |
| unsafe_early | 0.014 | 0.009 | 0.013 | 0.005 |
| unsafe_late | 0.058 | 0.051 | 0.048 | 0.048 |
| broke_rate | 0.002 | 0.000 | 0.000 | 0.000 |
| hard25_per_td | 0.002 | 0.002 | 0.002 | 0.002 |
| peak_p99_bw | 2.257 | 2.251 | 2.238 | 2.248 |
| peak_max_bw | 3.083 | 2.955 | 2.944 | 2.969 |
| ds_med_ms | 45.000 | 45.000 | 45.000 | 45.000 |
| ds_lt30_frac | 0.099 | 0.104 | 0.106 | 0.103 |

## robot protocol - walking

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| forward_m | 1.188 | 1.208 | 1.183 | 1.208 |
| cruise_mps | 0.057 | 0.058 | 0.071 | 0.071 |
| avg_speed_mps | 0.054 | 0.055 | 0.063 | 0.065 |
| cadence_steps_s | 3.381 | 3.304 | 3.243 | 3.258 |
| step_len_mm | 15.531 | 18.846 | 18.033 | 18.947 |
| reached_1m | 0.459 | 0.475 | 0.530 | 0.538 |
| time_to_1m_s | 17.257 | 17.105 | 14.637 | 14.433 |
| slip_mm_s | 13.044 | 12.790 | 12.987 | 12.991 |
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.742 | 0.730 | 0.736 | 0.734 |

## legacy protocol - startup (first 2 s; surge = CoM ahead of the commanded distance at 0-0.6 s)

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| st_stop2s | 0.087 | 0.077 | 0.073 | 0.069 |
| st_pitch_max | 5.179 | 5.339 | 5.205 | 4.269 |
| st_pitch_min | -2.570 | -2.394 | -2.456 | -3.328 |
| st_pitch_rms | 3.403 | 3.393 | 3.342 | 3.372 |
| st_roll_absmax | 5.725 | 5.642 | 5.684 | 5.166 |
| st_roll_rms | 2.542 | 2.495 | 2.528 | 2.300 |
| st_rate_p_peak | 47.000 | 47.252 | 46.791 | 44.825 |
| st_rate_r_peak | 95.956 | 95.413 | 95.221 | 93.031 |
| st_rate_p_rms | 18.093 | 17.995 | 17.920 | 16.991 |
| st_osc_p | 0.290 | 0.294 | 0.329 | 0.335 |
| st_osc_r | 4.702 | 4.702 | 4.748 | 4.402 |
| st_surge_mm_06 | 25.199 | 25.574 | 24.285 | 18.996 |
| st_vx_peak_06 | 0.158 | 0.157 | 0.158 | 0.161 |
| st_t_first_lift | 0.116 | 0.115 | 0.117 | 0.117 |
| st_single_frac | 0.616 | 0.611 | 0.611 | 0.616 |
| st_stance_load_max | 1.651 | 1.644 | 1.658 | 1.630 |
| st_slip_mm_s | 13.356 | 13.244 | 13.229 | 13.337 |
| st_impact_max_bw | 1.852 | 1.846 | 1.861 | 1.854 |
| st_err_sag_06 | 1.845 | 1.843 | 1.836 | 1.804 |
| st_res_sag_06 | 3.530 | 3.575 | 3.443 | 3.111 |
| first_step_success | 0.825 | 0.819 | 0.831 | 0.846 |
| stall | 0.108 | 0.110 | 0.102 | 0.121 |

## legacy protocol - full-walk safety and touchdowns

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| unsafe_goal | 0.173 | 0.169 | 0.165 | 0.152 |
| unsafe_stress | 0.180 | 0.180 | 0.177 | 0.163 |
| unsafe_stiffslow3 | 0.233 | 0.242 | 0.250 | 0.208 |
| unsafe_early | 0.081 | 0.073 | 0.073 | 0.067 |
| unsafe_late | 0.083 | 0.088 | 0.092 | 0.085 |
| broke_rate | 0.006 | 0.002 | 0.002 | 0.002 |
| hard25_per_td | 0.002 | 0.002 | 0.002 | 0.002 |
| peak_p99_bw | 2.255 | 2.257 | 2.266 | 2.254 |
| peak_max_bw | 3.223 | 3.045 | 3.058 | 3.135 |
| ds_med_ms | 43.250 | 43.000 | 43.750 | 44.000 |
| ds_lt30_frac | 0.110 | 0.112 | 0.114 | 0.109 |

## legacy protocol - walking

| metric | goal_v2 @0.050 | v04a_500k @0.050 | v05a_450k @0.065 | v06a @0.065 |
|---|---|---|---|---|
| forward_m | 1.046 | 1.057 | 1.041 | 1.063 |
| cruise_mps | 0.056 | 0.057 | 0.068 | 0.068 |
| avg_speed_mps | 0.047 | 0.048 | 0.055 | 0.052 |
| cadence_steps_s | 3.217 | 3.176 | 3.146 | 3.111 |
| step_len_mm | 13.096 | 15.442 | 16.762 | 14.498 |
| reached_1m | 0.377 | 0.383 | 0.460 | 0.456 |
| time_to_1m_s | 17.412 | 17.212 | 14.758 | 14.565 |
| slip_mm_s | 13.359 | 13.154 | 13.254 | 13.201 |
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.733 | 0.723 | 0.733 | 0.729 |

## Paired differences V06-A - V05-A (identical episodes; 95 % CI)

| comparison | mean | 95 % CI | n |
|---|---|---|---|
| robot|st_surge_mm_06 | -5.0445 | [-5.3680, -4.7209] | 394 |
| robot|st_pitch_max | -1.5250 | [-1.6213, -1.4286] | 394 |
| robot|st_pitch_min | -0.1308 | [-0.2013, -0.0603] | 394 |
| robot|st_rate_p_peak | -4.9604 | [-5.6219, -4.2990] | 394 |
| robot|st_pitch_rms | -0.5162 | [-0.5431, -0.4893] | 394 |
| robot|st_roll_absmax | -0.5339 | [-0.6097, -0.4581] | 394 |
| robot|st_rate_r_peak | -0.9405 | [-1.8938, +0.0128] | 394 |
| robot|st_stop2s | -0.0076 | [-0.0187, +0.0035] | 394 |
| robot|first_step_success | +0.0051 | [-0.0231, +0.0332] | 394 |
| robot|stall | +0.0000 | [-0.0223, +0.0223] | 394 |
| robot|st_slip_mm_s | +0.1081 | [-0.0375, +0.2537] | 394 |
| robot|st_impact_max_bw | -0.0020 | [-0.0216, +0.0176] | 394 |
| robot|unsafe | -0.0076 | [-0.0208, +0.0055] | 394 |
| legacy|unsafe | -0.0125 | [-0.0316, +0.0066] | 480 |
| legacy|st_pitch_max | -0.9359 | [-1.0300, -0.8418] | 480 |
| legacy|st_surge_mm_06 | -5.2889 | [-5.6843, -4.8935] | 480 |
| legacy|st_stop2s | -0.0042 | [-0.0242, +0.0159] | 480 |
| robot|unsafe_vs_v2 | -0.0228 | [-0.0433, -0.0024] | 394 |
| robot|stiffslow | -0.0400 | [-0.0876, +0.0076] | 100 |
| robot|forward | +0.0244 | [+0.0095, +0.0393] | 394 |
| robot|reached | +0.0076 | [-0.0103, +0.0256] | 394 |
| legacy|unsafe_vs_v2 | -0.0208 | [-0.0446, +0.0029] | 480 |
| legacy|stiffslow | -0.0417 | [-0.0955, +0.0122] | 120 |
| legacy|forward | +0.0223 | [+0.0024, +0.0423] | 480 |
| legacy|reached | -0.0042 | [-0.0224, +0.0141] | 480 |
