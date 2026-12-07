# V06-B3 review: 0.070 m/s mastery, three experiments

Locked final on V06B3_FINAL (40 seeds / goal cell, both start protocols); 101.6 min. Robot start excludes 77 starts that cannot stand.

**Strongest model passing 0.070 mastery: A.** 0.075 training is not started automatically.

## Experiments

| exp | start | steps | stop | best safe (training) | mastery passes (training) | roll-backs | selected | locked-final mastery |
|---|---|---|---|---|---|---|---|---|
| A | checkpoint_200k.zip | 500000 | plateau | checkpoint_300k | checkpoint_200k, checkpoint_300k, checkpoint_400k | 0 | checkpoint_300k | PASS |
| B | V06-A2 400K (zero residual) | 700000 | plateau | checkpoint_400k | - | 0 | checkpoint_700k | fail |
| C | checkpoint_150k.zip | 850000 | plateau | checkpoint_550k | checkpoint_300k, checkpoint_400k, checkpoint_500k, checkpoint_800k | 0 | checkpoint_500k | fail |

### A: locked-final mastery at 0.070 (PASS)

| criterion | ok | detail |
|---|---|---|
| M1 speed | yes | legacy 0.0748 (A2@.065 0.0697, A2@.070 0.0729; vs .065 CI lo +0.0048); robot 0.0766 (A2@.065 0.0709, A2@.070 0.0745; vs .065 CI lo +0.0055) |
| M2 safety vs A2@0.065 | yes | legacy -0.002 [-0.018, +0.014] n 480; robot +0.012 [-0.005, +0.030] n 403 |
| M3 stiff/slow vs A2@0.065 | yes | +0.005 [-0.032, +0.041] n 222 |
| M4 learned vs A2@0.070 (same command) | yes | cruise (legacy), cruise (robot) |
| M5 impacts | yes | hard/td 0.0011 (A2 0.0015); 3BW 0/883 (A2 1); peak p99 2.20 (A2 2.26) |
| M6 weight transfer | yes | DS median 43 ms (A2 43); DS < 30 ms 0.106 (A2 0.122) |
| M7 startup + hand-over | yes | surge +0.04 mm, pitch -0.03 deg, hand-over rate 30.0 (31.3), osc 3.45/8.35 |
| M8 gait | yes | cadence 3.18 (3.18), step 15.0 mm (13.9), forward 1.08 |
| M9 1 m | yes | 0.510 in 13.7 s (A2 0.481 in 14.6 s) |
| M10 late failures | yes | legacy 0.058 (0.065), robot 0.052 (0.040) |

### B: locked-final mastery at 0.070 (FAIL)

| criterion | ok | detail |
|---|---|---|
| M1 speed | yes | legacy 0.0734 (A2@.065 0.0697, A2@.070 0.0729; vs .065 CI lo +0.0032); robot 0.0750 (A2@.065 0.0709, A2@.070 0.0745; vs .065 CI lo +0.0039) |
| M2 safety vs A2@0.065 | yes | legacy +0.006 [-0.010, +0.022] n 480; robot +0.005 [-0.009, +0.019] n 403 |
| M3 stiff/slow vs A2@0.065 | yes | +0.005 [-0.025, +0.034] n 222 |
| M4 learned vs A2@0.070 (same command) | yes | cruise (legacy), cruise (robot) |
| M5 impacts | yes | hard/td 0.0009 (A2 0.0015); 3BW 0/883 (A2 1); peak p99 2.19 (A2 2.26) |
| M6 weight transfer | yes | DS median 43 ms (A2 43); DS < 30 ms 0.113 (A2 0.122) |
| M7 startup + hand-over | yes | surge +0.04 mm, pitch -0.03 deg, hand-over rate 29.7 (31.3), osc 3.37/8.61 |
| M8 gait | **NO** | cadence 3.14 (3.18), step 12.5 mm (13.9), forward 1.05 |
| M9 1 m | yes | 0.490 in 14.1 s (A2 0.481 in 14.6 s) |
| M10 late failures | yes | legacy 0.067 (0.065), robot 0.045 (0.040) |

### C: locked-final mastery at 0.070 (FAIL)

| criterion | ok | detail |
|---|---|---|
| M1 speed | yes | legacy 0.0750 (A2@.065 0.0697, A2@.070 0.0729; vs .065 CI lo +0.0049); robot 0.0763 (A2@.065 0.0709, A2@.070 0.0745; vs .065 CI lo +0.0050) |
| M2 safety vs A2@0.065 | **NO** | legacy +0.010 [-0.006, +0.027] n 480; robot +0.017 [+0.003, +0.032] n 403 |
| M3 stiff/slow vs A2@0.065 | yes | +0.000 [-0.031, +0.031] n 222 |
| M4 learned vs A2@0.070 (same command) | **NO** | cruise (legacy), cruise (robot); unsafe mean above A2@0.070 |
| M5 impacts | yes | hard/td 0.0007 (A2 0.0015); 3BW 0/883 (A2 1); peak p99 2.21 (A2 2.26) |
| M6 weight transfer | yes | DS median 42 ms (A2 43); DS < 30 ms 0.116 (A2 0.122) |
| M7 startup + hand-over | yes | surge +0.04 mm, pitch -0.03 deg, hand-over rate 29.8 (31.3), osc 3.43/8.26 |
| M8 gait | **NO** | cadence 3.17 (3.18), step 13.8 mm (13.9), forward 1.07 |
| M9 1 m | yes | 0.492 in 13.9 s (A2 0.481 in 14.6 s) |
| M10 late failures | yes | legacy 0.071 (0.065), robot 0.057 (0.040) |

## legacy start, command 0.065 m/s

| metric | v06a2@0.065 | A@0.065 | B@0.065 | C@0.065 |
|---|---|---|---|---|
| cruise_mps | 0.070 | 0.071 | 0.070 | 0.071 |
| cruise_ratio | 1.072 | 1.097 | 1.077 | 1.096 |
| unsafe_goal | 0.121 | 0.119 | 0.121 | 0.121 |
| unsafe_stiffslow3 | 0.167 | 0.167 | 0.150 | 0.142 |
| unsafe_early | 0.056 | 0.056 | 0.056 | 0.056 |
| unsafe_late | 0.065 | 0.062 | 0.065 | 0.065 |
| broke_rate | 0.002 | 0.000 | 0.000 | 0.000 |
| hard25_per_td | 0.001 | 0.001 | 0.001 | 0.001 |
| peak_p99_bw | 2.256 | 2.197 | 2.197 | 2.209 |
| peak_max_bw | 3.021 | 2.939 | 2.900 | 2.878 |
| ds_med_ms | 43.000 | 43.000 | 42.000 | 42.000 |
| ds_lt30_frac | 0.122 | 0.110 | 0.115 | 0.116 |
| st_surge_mm_06 | 6.957 | 6.957 | 6.957 | 6.957 |
| st_pitch_max | 3.248 | 3.252 | 3.250 | 3.252 |
| st_roll_absmax | 5.151 | 5.151 | 5.153 | 5.153 |
| ho_rate_p_peak | 31.300 | 30.097 | 29.966 | 30.022 |
| ho_osc_p | 3.779 | 3.360 | 3.300 | 3.406 |
| step_len_mm | 13.862 | 14.027 | 12.548 | 13.212 |
| cadence_steps_s | 3.184 | 3.189 | 3.152 | 3.172 |
| forward_m | 1.104 | 1.099 | 1.070 | 1.096 |
| reached_1m | 0.481 | 0.487 | 0.479 | 0.477 |
| time_to_1m_s | 14.619 | 14.333 | 14.669 | 14.418 |
| speed_ratio_p99 | 0.718 | 0.710 | 0.695 | 0.711 |
| tau_ratio_p99 | 0.419 | 0.416 | 0.417 | 0.416 |

## robot start, command 0.065 m/s

| metric | v06a2@0.065 | A@0.065 | B@0.065 | C@0.065 |
|---|---|---|---|---|
| cruise_mps | 0.071 | 0.073 | 0.071 | 0.073 |
| cruise_ratio | 1.091 | 1.123 | 1.095 | 1.116 |
| unsafe_goal | 0.042 | 0.032 | 0.047 | 0.052 |
| unsafe_stiffslow3 | 0.069 | 0.049 | 0.059 | 0.069 |
| unsafe_early | 0.002 | 0.002 | 0.002 | 0.002 |
| unsafe_late | 0.040 | 0.030 | 0.045 | 0.050 |
| broke_rate | 0.000 | 0.000 | 0.000 | 0.000 |
| hard25_per_td | 0.001 | 0.001 | 0.001 | 0.000 |
| peak_p99_bw | 2.217 | 2.163 | 2.171 | 2.182 |
| peak_max_bw | 2.772 | 2.936 | 2.821 | 2.646 |
| ds_med_ms | 45.000 | 45.500 | 45.000 | 44.500 |
| ds_lt30_frac | 0.103 | 0.093 | 0.095 | 0.095 |
| st_surge_mm_06 | 18.625 | 18.625 | 18.625 | 18.625 |
| st_pitch_max | 5.431 | 5.434 | 5.433 | 5.434 |
| st_roll_absmax | 4.989 | 4.988 | 4.991 | 4.992 |
| ho_rate_p_peak | 31.255 | 30.076 | 29.823 | 29.975 |
| ho_osc_p | 3.759 | 3.457 | 3.340 | 3.459 |
| step_len_mm | 18.549 | 19.396 | 17.238 | 17.797 |
| cadence_steps_s | 3.318 | 3.317 | 3.288 | 3.305 |
| forward_m | 1.211 | 1.214 | 1.179 | 1.193 |
| reached_1m | 0.561 | 0.561 | 0.538 | 0.526 |
| time_to_1m_s | 14.414 | 14.076 | 14.381 | 14.155 |
| speed_ratio_p99 | 0.724 | 0.718 | 0.698 | 0.716 |
| tau_ratio_p99 | 0.415 | 0.412 | 0.415 | 0.413 |

## legacy start, command 0.070 m/s

| metric | v06a2@0.070 | A@0.070 | B@0.070 | C@0.070 | goal_v2@0.070 | v04a_500k@0.070 | v05a_450k@0.070 |
|---|---|---|---|---|---|---|---|
| cruise_mps | 0.073 | 0.075 | 0.073 | 0.075 | 0.069 | 0.072 | 0.072 |
| cruise_ratio | 1.042 | 1.069 | 1.048 | 1.071 | 0.991 | 1.023 | 1.034 |
| unsafe_goal | 0.129 | 0.119 | 0.127 | 0.131 | 0.185 | 0.173 | 0.142 |
| unsafe_stiffslow3 | 0.175 | 0.158 | 0.167 | 0.167 | 0.267 | 0.250 | 0.192 |
| unsafe_early | 0.060 | 0.060 | 0.060 | 0.060 | 0.092 | 0.079 | 0.071 |
| unsafe_late | 0.069 | 0.058 | 0.067 | 0.071 | 0.094 | 0.094 | 0.071 |
| broke_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.002 | 0.000 |
| hard25_per_td | 0.002 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| peak_p99_bw | 2.248 | 2.200 | 2.195 | 2.210 | 2.257 | 2.265 | 2.266 |
| peak_max_bw | 3.229 | 2.955 | 2.982 | 2.937 | 3.076 | 3.016 | 2.901 |
| ds_med_ms | 43.000 | 43.000 | 43.000 | 42.000 | 43.000 | 42.000 | 42.250 |
| ds_lt30_frac | 0.118 | 0.106 | 0.113 | 0.116 | 0.113 | 0.120 | 0.127 |
| st_surge_mm_06 | 6.975 | 6.975 | 6.975 | 6.975 | 23.780 | 24.267 | 22.844 |
| st_pitch_max | 3.234 | 3.238 | 3.236 | 3.237 | 4.852 | 5.036 | 4.987 |
| st_roll_absmax | 5.146 | 5.146 | 5.148 | 5.148 | 5.833 | 5.763 | 5.828 |
| ho_rate_p_peak | 31.199 | 29.982 | 29.909 | 29.888 | 35.845 | 35.464 | 35.420 |
| ho_osc_p | 3.753 | 3.322 | 3.305 | 3.380 | 4.396 | 4.197 | 4.143 |
| step_len_mm | 13.454 | 14.978 | 12.487 | 13.806 | 12.915 | 14.143 | 15.478 |
| cadence_steps_s | 3.175 | 3.179 | 3.142 | 3.165 | 3.290 | 3.259 | 3.220 |
| forward_m | 1.086 | 1.084 | 1.053 | 1.074 | 1.011 | 1.037 | 1.060 |
| reached_1m | 0.487 | 0.510 | 0.490 | 0.492 | 0.448 | 0.448 | 0.481 |
| time_to_1m_s | 14.146 | 13.733 | 14.083 | 13.861 | 14.619 | 14.276 | 14.389 |
| speed_ratio_p99 | 0.721 | 0.713 | 0.698 | 0.713 | 0.731 | 0.725 | 0.726 |
| tau_ratio_p99 | 0.419 | 0.415 | 0.418 | 0.416 | 0.439 | 0.432 | 0.430 |

## robot start, command 0.070 m/s

| metric | v06a2@0.070 | A@0.070 | B@0.070 | C@0.070 | goal_v2@0.070 | v04a_500k@0.070 | v05a_450k@0.070 |
|---|---|---|---|---|---|---|---|
| cruise_mps | 0.074 | 0.077 | 0.075 | 0.076 | 0.072 | 0.074 | 0.075 |
| cruise_ratio | 1.064 | 1.094 | 1.072 | 1.090 | 1.028 | 1.052 | 1.065 |
| unsafe_goal | 0.057 | 0.055 | 0.047 | 0.060 | 0.084 | 0.072 | 0.055 |
| unsafe_stiffslow3 | 0.088 | 0.088 | 0.078 | 0.069 | 0.137 | 0.118 | 0.069 |
| unsafe_early | 0.002 | 0.002 | 0.002 | 0.002 | 0.012 | 0.010 | 0.005 |
| unsafe_late | 0.055 | 0.052 | 0.045 | 0.057 | 0.072 | 0.062 | 0.050 |
| broke_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 |
| hard25_per_td | 0.001 | 0.000 | 0.001 | 0.000 | 0.001 | 0.001 | 0.001 |
| peak_p99_bw | 2.217 | 2.167 | 2.168 | 2.174 | 2.226 | 2.223 | 2.216 |
| peak_max_bw | 2.809 | 2.972 | 2.784 | 2.941 | 3.134 | 2.805 | 2.832 |
| ds_med_ms | 45.500 | 46.000 | 46.000 | 44.500 | 45.250 | 45.000 | 45.000 |
| ds_lt30_frac | 0.101 | 0.095 | 0.095 | 0.096 | 0.098 | 0.103 | 0.105 |
| st_surge_mm_06 | 18.661 | 18.661 | 18.661 | 18.661 | 41.086 | 40.693 | 39.577 |
| st_pitch_max | 5.403 | 5.406 | 5.405 | 5.405 | 8.058 | 8.165 | 7.887 |
| st_roll_absmax | 4.993 | 4.992 | 4.995 | 4.996 | 5.773 | 5.650 | 5.689 |
| ho_rate_p_peak | 31.120 | 29.962 | 29.681 | 29.819 | 34.994 | 34.373 | 34.449 |
| ho_osc_p | 3.757 | 3.447 | 3.367 | 3.427 | 4.747 | 4.391 | 4.383 |
| step_len_mm | 19.261 | 20.082 | 17.629 | 18.543 | 17.742 | 18.090 | 18.571 |
| cadence_steps_s | 3.308 | 3.311 | 3.287 | 3.295 | 3.397 | 3.328 | 3.312 |
| forward_m | 1.194 | 1.192 | 1.169 | 1.179 | 1.164 | 1.177 | 1.189 |
| reached_1m | 0.556 | 0.568 | 0.543 | 0.556 | 0.501 | 0.506 | 0.538 |
| time_to_1m_s | 13.791 | 13.526 | 13.725 | 13.615 | 14.343 | 14.088 | 13.991 |
| speed_ratio_p99 | 0.726 | 0.721 | 0.702 | 0.720 | 0.739 | 0.730 | 0.729 |
| tau_ratio_p99 | 0.415 | 0.412 | 0.415 | 0.413 | 0.430 | 0.422 | 0.419 |

## legacy start, command 0.075 m/s

| metric | v06a2@0.075 | A@0.075 | B@0.075 | C@0.075 |
|---|---|---|---|---|
| cruise_mps | 0.076 | 0.078 | 0.077 | 0.078 |
| cruise_ratio | 1.010 | 1.039 | 1.020 | 1.040 |
| unsafe_goal | 0.133 | 0.135 | 0.131 | 0.135 |
| unsafe_stiffslow3 | 0.183 | 0.217 | 0.183 | 0.192 |
| unsafe_early | 0.060 | 0.060 | 0.060 | 0.060 |
| unsafe_late | 0.073 | 0.075 | 0.071 | 0.075 |
| broke_rate | 0.000 | 0.002 | 0.000 | 0.000 |
| hard25_per_td | 0.002 | 0.001 | 0.001 | 0.001 |
| peak_p99_bw | 2.252 | 2.202 | 2.200 | 2.210 |
| peak_max_bw | 2.880 | 3.084 | 2.812 | 2.924 |
| ds_med_ms | 43.000 | 43.000 | 43.000 | 43.000 |
| ds_lt30_frac | 0.120 | 0.108 | 0.112 | 0.116 |
| st_surge_mm_06 | 6.995 | 6.995 | 6.995 | 6.995 |
| st_pitch_max | 3.215 | 3.219 | 3.218 | 3.219 |
| st_roll_absmax | 5.152 | 5.151 | 5.153 | 5.154 |
| ho_rate_p_peak | 31.141 | 29.849 | 29.802 | 29.771 |
| ho_osc_p | 3.728 | 3.355 | 3.325 | 3.366 |
| step_len_mm | 13.438 | 13.820 | 12.993 | 14.744 |
| cadence_steps_s | 3.170 | 3.171 | 3.151 | 3.158 |
| forward_m | 1.068 | 1.064 | 1.042 | 1.053 |
| reached_1m | 0.500 | 0.500 | 0.490 | 0.498 |
| time_to_1m_s | 13.706 | 13.255 | 13.585 | 13.369 |
| speed_ratio_p99 | 0.723 | 0.715 | 0.700 | 0.715 |
| tau_ratio_p99 | 0.419 | 0.416 | 0.419 | 0.416 |

## robot start, command 0.075 m/s

| metric | v06a2@0.075 | A@0.075 | B@0.075 | C@0.075 |
|---|---|---|---|---|
| cruise_mps | 0.078 | 0.080 | 0.079 | 0.080 |
| cruise_ratio | 1.041 | 1.068 | 1.047 | 1.060 |
| unsafe_goal | 0.065 | 0.062 | 0.067 | 0.060 |
| unsafe_stiffslow3 | 0.118 | 0.088 | 0.098 | 0.078 |
| unsafe_early | 0.000 | 0.000 | 0.000 | 0.000 |
| unsafe_late | 0.065 | 0.062 | 0.067 | 0.060 |
| broke_rate | 0.000 | 0.000 | 0.000 | 0.000 |
| hard25_per_td | 0.001 | 0.000 | 0.000 | 0.000 |
| peak_p99_bw | 2.216 | 2.176 | 2.171 | 2.179 |
| peak_max_bw | 2.795 | 2.867 | 2.626 | 2.695 |
| ds_med_ms | 45.500 | 46.000 | 45.000 | 45.000 |
| ds_lt30_frac | 0.104 | 0.095 | 0.094 | 0.099 |
| st_surge_mm_06 | 18.702 | 18.702 | 18.702 | 18.702 |
| st_pitch_max | 5.382 | 5.385 | 5.384 | 5.385 |
| st_roll_absmax | 4.993 | 4.993 | 4.995 | 4.997 |
| ho_rate_p_peak | 31.088 | 29.971 | 29.737 | 29.812 |
| ho_osc_p | 3.824 | 3.457 | 3.400 | 3.422 |
| step_len_mm | 19.461 | 20.435 | 18.129 | 19.108 |
| cadence_steps_s | 3.308 | 3.306 | 3.277 | 3.298 |
| forward_m | 1.181 | 1.174 | 1.148 | 1.167 |
| reached_1m | 0.561 | 0.573 | 0.558 | 0.571 |
| time_to_1m_s | 13.279 | 13.013 | 13.323 | 13.123 |
| speed_ratio_p99 | 0.729 | 0.723 | 0.705 | 0.723 |
| tau_ratio_p99 | 0.415 | 0.413 | 0.415 | 0.413 |

## Paired comparisons between experiments at 0.070 (identical episodes; 95 % CI)

| comparison | mean | 95 % CI | n |
|---|---|---|---|
| legacy|unsafe|A-B@0.070 | -0.0083 | [-0.0247, +0.0080] | 480 |
| legacy|cruise_mps|A-B@0.070 | +0.0016 | [+0.0013, +0.0019] | 439 |
| legacy|late|A-B@0.070 | -0.0083 | [-0.0247, +0.0080] | 480 |
| legacy|st_surge_mm_06|A-B@0.070 | +0.0000 | [+0.0000, +0.0000] | 480 |
| legacy|stiffslow|A-B@0.070 | -0.0083 | [-0.0627, +0.0460] | 120 |
| robot|unsafe|A-B@0.070 | +0.0074 | [-0.0054, +0.0203] | 403 |
| robot|cruise_mps|A-B@0.070 | +0.0017 | [+0.0015, +0.0020] | 398 |
| robot|late|A-B@0.070 | +0.0074 | [-0.0054, +0.0203] | 403 |
| robot|st_surge_mm_06|A-B@0.070 | +0.0000 | [+0.0000, +0.0000] | 403 |
| robot|stiffslow|A-B@0.070 | +0.0098 | [-0.0236, +0.0432] | 102 |
| legacy|unsafe|A-C@0.070 | -0.0125 | [-0.0298, +0.0048] | 480 |
| legacy|cruise_mps|A-C@0.070 | +0.0000 | [-0.0003, +0.0004] | 439 |
| legacy|late|A-C@0.070 | -0.0125 | [-0.0298, +0.0048] | 480 |
| legacy|st_surge_mm_06|A-C@0.070 | +0.0000 | [+0.0000, +0.0000] | 480 |
| legacy|stiffslow|A-C@0.070 | -0.0083 | [-0.0627, +0.0460] | 120 |
| robot|unsafe|A-C@0.070 | -0.0050 | [-0.0218, +0.0119] | 403 |
| robot|cruise_mps|A-C@0.070 | +0.0005 | [+0.0002, +0.0008] | 398 |
| robot|late|A-C@0.070 | -0.0050 | [-0.0218, +0.0119] | 403 |
| robot|st_surge_mm_06|A-C@0.070 | +0.0000 | [+0.0000, +0.0000] | 403 |
| robot|stiffslow|A-C@0.070 | +0.0196 | [-0.0188, +0.0580] | 102 |
| legacy|unsafe|B-C@0.070 | -0.0042 | [-0.0205, +0.0122] | 480 |
| legacy|cruise_mps|B-C@0.070 | -0.0016 | [-0.0019, -0.0013] | 440 |
| legacy|late|B-C@0.070 | -0.0042 | [-0.0205, +0.0122] | 480 |
| legacy|st_surge_mm_06|B-C@0.070 | +0.0000 | [+0.0000, +0.0000] | 480 |
| legacy|stiffslow|B-C@0.070 | +0.0000 | [-0.0519, +0.0519] | 120 |
| robot|unsafe|B-C@0.070 | -0.0124 | [-0.0299, +0.0051] | 403 |
| robot|cruise_mps|B-C@0.070 | -0.0012 | [-0.0014, -0.0010] | 396 |
| robot|late|B-C@0.070 | -0.0124 | [-0.0299, +0.0051] | 403 |
| robot|st_surge_mm_06|B-C@0.070 | +0.0000 | [+0.0000, +0.0000] | 403 |
| robot|stiffslow|B-C@0.070 | +0.0098 | [-0.0333, +0.0529] | 102 |
