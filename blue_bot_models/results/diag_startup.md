# V06 startup diagnosis (evaluation only)

V06_PROBE seeds, 16 per cell; cells nominal, m_shell, com_fwd15, com_fwd22, com_back15, stiff_slow, lean_fwd, lean_back, backfall (aggregates exclude `nominal`). Runtime 4.6 min. Values: mean (95% half-width). Pitch/roll relative to t = 0; + pitch = nose forward.

## A. Start conditions

| policy / start | stop2s | pitch_max | pitch_min | roll_absmax | rate_p_peak | rate_r_peak | osc_p | surge_mm_06 | vx_peak_06 | cf_sup_max | t_first_lift | stance_load_max | slip_mm_s | impact_max_bw | err_sag_06 | init_target_err_deg | res_sag_06 | res_sag_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| goal_v2|std | 0.062 (0.042) | 4.72 (0.68) | -2.91 (0.57) | 5.94 (0.26) | 47.3 (2.4) | 99 (3.1) | 0.383 (0.15) | 22 (3.1) | 0.155 (0.01) | -4 (3.3) | 0.12 (0.029) | 1.68 (0.048) | 12.4 (0.4) | 1.91 (0.042) | 1.86 (0.048) | 2.99 (0.12) | 3.43 (0.12) | 4.48 (0.076) |
| goal_v2|robot | 0.148 (0.062) | 7.09 (0.59) | -1.28 (0.4) | 5.12 (0.31) | 46.7 (1.6) | 85.2 (5.2) | 0.094 (0.067) | 33.6 (2.9) | 0.108 (0.008) | -5.83 (4.3) | 0.282 (0.028) | 1.5 (0.058) | 10.6 (0.51) | 1.65 (0.061) | 1.95 (0.059) | 1.96 (0.11) | 3.38 (0.16) | 4.22 (0.18) |
| goal_v2|robot+cmd0 | 0.164 (0.064) | 7.2 (0.6) | -1.24 (0.4) | 5.08 (0.3) | 46.5 (1.5) | 82.9 (5.2) | 0.094 (0.067) | 33.3 (2.8) | 0.105 (0.008) | -5.95 (4.3) | 0.279 (0.025) | 1.47 (0.056) | 10.3 (0.48) | 1.63 (0.061) | 1.95 (0.059) | 1.96 (0.11) | 3.38 (0.16) | 4.2 (0.18) |
| goal_v2|robot+instant | 0.156 (0.063) | 6.09 (0.53) | -1.65 (0.41) | 5.36 (0.33) | 46.2 (1.8) | 90.4 (5.2) | 0.266 (0.12) | 37.7 (3.1) | 0.135 (0.009) | -4.96 (4.3) | 0.25 (0.017) | 1.54 (0.063) | 11.7 (0.61) | 1.72 (0.066) | 2 (0.059) | 1.96 (0.11) | 3.45 (0.15) | 4.28 (0.17) |
| goal_v2|robot+nodelay | 0.133 (0.059) | 6.32 (0.5) | -1.19 (0.41) | 4.54 (0.26) | 41.6 (1.3) | 72.5 (4.1) | 0.086 (0.058) | 31.1 (2.7) | 0.105 (0.007) | -8.08 (4.1) | 0.217 (0.025) | 1.36 (0.046) | 10.1 (0.46) | 1.62 (0.061) | 1.93 (0.057) | 1.96 (0.11) | 3.17 (0.15) | 4.09 (0.18) |
| juan_500k|std | 0.055 (0.04) | 5.14 (0.67) | -2.58 (0.6) | 6.14 (0.28) | 46.2 (2.2) | 99 (3) | 0.43 (0.15) | 21.4 (3) | 0.148 (0.01) | -3.04 (3.3) | 0.125 (0.03) | 1.82 (0.066) | 11.9 (0.41) | 2.1 (0.05) | 1.85 (0.047) | 2.99 (0.12) | 3.31 (0.12) | 4.35 (0.073) |
| juan_500k|robot | 0.141 (0.06) | 7.34 (0.62) | -1.16 (0.41) | 5.18 (0.31) | 45.6 (1.7) | 85.8 (5.2) | 0.062 (0.052) | 31.8 (2.8) | 0.1 (0.007) | -5.08 (4.3) | 0.322 (0.031) | 1.66 (0.091) | 10.2 (0.47) | 1.94 (0.087) | 1.96 (0.059) | 1.96 (0.11) | 3.27 (0.15) | 4.11 (0.18) |
| juan_500k|robot+cmd0 | 0.125 (0.058) | 7.44 (0.62) | -1.1 (0.4) | 5.14 (0.3) | 45 (1.6) | 83.5 (5.3) | 0.062 (0.056) | 31.5 (2.8) | 0.097 (0.007) | -5.19 (4.3) | 0.31 (0.03) | 1.64 (0.087) | 10 (0.47) | 1.9 (0.082) | 1.96 (0.059) | 1.96 (0.11) | 3.27 (0.15) | 4.09 (0.18) |
| juan_500k|robot+instant | 0.195 (0.069) | 6.39 (0.56) | -1.36 (0.4) | 5.27 (0.32) | 45.7 (1.7) | 90.2 (5.3) | 0.156 (0.093) | 35.3 (3) | 0.133 (0.009) | -4.11 (4.3) | 0.271 (0.024) | 1.7 (0.091) | 11.8 (0.65) | 2.04 (0.098) | 2 (0.059) | 1.96 (0.11) | 3.33 (0.14) | 4.16 (0.17) |
| juan_500k|robot+nodelay | 0.125 (0.058) | 6.65 (0.53) | -1.05 (0.41) | 4.57 (0.28) | 41.2 (1.3) | 74.3 (4.2) | 0.039 (0.034) | 30.1 (2.7) | 0.106 (0.007) | -7.05 (4.1) | 0.25 (0.034) | 1.4 (0.049) | 10.1 (0.46) | 1.89 (0.08) | 1.93 (0.058) | 1.96 (0.11) | 3.04 (0.14) | 3.88 (0.16) |
| v04a_500k|std | 0.07 (0.044) | 4.9 (0.67) | -2.79 (0.57) | 5.85 (0.24) | 47 (2.3) | 97.1 (3) | 0.367 (0.15) | 22.8 (3) | 0.155 (0.01) | -3.56 (3.3) | 0.117 (0.028) | 1.68 (0.047) | 12.4 (0.37) | 1.91 (0.042) | 1.86 (0.048) | 2.99 (0.12) | 3.48 (0.12) | 4.51 (0.071) |
| v04a_500k|robot | 0.141 (0.06) | 7.24 (0.6) | -1.27 (0.41) | 5.02 (0.29) | 47.1 (1.6) | 84.3 (4.9) | 0.078 (0.06) | 33.5 (2.9) | 0.108 (0.008) | -5.67 (4.3) | 0.287 (0.031) | 1.5 (0.056) | 10.6 (0.54) | 1.65 (0.06) | 1.95 (0.06) | 1.96 (0.11) | 3.42 (0.16) | 4.25 (0.18) |
| v04a_500k|robot+cmd0 | 0.148 (0.062) | 7.33 (0.61) | -1.25 (0.41) | 4.97 (0.29) | 47.2 (1.6) | 82.7 (4.9) | 0.094 (0.067) | 33.1 (2.8) | 0.105 (0.007) | -5.82 (4.3) | 0.294 (0.032) | 1.48 (0.054) | 10.2 (0.48) | 1.62 (0.059) | 1.95 (0.06) | 1.96 (0.11) | 3.41 (0.16) | 4.23 (0.18) |
| v04a_500k|robot+instant | 0.141 (0.06) | 6.37 (0.55) | -1.58 (0.41) | 5.2 (0.31) | 47.6 (1.8) | 88.8 (5) | 0.258 (0.12) | 38.3 (3.2) | 0.138 (0.009) | -4.31 (4.4) | 0.25 (0.024) | 1.58 (0.067) | 11.6 (0.59) | 1.74 (0.067) | 2.01 (0.06) | 1.96 (0.11) | 3.54 (0.15) | 4.34 (0.17) |
| v04a_500k|robot+nodelay | 0.125 (0.058) | 6.49 (0.52) | -1.16 (0.41) | 4.5 (0.26) | 41.5 (1.3) | 72.8 (4) | 0.094 (0.063) | 30.8 (2.7) | 0.103 (0.007) | -7.93 (4.1) | 0.248 (0.031) | 1.37 (0.047) | 10.3 (0.48) | 1.62 (0.06) | 1.93 (0.058) | 1.96 (0.11) | 3.19 (0.15) | 4.13 (0.17) |
| v05a_450k|std | 0.062 (0.042) | 4.93 (0.63) | -2.86 (0.57) | 5.91 (0.26) | 47.4 (2.1) | 96.6 (3) | 0.516 (0.16) | 21.4 (3) | 0.155 (0.01) | -4.23 (3.3) | 0.111 (0.025) | 1.7 (0.049) | 12.2 (0.39) | 1.9 (0.042) | 1.86 (0.047) | 2.99 (0.12) | 3.35 (0.12) | 4.47 (0.073) |
| v05a_450k|robot | 0.141 (0.06) | 7.01 (0.6) | -1.29 (0.41) | 5.01 (0.29) | 46.3 (1.6) | 84.1 (5) | 0.062 (0.052) | 32.4 (2.8) | 0.105 (0.008) | -6.49 (4.2) | 0.298 (0.03) | 1.49 (0.056) | 10.4 (0.51) | 1.67 (0.061) | 1.93 (0.061) | 1.96 (0.11) | 3.29 (0.15) | 4.21 (0.18) |
| v05a_450k|robot+cmd0 | 0.148 (0.062) | 7.12 (0.6) | -1.27 (0.41) | 5 (0.29) | 46.3 (1.6) | 82.2 (4.9) | 0.078 (0.06) | 32 (2.8) | 0.103 (0.008) | -6.55 (4.2) | 0.307 (0.034) | 1.48 (0.055) | 10.2 (0.48) | 1.64 (0.059) | 1.93 (0.061) | 1.96 (0.11) | 3.28 (0.15) | 4.18 (0.18) |
| v05a_450k|robot+instant | 0.148 (0.062) | 6.05 (0.54) | -1.55 (0.41) | 5.12 (0.3) | 46 (1.8) | 88.4 (5.1) | 0.25 (0.11) | 36.9 (3.1) | 0.132 (0.008) | -5.58 (4.2) | 0.257 (0.018) | 1.58 (0.067) | 11.6 (0.61) | 1.73 (0.067) | 1.98 (0.061) | 1.96 (0.11) | 3.43 (0.14) | 4.32 (0.17) |
| v05a_450k|robot+nodelay | 0.133 (0.059) | 6.2 (0.52) | -1.15 (0.4) | 4.58 (0.27) | 40.6 (1.2) | 72.9 (4.1) | 0.062 (0.047) | 29.8 (2.6) | 0.102 (0.007) | -8.5 (4) | 0.246 (0.031) | 1.38 (0.048) | 10.3 (0.49) | 1.64 (0.062) | 1.91 (0.059) | 1.96 (0.11) | 3.07 (0.14) | 4.07 (0.17) |
| ref_only|std | 0.18 (0.067) | 0.837 (0.3) | -7.48 (0.78) | 2.44 (0.12) | 32.5 (2) | 40.2 (2.2) | 0.039 (0.04) | -0.395 (1.5) | 0.1 (0.012) | -13.8 (2.2) | 0.352 (0.12) | 1.3 (0.06) | 4.57 (0.21) | 1.54 (0.055) | 1.37 (0.061) | 2.99 (0.12) | 0 (0) | 0 (0) |
| ref_only|robot | 0.156 (0.063) | 0.346 (0.17) | -4.05 (0.34) | 2.35 (0.13) | 22.5 (1.6) | 39.2 (2.6) | 0.047 (0.043) | 0.666 (0.47) | 0.012 (0.003) | -25.2 (3.4) | 1.52 (0.086) | 0.947 (0.043) | 3.27 (0.15) | 1.12 (0.043) | 1.43 (0.089) | 1.96 (0.11) | 0 (0) | 0 (0) |
| ref_only|robot+cmd0 | 0.133 (0.059) | 0.342 (0.17) | -3.69 (0.32) | 2.34 (0.13) | 21.5 (1.5) | 38.1 (2.4) | 0.047 (0.043) | 0.665 (0.47) | 0.012 (0.003) | -25.2 (3.4) | 1.48 (0.1) | 0.938 (0.044) | 3.16 (0.15) | 1.11 (0.042) | 1.43 (0.089) | 1.96 (0.11) | 0 (0) | 0 (0) |
| ref_only|robot+instant | 0.195 (0.069) | 0.387 (0.17) | -5.14 (0.34) | 2.42 (0.15) | 24.9 (1.6) | 39.6 (2.6) | 0.078 (0.051) | 0.68 (0.47) | 0.014 (0.003) | -25.2 (3.4) | 1.43 (0.073) | 0.984 (0.041) | 4.97 (0.23) | 1.13 (0.044) | 1.45 (0.088) | 1.96 (0.11) | 0 (0) | 0 (0) |
| ref_only|robot+nodelay | 0.172 (0.066) | 0.342 (0.17) | -4.29 (0.35) | 2.37 (0.13) | 22.4 (1.6) | 39.6 (2.6) | 0.039 (0.034) | 0.627 (0.45) | 0.013 (0.003) | -25.2 (3.4) | 1.61 (0.073) | 0.836 (0.022) | 3.51 (0.17) | 1.15 (0.044) | 1.41 (0.091) | 1.96 (0.11) | 0 (0) | 0 (0) |

## B. Residual gated to 0 until 0.6 s, full by 1.4 s (robot start)

| policy | stop2s | pitch_max | pitch_min | roll_absmax | rate_p_peak | rate_r_peak | osc_p | surge_mm_06 | vx_peak_06 | cf_sup_max | t_first_lift | stance_load_max | slip_mm_s | impact_max_bw | err_sag_06 | init_target_err_deg | res_sag_06 | res_sag_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| goal_v2 | 0.188 (0.068) | 4.57 (0.5) | -4.07 (0.39) | 6.17 (0.49) | 43.8 (2) | 84.1 (6) | 0.609 (0.095) | 0.666 (0.47) | 0.012 (0.003) | -20.5 (3.6) | 1.1 (0.028) | 1.56 (0.088) | 5.37 (0.28) | 1.77 (0.09) | 1.43 (0.089) | 1.96 (0.11) | 0 (0) | 1.92 (0.14) |
| juan_500k | 0.141 (0.06) | 5.38 (0.53) | -2.71 (0.37) | 6.38 (0.48) | 40.6 (1.8) | 85.9 (6) | 0.453 (0.092) | 0.599 (0.45) | 0.01 (0.003) | -17.8 (3.7) | 1.07 (0.021) | 1.66 (0.1) | 5.25 (0.26) | 1.93 (0.1) | 1.43 (0.09) | 1.96 (0.11) | 0 (0) | 1.95 (0.13) |
| v04a_500k | 0.195 (0.069) | 4.86 (0.54) | -4.3 (0.4) | 6.08 (0.49) | 46 (2.1) | 82.6 (5.9) | 0.625 (0.1) | 0.666 (0.47) | 0.012 (0.003) | -19.4 (3.7) | 1.1 (0.028) | 1.55 (0.088) | 5.39 (0.27) | 1.77 (0.091) | 1.43 (0.089) | 1.96 (0.11) | 0 (0) | 1.91 (0.14) |
| v05a_450k | 0.227 (0.073) | 5.01 (0.58) | -4.23 (0.39) | 6.2 (0.49) | 46.3 (2.1) | 81.8 (6) | 0.602 (0.098) | 0.666 (0.47) | 0.012 (0.003) | -18.8 (3.7) | 1.09 (0.028) | 1.56 (0.091) | 5.24 (0.26) | 1.77 (0.095) | 1.43 (0.089) | 1.96 (0.11) | 0 (0) | 1.88 (0.14) |

## Per-cell startup stops (2 s) and forward pitch: robot start, ungated vs gated vs reference only

| cell | goal_v2 stop / pitch+ / pitch- | juan_500k stop / pitch+ / pitch- | v04a_500k stop / pitch+ / pitch- | v05a_450k stop / pitch+ / pitch- | ref_only stop / pitch+ / pitch- | gated v05a stop / pitch+ / pitch- |
|---|---|---|---|---|---|---|
| nominal | 0.00 / 7.2 / -0.0 | 0.00 / 7.6 / -0.0 | 0.00 / 7.3 / -0.0 | 0.00 / 7.3 / -0.1 | 0.00 / 0.1 / -2.3 | 0.00 / 5.9 / -3.6 |
| m_shell | 0.31 / 6.6 / -2.4 | 0.31 / 7.0 / -2.5 | 0.31 / 6.9 / -2.3 | 0.31 / 6.9 / -2.4 | 0.31 / 0.3 / -4.6 | 0.38 / 4.5 / -4.5 |
| com_fwd15 | 0.00 / 8.3 / -0.3 | 0.00 / 8.6 / -0.2 | 0.00 / 8.5 / -0.3 | 0.00 / 8.0 / -0.4 | 0.00 / 0.3 / -3.2 | 0.06 / 6.4 / -4.0 |
| com_fwd22 | 0.00 / 7.7 / -0.4 | 0.00 / 8.0 / -0.2 | 0.00 / 8.0 / -0.4 | 0.00 / 7.7 / -0.6 | 0.00 / 0.5 / -3.8 | 0.00 / 6.4 / -5.0 |
| com_back15 | 0.38 / 4.7 / -3.0 | 0.38 / 5.0 / -3.0 | 0.38 / 4.8 / -3.0 | 0.38 / 4.8 / -3.1 | 0.44 / 0.0 / -4.7 | 0.44 / 3.7 / -4.3 |
| stiff_slow | 0.12 / 9.7 / -1.0 | 0.12 / 9.9 / -0.9 | 0.12 / 9.9 / -1.1 | 0.12 / 9.6 / -1.0 | 0.06 / 0.8 / -3.5 | 0.12 / 7.0 / -3.0 |
| lean_fwd | 0.31 / 6.0 / -2.2 | 0.31 / 6.3 / -2.1 | 0.31 / 6.2 / -2.2 | 0.31 / 6.1 / -2.1 | 0.38 / 0.5 / -4.2 | 0.38 / 4.5 / -3.7 |
| lean_back | 0.06 / 7.5 / -0.8 | 0.00 / 7.7 / -0.4 | 0.00 / 7.6 / -0.8 | 0.00 / 7.2 / -0.8 | 0.06 / 0.3 / -4.0 | 0.06 / 5.1 / -4.5 |
| backfall | 0.00 / 6.2 / -0.0 | 0.00 / 6.2 / -0.0 | 0.00 / 6.2 / -0.0 | 0.00 / 5.7 / -0.0 | 0.00 / 0.0 / -4.4 | 0.38 / 2.5 / -4.8 |

## Paired differences (identical physics)

| comparison | mean (95% half-width) |
|---|---|
| goal_v2|gated-ungated|stop2s | +0.039 (0.040) |
| goal_v2|policy-ref|stop2s | -0.008 (0.041) |
| goal_v2|robot-std|stop2s | +0.086 (0.049) |
| goal_v2|robot+cmd0-robot|stop2s | +0.016 (0.022) |
| goal_v2|robot+instant-robot|stop2s | +0.008 (0.027) |
| goal_v2|robot+nodelay-robot|stop2s | -0.016 (0.031) |
| goal_v2|gated-ungated|pitch_max | -2.520 (0.363) |
| goal_v2|policy-ref|pitch_max | +6.742 (0.512) |
| goal_v2|robot-std|pitch_max | +2.363 (0.723) |
| goal_v2|robot+cmd0-robot|pitch_max | +0.107 (0.018) |
| goal_v2|robot+instant-robot|pitch_max | -0.995 (0.140) |
| goal_v2|robot+nodelay-robot|pitch_max | -0.769 (0.218) |
| goal_v2|gated-ungated|pitch_min | -2.792 (0.351) |
| goal_v2|policy-ref|pitch_min | +2.774 (0.305) |
| goal_v2|robot-std|pitch_min | +1.632 (0.404) |
| goal_v2|robot+cmd0-robot|pitch_min | +0.040 (0.021) |
| goal_v2|robot+instant-robot|pitch_min | -0.368 (0.175) |
| goal_v2|robot+nodelay-robot|pitch_min | +0.089 (0.113) |
| goal_v2|gated-ungated|surge_mm_06 | -32.928 (2.753) |
| goal_v2|policy-ref|surge_mm_06 | +32.928 (2.753) |
| goal_v2|robot-std|surge_mm_06 | +11.585 (2.684) |
| goal_v2|robot+cmd0-robot|surge_mm_06 | -0.276 (0.041) |
| goal_v2|robot+instant-robot|surge_mm_06 | +4.090 (0.555) |
| goal_v2|robot+nodelay-robot|surge_mm_06 | -2.470 (0.730) |
| goal_v2|gated-ungated|rate_p_peak | -2.873 (1.764) |
| goal_v2|policy-ref|rate_p_peak | +24.205 (2.323) |
| goal_v2|robot-std|rate_p_peak | -0.672 (2.385) |
| goal_v2|robot+cmd0-robot|rate_p_peak | -0.129 (0.239) |
| goal_v2|robot+instant-robot|rate_p_peak | -0.429 (1.117) |
| goal_v2|robot+nodelay-robot|rate_p_peak | -5.097 (1.253) |
| goal_v2|gated-ungated|roll_absmax | +1.041 (0.328) |
| goal_v2|policy-ref|roll_absmax | +2.777 (0.222) |
| goal_v2|robot-std|roll_absmax | -0.816 (0.328) |
| goal_v2|robot+cmd0-robot|roll_absmax | -0.048 (0.024) |
| goal_v2|robot+instant-robot|roll_absmax | +0.238 (0.136) |
| goal_v2|robot+nodelay-robot|roll_absmax | -0.583 (0.152) |
| juan_500k|gated-ungated|stop2s | +0.000 (0.031) |
| juan_500k|policy-ref|stop2s | -0.016 (0.038) |
| juan_500k|robot-std|stop2s | +0.086 (0.053) |
| juan_500k|robot+cmd0-robot|stop2s | -0.016 (0.022) |
| juan_500k|robot+instant-robot|stop2s | +0.055 (0.040) |
| juan_500k|robot+nodelay-robot|stop2s | -0.016 (0.022) |
| juan_500k|gated-ungated|pitch_max | -1.957 (0.286) |
| juan_500k|policy-ref|pitch_max | +6.990 (0.533) |
| juan_500k|robot-std|pitch_max | +2.199 (0.723) |
| juan_500k|robot+cmd0-robot|pitch_max | +0.104 (0.019) |
| juan_500k|robot+instant-robot|pitch_max | -0.947 (0.141) |
| juan_500k|robot+nodelay-robot|pitch_max | -0.690 (0.217) |
| juan_500k|gated-ungated|pitch_min | -1.557 (0.257) |
| juan_500k|policy-ref|pitch_min | +2.896 (0.323) |
| juan_500k|robot-std|pitch_min | +1.430 (0.389) |
| juan_500k|robot+cmd0-robot|pitch_min | +0.051 (0.064) |
| juan_500k|robot+instant-robot|pitch_min | -0.204 (0.123) |
| juan_500k|robot+nodelay-robot|pitch_min | +0.105 (0.071) |
| juan_500k|gated-ungated|surge_mm_06 | -31.172 (2.654) |
| juan_500k|policy-ref|surge_mm_06 | +31.105 (2.654) |
| juan_500k|robot-std|surge_mm_06 | +10.373 (2.787) |
| juan_500k|robot+cmd0-robot|surge_mm_06 | -0.283 (0.044) |
| juan_500k|robot+instant-robot|surge_mm_06 | +3.483 (0.452) |
| juan_500k|robot+nodelay-robot|surge_mm_06 | -1.629 (0.661) |
| juan_500k|gated-ungated|rate_p_peak | -4.966 (1.642) |
| juan_500k|policy-ref|rate_p_peak | +23.112 (2.428) |
| juan_500k|robot-std|rate_p_peak | -0.683 (2.133) |
| juan_500k|robot+cmd0-robot|rate_p_peak | -0.541 (0.499) |
| juan_500k|robot+instant-robot|rate_p_peak | +0.100 (1.083) |
| juan_500k|robot+nodelay-robot|rate_p_peak | -4.323 (1.296) |
| juan_500k|gated-ungated|roll_absmax | +1.199 (0.317) |
| juan_500k|policy-ref|roll_absmax | +2.836 (0.215) |
| juan_500k|robot-std|roll_absmax | -0.958 (0.333) |
| juan_500k|robot+cmd0-robot|roll_absmax | -0.039 (0.036) |
| juan_500k|robot+instant-robot|roll_absmax | +0.091 (0.128) |
| juan_500k|robot+nodelay-robot|roll_absmax | -0.609 (0.167) |
| v04a_500k|gated-ungated|stop2s | +0.055 (0.040) |
| v04a_500k|policy-ref|stop2s | -0.016 (0.038) |
| v04a_500k|robot-std|stop2s | +0.070 (0.054) |
| v04a_500k|robot+cmd0-robot|stop2s | +0.008 (0.015) |
| v04a_500k|robot+instant-robot|stop2s | +0.000 (0.022) |
| v04a_500k|robot+nodelay-robot|stop2s | -0.016 (0.022) |
| v04a_500k|gated-ungated|pitch_max | -2.377 (0.379) |
| v04a_500k|policy-ref|pitch_max | +6.889 (0.519) |
| v04a_500k|robot-std|pitch_max | +2.335 (0.715) |
| v04a_500k|robot+cmd0-robot|pitch_max | +0.097 (0.017) |
| v04a_500k|robot+instant-robot|pitch_max | -0.863 (0.150) |
| v04a_500k|robot+nodelay-robot|pitch_max | -0.750 (0.213) |
| v04a_500k|gated-ungated|pitch_min | -3.028 (0.392) |
| v04a_500k|policy-ref|pitch_min | +2.780 (0.310) |
| v04a_500k|robot-std|pitch_min | +1.517 (0.397) |
| v04a_500k|robot+cmd0-robot|pitch_min | +0.020 (0.029) |
| v04a_500k|robot+instant-robot|pitch_min | -0.308 (0.169) |
| v04a_500k|robot+nodelay-robot|pitch_min | +0.108 (0.125) |
| v04a_500k|gated-ungated|surge_mm_06 | -32.800 (2.746) |
| v04a_500k|policy-ref|surge_mm_06 | +32.800 (2.746) |
| v04a_500k|robot-std|surge_mm_06 | +10.627 (2.691) |
| v04a_500k|robot+cmd0-robot|surge_mm_06 | -0.336 (0.044) |
| v04a_500k|robot+instant-robot|surge_mm_06 | +4.847 (0.597) |
| v04a_500k|robot+nodelay-robot|surge_mm_06 | -2.679 (0.705) |
| v04a_500k|gated-ungated|rate_p_peak | -1.126 (1.957) |
| v04a_500k|policy-ref|rate_p_peak | +24.692 (2.398) |
| v04a_500k|robot-std|rate_p_peak | +0.101 (2.313) |
| v04a_500k|robot+cmd0-robot|rate_p_peak | +0.024 (0.337) |
| v04a_500k|robot+instant-robot|rate_p_peak | +0.495 (1.154) |
| v04a_500k|robot+nodelay-robot|rate_p_peak | -5.632 (1.210) |
| v04a_500k|gated-ungated|roll_absmax | +1.058 (0.346) |
| v04a_500k|policy-ref|roll_absmax | +2.671 (0.210) |
| v04a_500k|robot-std|roll_absmax | -0.831 (0.324) |
| v04a_500k|robot+cmd0-robot|roll_absmax | -0.049 (0.026) |
| v04a_500k|robot+instant-robot|roll_absmax | +0.180 (0.125) |
| v04a_500k|robot+nodelay-robot|roll_absmax | -0.523 (0.154) |
| v05a_450k|gated-ungated|stop2s | +0.086 (0.049) |
| v05a_450k|policy-ref|stop2s | -0.016 (0.038) |
| v05a_450k|robot-std|stop2s | +0.078 (0.051) |
| v05a_450k|robot+cmd0-robot|stop2s | +0.008 (0.015) |
| v05a_450k|robot+instant-robot|stop2s | +0.008 (0.015) |
| v05a_450k|robot+nodelay-robot|stop2s | -0.008 (0.027) |
| v05a_450k|gated-ungated|pitch_max | -1.999 (0.402) |
| v05a_450k|policy-ref|pitch_max | +6.669 (0.511) |
| v05a_450k|robot-std|pitch_max | +2.081 (0.687) |
| v05a_450k|robot+cmd0-robot|pitch_max | +0.106 (0.018) |
| v05a_450k|robot+instant-robot|pitch_max | -0.962 (0.150) |
| v05a_450k|robot+nodelay-robot|pitch_max | -0.813 (0.218) |
| v05a_450k|gated-ungated|pitch_min | -2.943 (0.369) |
| v05a_450k|policy-ref|pitch_min | +2.759 (0.313) |
| v05a_450k|robot-std|pitch_min | +1.573 (0.409) |
| v05a_450k|robot+cmd0-robot|pitch_min | +0.026 (0.029) |
| v05a_450k|robot+instant-robot|pitch_min | -0.262 (0.168) |
| v05a_450k|robot+nodelay-robot|pitch_min | +0.140 (0.112) |
| v05a_450k|gated-ungated|surge_mm_06 | -31.726 (2.667) |
| v05a_450k|policy-ref|surge_mm_06 | +31.726 (2.667) |
| v05a_450k|robot-std|surge_mm_06 | +11.024 (2.786) |
| v05a_450k|robot+cmd0-robot|surge_mm_06 | -0.352 (0.044) |
| v05a_450k|robot+instant-robot|surge_mm_06 | +4.475 (0.582) |
| v05a_450k|robot+nodelay-robot|surge_mm_06 | -2.583 (0.698) |
| v05a_450k|gated-ungated|rate_p_peak | +0.002 (1.776) |
| v05a_450k|policy-ref|rate_p_peak | +23.814 (2.399) |
| v05a_450k|robot-std|rate_p_peak | -1.178 (2.200) |
| v05a_450k|robot+cmd0-robot|rate_p_peak | +0.026 (0.383) |
| v05a_450k|robot+instant-robot|rate_p_peak | -0.304 (1.137) |
| v05a_450k|robot+nodelay-robot|rate_p_peak | -5.676 (1.180) |
| v05a_450k|gated-ungated|roll_absmax | +1.188 (0.347) |
| v05a_450k|policy-ref|roll_absmax | +2.667 (0.205) |
| v05a_450k|robot-std|roll_absmax | -0.894 (0.328) |
| v05a_450k|robot+cmd0-robot|roll_absmax | -0.016 (0.028) |
| v05a_450k|robot+instant-robot|roll_absmax | +0.107 (0.127) |
| v05a_450k|robot+nodelay-robot|roll_absmax | -0.432 (0.157) |

## C. Pitch-rate kick +-0.5 rad/s (difference between + and - kick, same seed)

| policy / kick time | pitch split, peak in 0.4 s [deg] | pitch split 0.7-1.1 s after [deg] | sagittal residual-command difference [deg] | before the kick [deg] | n |
|---|---|---|---|---|---|
| goal_v2|t0.4 | 8.12 (0.79) | 2.30 (1.04) | 1.91 (0.24) | 0.00 | 30 |
| goal_v2|t4.0 | 8.15 (0.48) | 2.08 (0.37) | 1.81 (0.12) | 0.00 | 27 |
| juan_500k|t0.4 | 8.26 (0.82) | 2.37 (1.00) | 1.97 (0.25) | 0.00 | 30 |
| juan_500k|t4.0 | 8.25 (0.54) | 2.02 (0.29) | 1.70 (0.13) | 0.00 | 27 |
| v04a_500k|t0.4 | 8.06 (0.75) | 2.08 (0.85) | 1.88 (0.24) | 0.00 | 30 |
| v04a_500k|t4.0 | 8.06 (0.46) | 1.98 (0.25) | 1.78 (0.12) | 0.00 | 27 |
| v05a_450k|t0.4 | 7.98 (0.73) | 1.79 (0.71) | 1.89 (0.23) | 0.00 | 30 |
| v05a_450k|t4.0 | 8.03 (0.44) | 1.92 (0.24) | 1.76 (0.12) | 0.00 | 27 |
| ref_only|t0.4 | 6.81 (0.59) | 1.96 (0.31) | 0.00 (0.00) | 0.00 | 30 |
| ref_only|t4.0 | 9.50 (0.29) | 3.45 (0.31) | 0.00 (0.00) | 0.00 | 26 |

## D. 8 s episodes, robot start: ungated vs gated startup

| policy / start | unsafe within 8 s | startup stop (2 s) | n |
|---|---|---|---|
| v05a_450k|none | 0.111 (0.073) | 0.111 (0.073) | 72 |
| v05a_450k|gate | 0.208 (0.094) | 0.181 (0.089) | 72 |
| goal_v2|none | 0.125 (0.077) | 0.125 (0.077) | 72 |
| goal_v2|gate | 0.167 (0.087) | 0.167 (0.087) | 72 |
