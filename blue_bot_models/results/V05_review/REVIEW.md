# V05 Safe Acceleration - review

Selection on V05_SELECT (16 seeds/cell), locked final on V05_FINAL (40 seeds/cell): every policy at every walking target (0.05 = original V04 target, 13 cells; 0.065 and 0.08 = the V05 targets, 12 goal cells - the target-independent sequence cell only at 0.05).

| arm | target | stopped | new steps | final cap | BAD / WARN checkpoints | best checkpoint | promoted |
|---|---|---|---|---|---|---|---|
| V05-A_cons | 0.065 | None | 512000 | 0.065 | 0 / 8 | `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip` | YES |
| V05-B_fast | 0.080 | guard (2 consecutive BAD): unsafe@target 0.167 vs V04-A 0.083 (margin 0.08) | 100000 | 0.050 | 2 / 0 | `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v05_B_fast/checkpoints/checkpoint_100k.zip` | no - fails: unsafe at target not credibly worse than V04-A at 0.05 (goal cells); late-walking failures <= V04-A at 0.05 + 0.02 (both targets) |

Strongest V05 candidate (selected before the locked set): **V05-B_fast**. Recommended (passes the gate, fastest): **V05-A_cons**.

## At the ORIGINAL walking target (0.05 m/s) - robustness must not be lost

### Safety

| metric | goal_v2 | juan_500k | v04a_500k | V05-A_cons | V05-B_fast |
|---|---|---|---|---|---|
| unsafe_all | 0.171 | 0.262 | 0.160 | 0.142 | 0.144 |
| unsafe_goal | 0.177 | 0.273 | 0.165 | 0.146 | 0.148 |
| unsafe_stress | 0.185 | 0.290 | 0.172 | 0.155 | 0.155 |
| unsafe_stiff_slow | 0.275 | 0.550 | 0.275 | 0.200 | 0.275 |
| unsafe_stiff_only | 0.150 | 0.275 | 0.100 | 0.075 | 0.075 |
| unsafe_slow_only | 0.175 | 0.375 | 0.125 | 0.125 | 0.075 |
| unsafe_early | 0.077 | 0.073 | 0.071 | 0.075 | 0.071 |
| unsafe_late | 0.094 | 0.188 | 0.088 | 0.067 | 0.073 |
| unsafe_sequence | 0.100 | 0.125 | 0.100 | 0.100 | 0.100 |
| broke_rate | 0.004 | 0.113 | 0.002 | 0.004 | 0.000 |

### Foot impacts

| metric | goal_v2 | juan_500k | v04a_500k | V05-A_cons | V05-B_fast |
|---|---|---|---|---|---|
| hard25_per_td | 0.001 | 0.039 | 0.001 | 0.001 | 0.001 |
| hard25_eps | 0.073 | 0.623 | 0.079 | 0.067 | 0.079 |
| peak_med_bw | 1.471 | 1.752 | 1.483 | 1.489 | 1.483 |
| peak_p90_bw | 1.879 | 2.301 | 1.892 | 1.892 | 1.890 |
| peak_p99_bw | 2.263 | 2.728 | 2.258 | 2.253 | 2.257 |
| peak_max_bw | 3.063 | 3.821 | 3.001 | 3.512 | 2.990 |
| ds_med_ms | 42.000 | 38.000 | 41.000 | 42.000 | 41.500 |
| ds_lt30_frac | 0.124 | 0.193 | 0.129 | 0.135 | 0.130 |
| touchdowns | 47055.000 | 40345.000 | 47464.000 | 47748.000 | 47643.000 |

### Startup

| metric | goal_v2 | juan_500k | v04a_500k | V05-A_cons | V05-B_fast |
|---|---|---|---|---|---|
| su_stop | 0.079 | 0.075 | 0.073 | 0.077 | 0.075 |
| su_fwd_pitch_deg | 4.988 | 5.344 | 5.161 | 5.105 | 5.178 |
| su_back_pitch_deg | 2.647 | 2.245 | 2.496 | 2.594 | 2.432 |
| su_pitch_rate_dps | 46.719 | 46.073 | 46.715 | 47.197 | 46.391 |
| first_step_success | 0.852 | 0.898 | 0.848 | 0.856 | 0.838 |

### Walking

| metric | goal_v2 | juan_500k | v04a_500k | V05-A_cons | V05-B_fast |
|---|---|---|---|---|---|
| cruise_mps | 0.056 | 0.068 | 0.057 | 0.058 | 0.057 |
| cruise_ratio | 1.122 | 1.360 | 1.137 | 1.155 | 1.149 |
| avg_speed_mps | 0.048 | 0.060 | 0.049 | 0.049 | 0.050 |
| forward_m | 1.069 | 1.102 | 1.088 | 1.099 | 1.100 |
| step_len_mm | 12.336 | 14.217 | 13.130 | 13.263 | 13.271 |
| cadence_steps_s | 3.309 | 3.412 | 3.268 | 3.229 | 3.266 |
| reached_1m | 0.385 | 0.421 | 0.406 | 0.410 | 0.415 |
| time_to_1m_s | 17.513 | 15.009 | 17.378 | 17.243 | 17.307 |
| ideal_1m_s | 24.300 | 24.300 | 24.300 | 24.300 | 24.300 |
| slip_mm_s | 13.462 | 13.300 | 13.381 | 13.285 | 13.316 |
| edge_frac | 0.204 | 0.194 | 0.193 | 0.186 | 0.190 |

### Actuators

| metric | goal_v2 | juan_500k | v04a_500k | V05-A_cons | V05-B_fast |
|---|---|---|---|---|---|
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.732 | 0.836 | 0.724 | 0.723 | 0.723 |
| tau_ratio_p99 | 0.438 | 0.444 | 0.432 | 0.428 | 0.432 |

## At the V05 target 0.065 m/s (goal cells) vs today's robots at 0.05

### Safety

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 |
|---|---|---|---|---|---|---|---|
| unsafe_all | 0.160 | 0.171 | 0.196 | 0.306 | 0.169 | 0.160 | 0.154 |
| unsafe_goal | 0.165 | 0.177 | 0.196 | 0.306 | 0.169 | 0.160 | 0.154 |
| unsafe_stress | 0.172 | 0.185 | 0.205 | 0.320 | 0.172 | 0.165 | 0.163 |
| unsafe_stiff_slow | 0.275 | 0.275 | 0.300 | 0.625 | 0.300 | 0.250 | 0.225 |
| unsafe_stiff_only | 0.100 | 0.150 | 0.100 | 0.375 | 0.075 | 0.050 | 0.050 |
| unsafe_slow_only | 0.125 | 0.175 | 0.175 | 0.300 | 0.075 | 0.125 | 0.100 |
| unsafe_early | 0.071 | 0.077 | 0.077 | 0.075 | 0.073 | 0.079 | 0.073 |
| unsafe_late | 0.088 | 0.094 | 0.119 | 0.231 | 0.096 | 0.081 | 0.081 |
| unsafe_sequence | 0.100 | 0.100 | - | - | - | - | - |
| broke_rate | 0.002 | 0.004 | 0.002 | 0.138 | 0.002 | 0.000 | 0.000 |

### Foot impacts

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 |
|---|---|---|---|---|---|---|---|
| hard25_per_td | 0.001 | 0.001 | 0.002 | 0.049 | 0.002 | 0.001 | 0.002 |
| hard25_eps | 0.079 | 0.073 | 0.079 | 0.658 | 0.087 | 0.075 | 0.077 |
| peak_med_bw | 1.483 | 1.471 | 1.472 | 1.769 | 1.485 | 1.489 | 1.483 |
| peak_p90_bw | 1.892 | 1.879 | 1.879 | 2.341 | 1.899 | 1.903 | 1.894 |
| peak_p99_bw | 2.258 | 2.263 | 2.271 | 2.781 | 2.279 | 2.283 | 2.279 |
| peak_max_bw | 3.001 | 3.063 | 3.548 | 3.801 | 3.062 | 2.998 | 2.924 |
| ds_med_ms | 41.000 | 42.000 | 41.500 | 38.000 | 42.000 | 42.000 | 42.000 |
| ds_lt30_frac | 0.129 | 0.124 | 0.125 | 0.215 | 0.133 | 0.134 | 0.134 |
| touchdowns | 47464.000 | 47055.000 | 39412.000 | 31962.000 | 40314.000 | 39797.000 | 40529.000 |

### Startup

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 |
|---|---|---|---|---|---|---|---|
| su_stop | 0.073 | 0.079 | 0.077 | 0.075 | 0.073 | 0.079 | 0.073 |
| su_fwd_pitch_deg | 5.161 | 4.988 | 4.950 | 5.295 | 5.121 | 5.060 | 5.138 |
| su_back_pitch_deg | 2.496 | 2.647 | 2.692 | 2.253 | 2.515 | 2.629 | 2.463 |
| su_pitch_rate_dps | 46.715 | 46.719 | 46.767 | 46.072 | 46.546 | 47.160 | 46.498 |
| first_step_success | 0.848 | 0.852 | 0.867 | 0.900 | 0.856 | 0.854 | 0.858 |

### Walking

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 |
|---|---|---|---|---|---|---|---|
| cruise_mps | 0.057 | 0.056 | 0.066 | 0.081 | 0.068 | 0.069 | 0.068 |
| cruise_ratio | 1.137 | 1.122 | 1.023 | 1.252 | 1.045 | 1.068 | 1.051 |
| avg_speed_mps | 0.049 | 0.048 | 0.053 | 0.071 | 0.055 | 0.055 | 0.055 |
| forward_m | 1.088 | 1.069 | 1.025 | 1.064 | 1.057 | 1.062 | 1.066 |
| step_len_mm | 13.130 | 12.336 | 14.079 | 16.340 | 14.856 | 15.440 | 15.005 |
| cadence_steps_s | 3.268 | 3.309 | 3.287 | 3.375 | 3.257 | 3.213 | 3.248 |
| reached_1m | 0.406 | 0.385 | 0.431 | 0.467 | 0.454 | 0.475 | 0.452 |
| time_to_1m_s | 17.378 | 17.513 | 15.187 | 12.959 | 15.207 | 15.035 | 14.970 |
| ideal_1m_s | 24.300 | 24.300 | 19.760 | 19.760 | 19.760 | 19.760 | 19.760 |
| slip_mm_s | 13.381 | 13.462 | 13.672 | 13.684 | 13.574 | 13.426 | 13.502 |
| edge_frac | 0.193 | 0.204 | 0.218 | 0.209 | 0.205 | 0.201 | 0.203 |

### Actuators

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 |
|---|---|---|---|---|---|---|---|
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.724 | 0.732 | 0.736 | 0.829 | 0.729 | 0.730 | 0.729 |
| tau_ratio_p99 | 0.432 | 0.438 | 0.437 | 0.447 | 0.431 | 0.428 | 0.431 |

## At the V05 target 0.080 m/s (goal cells) vs today's robots at 0.05

### Safety

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|
| unsafe_all | 0.160 | 0.171 | 0.219 | 0.379 | 0.210 | 0.183 | 0.196 |
| unsafe_goal | 0.165 | 0.177 | 0.219 | 0.379 | 0.210 | 0.183 | 0.196 |
| unsafe_stress | 0.172 | 0.185 | 0.230 | 0.380 | 0.217 | 0.188 | 0.203 |
| unsafe_stiff_slow | 0.275 | 0.275 | 0.325 | 0.650 | 0.275 | 0.300 | 0.275 |
| unsafe_stiff_only | 0.100 | 0.150 | 0.125 | 0.450 | 0.175 | 0.100 | 0.150 |
| unsafe_slow_only | 0.125 | 0.175 | 0.200 | 0.325 | 0.125 | 0.100 | 0.100 |
| unsafe_early | 0.071 | 0.077 | 0.079 | 0.073 | 0.075 | 0.077 | 0.075 |
| unsafe_late | 0.088 | 0.094 | 0.140 | 0.306 | 0.135 | 0.106 | 0.121 |
| unsafe_sequence | 0.100 | 0.100 | - | - | - | - | - |
| broke_rate | 0.002 | 0.004 | 0.000 | 0.146 | 0.002 | 0.002 | 0.002 |

### Foot impacts

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|
| hard25_per_td | 0.001 | 0.001 | 0.002 | 0.053 | 0.002 | 0.002 | 0.001 |
| hard25_eps | 0.079 | 0.073 | 0.075 | 0.671 | 0.085 | 0.077 | 0.079 |
| peak_med_bw | 1.483 | 1.471 | 1.466 | 1.767 | 1.479 | 1.484 | 1.480 |
| peak_p90_bw | 1.892 | 1.879 | 1.876 | 2.352 | 1.894 | 1.902 | 1.891 |
| peak_p99_bw | 2.258 | 2.263 | 2.271 | 2.794 | 2.280 | 2.282 | 2.263 |
| peak_max_bw | 3.001 | 3.063 | 2.824 | 3.740 | 3.238 | 3.349 | 3.101 |
| ds_med_ms | 41.000 | 42.000 | 42.000 | 38.000 | 41.000 | 41.500 | 41.000 |
| ds_lt30_frac | 0.129 | 0.124 | 0.130 | 0.210 | 0.129 | 0.136 | 0.134 |
| touchdowns | 47464.000 | 47055.000 | 36925.000 | 27990.000 | 36606.000 | 37175.000 | 37118.000 |

### Startup

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|
| su_stop | 0.073 | 0.079 | 0.081 | 0.073 | 0.075 | 0.077 | 0.075 |
| su_fwd_pitch_deg | 5.161 | 4.988 | 4.910 | 5.249 | 5.078 | 5.011 | 5.095 |
| su_back_pitch_deg | 2.496 | 2.647 | 2.745 | 2.267 | 2.569 | 2.657 | 2.513 |
| su_pitch_rate_dps | 46.715 | 46.719 | 46.867 | 46.064 | 46.765 | 47.227 | 46.555 |
| first_step_success | 0.848 | 0.852 | 0.869 | 0.906 | 0.852 | 0.867 | 0.858 |

### Walking

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|
| cruise_mps | 0.057 | 0.056 | 0.074 | 0.092 | 0.076 | 0.078 | 0.077 |
| cruise_ratio | 1.137 | 1.122 | 0.929 | 1.150 | 0.954 | 0.976 | 0.957 |
| avg_speed_mps | 0.049 | 0.048 | 0.056 | 0.077 | 0.059 | 0.059 | 0.059 |
| forward_m | 1.088 | 1.069 | 0.967 | 0.983 | 0.989 | 1.014 | 1.002 |
| step_len_mm | 13.130 | 12.336 | 14.524 | 17.726 | 15.418 | 15.809 | 15.056 |
| cadence_steps_s | 3.268 | 3.309 | 3.261 | 3.343 | 3.231 | 3.201 | 3.236 |
| reached_1m | 0.406 | 0.385 | 0.444 | 0.425 | 0.467 | 0.492 | 0.467 |
| time_to_1m_s | 17.378 | 17.513 | 13.960 | 11.418 | 13.654 | 13.635 | 13.538 |
| ideal_1m_s | 24.300 | 24.300 | 16.920 | 16.920 | 16.920 | 16.920 | 16.920 |
| slip_mm_s | 13.381 | 13.462 | 13.774 | 13.904 | 13.682 | 13.639 | 13.732 |
| edge_frac | 0.193 | 0.204 | 0.232 | 0.225 | 0.222 | 0.215 | 0.220 |

### Actuators

| metric | V04-A @0.05 | Goal V2 @0.05 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|
| sat_frac | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| speed_ratio_p99 | 0.724 | 0.732 | 0.740 | 0.826 | 0.735 | 0.735 | 0.735 |
| tau_ratio_p99 | 0.432 | 0.438 | 0.439 | 0.451 | 0.432 | 0.429 | 0.432 |

## Unsafe rate per cell (each policy at each target)

| cell | goal_v2 @0.050 | juan_500k @0.050 | v04a_500k @0.050 | V05-A_cons @0.050 | V05-B_fast @0.050 | goal_v2 @0.065 | juan_500k @0.065 | v04a_500k @0.065 | V05-A_cons @0.065 | V05-B_fast @0.065 | goal_v2 @0.080 | juan_500k @0.080 | v04a_500k @0.080 | V05-A_cons @0.080 | V05-B_fast @0.080 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m_shell | 0.200 | 0.275 | 0.175 | 0.125 | 0.150 | 0.225 | 0.350 | 0.225 | 0.175 | 0.150 | 0.225 | 0.525 | 0.250 | 0.200 | 0.225 |
| m_cad | 0.075 | 0.100 | 0.075 | 0.075 | 0.075 | 0.075 | 0.125 | 0.075 | 0.100 | 0.075 | 0.100 | 0.225 | 0.100 | 0.125 | 0.100 |
| com_fwd15 | 0.025 | 0.125 | 0.050 | 0.025 | 0.050 | 0.025 | 0.150 | 0.050 | 0.025 | 0.050 | 0.025 | 0.225 | 0.050 | 0.025 | 0.050 |
| com_fwd22 | 0.100 | 0.200 | 0.125 | 0.100 | 0.100 | 0.125 | 0.300 | 0.125 | 0.125 | 0.125 | 0.125 | 0.275 | 0.125 | 0.125 | 0.125 |
| com_back15 | 0.375 | 0.400 | 0.300 | 0.300 | 0.275 | 0.375 | 0.425 | 0.325 | 0.300 | 0.300 | 0.425 | 0.575 | 0.400 | 0.350 | 0.425 |
| stiff_slow | 0.275 | 0.550 | 0.275 | 0.200 | 0.275 | 0.300 | 0.625 | 0.300 | 0.250 | 0.225 | 0.325 | 0.650 | 0.275 | 0.300 | 0.275 |
| fric_low | 0.250 | 0.375 | 0.275 | 0.300 | 0.300 | 0.325 | 0.375 | 0.275 | 0.325 | 0.275 | 0.350 | 0.475 | 0.375 | 0.275 | 0.275 |
| lean_fwd | 0.275 | 0.325 | 0.275 | 0.225 | 0.200 | 0.350 | 0.400 | 0.300 | 0.250 | 0.300 | 0.350 | 0.425 | 0.375 | 0.350 | 0.350 |
| lean_back | 0.225 | 0.250 | 0.200 | 0.200 | 0.200 | 0.275 | 0.250 | 0.200 | 0.200 | 0.200 | 0.350 | 0.375 | 0.250 | 0.225 | 0.250 |
| backfall | 0.000 | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| sequence | 0.100 | 0.125 | 0.100 | 0.100 | 0.100 | - | - | - | - | - | - | - | - | - | - |
| stiff_only | 0.150 | 0.275 | 0.100 | 0.075 | 0.075 | 0.100 | 0.375 | 0.075 | 0.050 | 0.050 | 0.125 | 0.450 | 0.175 | 0.100 | 0.150 |
| slow_only | 0.175 | 0.375 | 0.125 | 0.125 | 0.075 | 0.175 | 0.300 | 0.075 | 0.125 | 0.100 | 0.200 | 0.325 | 0.125 | 0.100 | 0.100 |

## Paired differences (identical (cell, seed) episodes; 95 % CI)

* V05-A_cons b_vs_v04a_b: -0.0173 [-0.0337, -0.0009] (n 520)
* V05-A_cons b_vs_v2_b: -0.0288 [-0.0490, -0.0087] (n 520)
* V05-A_cons t_vs_v04a_b: -0.0042 [-0.0215, +0.0132] (n 480)
* V05-A_cons t_vs_v04a_t: -0.0083 [-0.0266, +0.0099] (n 480)
* V05-A_cons t_vs_v2_b: -0.0167 [-0.0382, +0.0049] (n 480)
* V05-A_cons t_vs_j500_b: -0.1125 [-0.1486, -0.0764] (n 480)
* V05-A_cons t_ss_vs_v04a_b: -0.0250 [-0.0740, +0.0240] (n 120)
* V05-A_cons t_hard25_vs_v04a_b: -0.0104 [-0.0448, +0.0240] (n 480)
* V05-A_cons t_broke_vs_v04a_b: -0.0021 [-0.0062, +0.0020] (n 480)
* V05-A_cons t_cruise_vs_v04a_b: +0.0119 [+0.0115, +0.0122] (n 424)
* V05-A_cons t_reached_vs_v04a_b: +0.0688 [+0.0402, +0.0973] (n 480)
* V05-A_cons t_avg_speed_vs_v04a_b: +0.0059 [+0.0046, +0.0072] (n 480)
* V05-B_fast b_vs_v04a_b: -0.0154 [-0.0284, -0.0024] (n 520)
* V05-B_fast b_vs_v2_b: -0.0269 [-0.0445, -0.0094] (n 520)
* V05-B_fast t_vs_v04a_b: +0.0312 [+0.0102, +0.0523] (n 480)
* V05-B_fast t_vs_v04a_t: -0.0146 [-0.0314, +0.0022] (n 480)
* V05-B_fast t_vs_v2_b: +0.0187 [-0.0039, +0.0414] (n 480)
* V05-B_fast t_vs_j500_b: -0.0771 [-0.1146, -0.0396] (n 480)
* V05-B_fast t_ss_vs_v04a_b: +0.0083 [-0.0408, +0.0575] (n 120)
* V05-B_fast t_hard25_vs_v04a_b: -0.0146 [-0.0518, +0.0226] (n 480)
* V05-B_fast t_broke_vs_v04a_b: +0.0000 [+0.0000, +0.0000] (n 480)
* V05-B_fast t_cruise_vs_v04a_b: +0.0192 [+0.0184, +0.0201] (n 427)
* V05-B_fast t_reached_vs_v04a_b: +0.0604 [+0.0269, +0.0939] (n 480)
* V05-B_fast t_avg_speed_vs_v04a_b: +0.0097 [+0.0081, +0.0114] (n 480)
* V05-A minus V05-B unsafe at 0.05: -0.002 [-0.019, +0.015]

## Promotion gate (fixed; v05_eval.promotion_decision)

**V05-A_cons: PASS**

* OK  unsafe at 0.05 not credibly worse than V04-A at 0.05 (original-target robustness kept)
* OK  unsafe at target not credibly worse than V04-A at 0.05 (goal cells)
* OK  unsafe at target not credibly worse than Goal V2 at 0.05 (goal cells)
* OK  stiff/slow servo cells at target: CI lower <= 0 and mean <= +0.05 vs V04-A at 0.05
* OK  3 BW stops <= 0.02 of episodes at both targets
* OK  hard landings (> 2.5 BW) <= 1.0 % of touchdowns at both targets
* OK  hard landings at target <= V04-A at 0.05 + 0.3 % of touchdowns
* OK  startup failures <= V04-A at 0.05 + 0.02 (both targets)
* OK  late-walking failures <= V04-A at 0.05 + 0.02 (both targets)
* OK  actuators at target: torque-clipped <= 0.5 %, p99 joint speed <= 90 % of no-load
* OK  first-step success at target >= V04-A - 0.05
* OK  cadence at target >= 0.8 x V04-A
* OK  meaningful improvement (speed OR 1 m success OR 1 m time)
  * improvement routes: speed: cruise at target >= 1.15 x V04-A cruise at 0.05 and paired CI lower > 0: yes; 1 m: success at target - V04-A at 0.05 >= +0.05 and paired CI lower > 0: yes; 1 m time at target <= 0.85 x V04-A with success >= V04-A - 0.03: no

**V05-B_fast: FAIL**

* OK  unsafe at 0.05 not credibly worse than V04-A at 0.05 (original-target robustness kept)
* NO  unsafe at target not credibly worse than V04-A at 0.05 (goal cells)
* OK  unsafe at target not credibly worse than Goal V2 at 0.05 (goal cells)
* OK  stiff/slow servo cells at target: CI lower <= 0 and mean <= +0.05 vs V04-A at 0.05
* OK  3 BW stops <= 0.02 of episodes at both targets
* OK  hard landings (> 2.5 BW) <= 1.0 % of touchdowns at both targets
* OK  hard landings at target <= V04-A at 0.05 + 0.3 % of touchdowns
* OK  startup failures <= V04-A at 0.05 + 0.02 (both targets)
* NO  late-walking failures <= V04-A at 0.05 + 0.02 (both targets)
* OK  actuators at target: torque-clipped <= 0.5 %, p99 joint speed <= 90 % of no-load
* OK  first-step success at target >= V04-A - 0.05
* OK  cadence at target >= 0.8 x V04-A
* OK  meaningful improvement (speed OR 1 m success OR 1 m time)
  * improvement routes: speed: cruise at target >= 1.15 x V04-A cruise at 0.05 and paired CI lower > 0: yes; 1 m: success at target - V04-A at 0.05 >= +0.05 and paired CI lower > 0: yes; 1 m time at target <= 0.85 x V04-A with success >= V04-A - 0.03: yes

## Decision

V05-A_cons is the safest-acceptable faster walk on the locked set (promotion gate passed). Simulation only; deployment would also need the Pi goal controller's v_max raised from 0.05 to 0.065 m/s (not done here).

Simulation only; nothing was deployed.

