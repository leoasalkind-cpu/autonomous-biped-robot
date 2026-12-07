# V04 Impact-Aware Robust Walking - review

Selection on V04_SELECT (16 seeds/cell), locked final on V04_FINAL (40 seeds/cell, 13 cells = 520 episodes per policy).

| arm | parent | gait | stopped | new steps | BAD checkpoints | best checkpoint | V05-eligible |
|---|---|---|---|---|---|---|---|
| V04-A_v2 | goal_v2 | v2 | None | 512000 | 0 | `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v04_A_v2/checkpoints/checkpoint_500k.zip` | YES |
| V04-B_j500 | juan_500k | juan | None | 512000 | 0 | `/Users/leosalkind/Downloads/blue_bot_rl_mac/runs_v2/v04_B_j500/checkpoints/checkpoint_500k.zip` | no - fails: unsafe_all <= Goal V2 + 0.02; paired CI upper (cand - Goal V2) <= +0.04; stiff/slow unsafe <= Goal V2 + 0.05; significantly safer than Juan 500K (paired CI upper < 0); stiff/slow unsafe <= Juan 500K - 0.15; 3 BW stops (broke) <= 0.02 of episodes; hard landings (> 2.5 BW) <= 1.0 % of touchdowns; late failures <= best baseline + 0.01 |

Strongest V04 candidate (selected before the locked set): **V04-A_v2**.

## Safety (unsafe = tilt / gyro / heading / 3 BW stop; lower is better)

| metric | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| unsafe_all | 0.150 | 0.254 | 0.138 | 0.242 |
| unsafe_stress | 0.160 | 0.278 | 0.145 | 0.278 |
| unsafe_stiff_slow | 0.225 | 0.525 | 0.200 | 0.575 |
| unsafe_stiff_only | 0.050 | 0.150 | 0.025 | 0.125 |
| unsafe_slow_only | 0.150 | 0.425 | 0.150 | 0.350 |
| unsafe_early | 0.094 | 0.073 | 0.081 | 0.077 |
| unsafe_late | 0.056 | 0.181 | 0.058 | 0.165 |
| unsafe_sequence | 0.100 | 0.100 | 0.125 | 0.075 |
| broke_rate | 0.002 | 0.113 | 0.000 | 0.088 |

## Foot impacts (physics-rate touchdown monitor)

| metric | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| hard25_per_td | 0.001 | 0.041 | 0.002 | 0.037 |
| hard25_eps | 0.075 | 0.612 | 0.073 | 0.596 |
| peak_med_bw | 1.464 | 1.750 | 1.477 | 1.754 |
| peak_p90_bw | 1.862 | 2.303 | 1.873 | 2.291 |
| peak_p99_bw | 2.253 | 2.741 | 2.247 | 2.725 |
| peak_max_bw | 3.222 | 3.594 | 2.908 | 3.458 |
| ds_med_ms | 43.000 | 39.750 | 43.000 | 40.500 |
| ds_lt30_frac | 0.100 | 0.152 | 0.101 | 0.149 |
| touchdowns | 47538.000 | 40286.000 | 47791.000 | 41471.000 |

## Startup

| metric | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| su_stop | 0.100 | 0.077 | 0.085 | 0.081 |
| su_fwd_pitch_deg | 5.254 | 5.664 | 5.474 | 5.648 |
| su_back_pitch_deg | 2.717 | 2.305 | 2.515 | 2.334 |
| su_pitch_rate_dps | 47.965 | 47.027 | 47.717 | 47.278 |
| first_step_success | 0.827 | 0.887 | 0.827 | 0.869 |

## Walking

| metric | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| slip_mm_s | 13.196 | 12.854 | 12.997 | 12.759 |
| edge_frac | 0.194 | 0.186 | 0.182 | 0.190 |
| avg_speed_mps | 0.045 | 0.058 | 0.047 | 0.056 |
| forward_m | 1.069 | 1.101 | 1.089 | 1.091 |
| step_len_mm | 11.604 | 13.203 | 12.948 | 13.150 |
| cadence_steps_s | 3.265 | 3.400 | 3.220 | 3.385 |
| reached_1m | 0.388 | 0.431 | 0.412 | 0.427 |
| time_to_1m_s | 17.312 | 14.874 | 17.189 | 15.197 |

## Unsafe rate per cell

| cell | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| m_shell | 0.175 | 0.250 | 0.150 | 0.200 |
| m_cad | 0.075 | 0.175 | 0.075 | 0.100 |
| com_fwd15 | 0.000 | 0.075 | 0.000 | 0.125 |
| com_fwd22 | 0.125 | 0.175 | 0.100 | 0.175 |
| com_back15 | 0.475 | 0.600 | 0.425 | 0.550 |
| stiff_slow | 0.225 | 0.525 | 0.200 | 0.575 |
| fric_low | 0.200 | 0.325 | 0.200 | 0.400 |
| lean_fwd | 0.275 | 0.325 | 0.250 | 0.300 |
| lean_back | 0.075 | 0.175 | 0.075 | 0.175 |
| backfall | 0.025 | 0.000 | 0.025 | 0.000 |
| sequence | 0.100 | 0.100 | 0.125 | 0.075 |
| stiff_only | 0.050 | 0.150 | 0.025 | 0.125 |
| slow_only | 0.150 | 0.425 | 0.150 | 0.350 |

## Hard landings (> 2.5 BW) per touchdown, per cell

| cell | goal_v2 | juan_500k | V04-A_v2 | V04-B_j500 |
|---|---|---|---|---|
| m_shell | 0.0019 | 0.0658 | 0.0023 | 0.0550 |
| m_cad | 0.0015 | 0.0324 | 0.0015 | 0.0364 |
| com_fwd15 | 0.0002 | 0.0384 | 0.0002 | 0.0418 |
| com_fwd22 | 0.0012 | 0.0355 | 0.0007 | 0.0327 |
| com_back15 | 0.0047 | 0.0579 | 0.0038 | 0.0510 |
| stiff_slow | 0.0059 | 0.0813 | 0.0082 | 0.0669 |
| fric_low | 0.0008 | 0.0531 | 0.0005 | 0.0391 |
| lean_fwd | 0.0006 | 0.0381 | 0.0003 | 0.0279 |
| lean_back | 0.0005 | 0.0322 | 0.0005 | 0.0344 |
| backfall | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sequence | 0.0003 | 0.0281 | 0.0000 | 0.0236 |
| stiff_only | 0.0015 | 0.0434 | 0.0029 | 0.0435 |
| slow_only | 0.0008 | 0.0439 | 0.0003 | 0.0407 |

## Paired differences (identical episodes; 95 % CI)

* V04-A_v2 vs_goal_v2: -0.012 [-0.027, +0.004] (n 520)
* V04-A_v2 vs_juan_500k: -0.115 [-0.147, -0.084] (n 520)
* V04-A_v2 stiff_slow_vs_goal_v2: -0.025 [-0.111, +0.061] (n 40)
* V04-A_v2 stiff_slow_vs_juan_500k: -0.325 [-0.488, -0.162] (n 40)
* V04-A_v2 hard25_vs_parent: +0.013 [-0.030, +0.057] (n 520)
* V04-B_j500 vs_goal_v2: +0.092 [+0.062, +0.122] (n 520)
* V04-B_j500 vs_juan_500k: -0.012 [-0.034, +0.010] (n 520)
* V04-B_j500 stiff_slow_vs_goal_v2: +0.350 [+0.200, +0.500] (n 40)
* V04-B_j500 stiff_slow_vs_juan_500k: +0.050 [-0.018, +0.118] (n 40)
* V04-B_j500 hard25_vs_parent: -0.231 [-0.465, +0.004] (n 520)
* V04-A minus V04-B all-cell unsafe: -0.104 [-0.135, -0.073]

## V05 decision

V05 speed optimisation may start from: V04-A_v2 (all gate conditions met on the locked set).

Gate conditions (fixed, never relaxed): v04_eval.advance_decision. Simulation only; nothing was deployed.

