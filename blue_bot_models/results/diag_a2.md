# V06-A2 diagnosis: why V06-A 350K reduced pitch but not the forward surge (evaluation only)

V06A2_PROBE seeds (6.0M+), robot start, 8 cells x 16 seeds, 8 s episodes; 22 unstandable starts excluded (identical for all variants).

## Ablations (mean; paired difference vs V05-A in brackets for surge / pitch / unsafe)

| variant | surge 0-0.6 s mm | peak vx m/s | pitch+ deg | pitch- deg | pitch rate dps | roll deg | pitch osc | first lift s | stance load BW | stop 0-2 s | unsafe 8 s | forward 8 s m | alt steps by 3 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 0.6 [-38.9] | 0.006 | 0.33 [-7.49] | -3.45 | 20.2 | 2.54 | 0.03 | 1.41 | 0.99 | 0.009 | 0.415 [+0.396] | 0.049 | 0.1 |
| v05a | 39.5 [+0.0] | 0.121 | 7.83 [+0.00] | -0.28 | 47.1 | 5.54 | 0.10 | 0.26 | 1.57 | 0.009 | 0.019 [+0.000] | 0.444 | 6.8 |
| v06a | 34.9 [-4.6] | 0.120 | 6.28 [-1.55] | -0.40 | 42.5 | 5.09 | 0.02 | 0.26 | 1.55 | 0.000 | 0.000 [-0.019] | 0.460 | 6.8 |
| auth_0.5 | 37.4 [-2.2] | 0.120 | 6.89 [-0.93] | -0.29 | 45.0 | 5.28 | 0.07 | 0.26 | 1.57 | 0.000 | 0.000 [-0.019] | 0.457 | 6.8 |
| auth_1.5 | 32.0 [-7.6] | 0.124 | 5.87 [-1.96] | -0.77 | 39.7 | 4.85 | 0.08 | 0.25 | 1.55 | 0.009 | 0.009 [-0.009] | 0.462 | 6.7 |
| auth_2 | 28.3 [-11.2] | 0.130 | 5.89 [-1.93] | -1.48 | 40.3 | 4.69 | 0.20 | 0.25 | 1.53 | 0.000 | 0.000 [-0.019] | 0.468 | 6.7 |
| auth_3 | 17.7 [-21.8] | 0.147 | 6.33 [-1.49] | -3.34 | 43.7 | 4.40 | 0.92 | 0.26 | 1.53 | 0.000 | 0.019 [+0.000] | 0.457 | 6.2 |
| delay_0.1 | 34.5 [-5.1] | 0.129 | 6.14 [-1.69] | -0.17 | 40.3 | 4.98 | 0.02 | 0.27 | 1.53 | 0.000 | 0.000 [-0.019] | 0.462 | 6.9 |
| delay_0.2 | 35.5 [-4.1] | 0.133 | 6.51 [-1.31] | -0.16 | 42.0 | 5.00 | 0.04 | 0.26 | 1.53 | 0.000 | 0.000 [-0.019] | 0.462 | 6.8 |
| end_0.6 | 35.2 [-4.4] | 0.118 | 6.73 [-1.10] | -0.45 | 44.8 | 5.47 | 0.06 | 0.26 | 1.57 | 0.000 | 0.019 [+0.000] | 0.450 | 6.9 |
| end_1.0 | 34.9 [-4.6] | 0.120 | 6.33 [-1.50] | -0.42 | 43.7 | 5.32 | 0.06 | 0.26 | 1.56 | 0.000 | 0.000 [-0.019] | 0.453 | 6.9 |
| end_3.5 | 34.9 [-4.6] | 0.120 | 6.28 [-1.55] | -0.40 | 42.5 | 5.07 | 0.02 | 0.26 | 1.55 | 0.000 | 0.000 [-0.019] | 0.468 | 6.7 |
| only_hip | 40.1 [+0.5] | 0.120 | 7.25 [-0.58] | -0.37 | 47.2 | 5.68 | 0.09 | 0.25 | 1.58 | 0.009 | 0.019 [+0.000] | 0.459 | 7.0 |
| only_knee | 37.8 [-1.7] | 0.126 | 7.09 [-0.73] | -0.21 | 45.1 | 5.51 | 0.06 | 0.25 | 1.59 | 0.000 | 0.009 [-0.009] | 0.452 | 7.0 |
| only_ankle | 36.5 [-3.0] | 0.120 | 7.25 [-0.58] | -0.26 | 44.8 | 5.33 | 0.07 | 0.26 | 1.56 | 0.000 | 0.019 [+0.000] | 0.446 | 6.8 |
| only_hroll | 39.1 [-0.4] | 0.120 | 7.79 [-0.04] | -0.31 | 47.0 | 5.24 | 0.12 | 0.26 | 1.57 | 0.000 | 0.000 [-0.019] | 0.446 | 6.7 |
| no_ankle | 37.5 [-2.1] | 0.122 | 6.57 [-1.26] | -0.41 | 44.0 | 5.28 | 0.04 | 0.26 | 1.55 | 0.009 | 0.009 [-0.009] | 0.460 | 6.8 |
| cancel_sag_0.6 | 0.5 [-39.0] | 0.028 | 6.30 [-1.53] | -1.38 | 45.7 | 7.29 | 0.27 | 0.44 | 1.76 | 0.028 | 0.047 [+0.028] | 0.392 | 6.2 |

## Correction authority and timing (V06-A 350K, mean |K w delta| in action units; 1 unit = 14.3 deg of joint target)

| joint group | mean 0-0.3 s | mean 0.3-0.6 s | mean 0.6-1.5 s | share of ticks at >= 95 % of authority (0-0.6 s) | V05-A residual |a_base| 0-0.6 s |
|---|---|---|---|---|---|
| hip pitch | 0.061 | 0.027 | 0.022 | 0.000 | 0.176 |
| knee | 0.031 | 0.021 | 0.025 | 0.000 | 0.266 |
| ankle | 0.026 | 0.029 | 0.016 | 0.000 | 0.211 |
| hip roll | 0.038 | 0.019 | 0.024 | 0.000 | 0.226 |

## Startup cost landscape seen by V06-A (its own reward terms, recomputed per tick)

- surge cost saturated (CoM >= 30 mm ahead of the commanded distance) on **64 %** of the 2.5 s window for V05-A and **67 %** for V06-A 350K; it saturates at a median t = 0.48 s and stays saturated: at 2.5 s the CoM is still 48 mm (V05-A) / 62 mm (V06-A) ahead of the commanded distance.
- surge cost per startup: V05-A 45.9, V06-A 46.5 (of which 0-0.6 s: 4.8 / 3.3); attitude cost: 18.5 / 15.6.

## Timing of the lunge (mean traces)

- V05-A: forward acceleration peaks at 0.20 s, CoM velocity peaks at 0.26 s (0.119 m/s); V06-A peak 0.105 m/s.
