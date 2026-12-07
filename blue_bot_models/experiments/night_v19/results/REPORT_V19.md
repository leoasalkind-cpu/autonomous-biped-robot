# Night V19: presentation commands (simulation only)

Campaign started 2026-12-06 00:10, training cutoff 2026-12-06 05:53:44, report built 2026-12-06 06:21 (deadline 2026-12-06 12:10). Everything below is local MuJoCo simulation: 1.76 kg with both covers, 50 Hz controller, the robust servo / bus model, existing action limits, zero simulation-only lift, every protective stop; the clock-anchored turn watchdog only during intentional turns. Development seeds chose every setting and checkpoint; the FINAL seed blocks below were used once, after selection.

## Recommendations

- **Combination:** `C1_turnV3` — turn -> V3 best ckpt_15418k at the DEV-selected LATE profile, tighter arc (only the turn changed)
- **Turn_Left(90) / Turn_Right(90):** `V3best_LATE_tight` (frozen V3 best at the DEV-selected profile / radius); rule: weaker-direction strict success, a trained child must beat the simpler frozen profile by a one-sided exact McNemar test (p < 0.05). Test: not needed
- **Walk_Forward(speed):** `parent_V13CLclr` (a child must keep completion, travel and straightness on both surfaces and raise each foot's lift by >= 10 %).
- **Stop_and_Stand():** `A_clr_S17stop` = the V17 hybrid stop logic (S_hybrid_res residual, 0.8 s handoff) around the clearance gait, frozen weights: FINAL 256/256 strict holds, 0 protective, standing ~2.0 s after STOP, 6-8 cm stopping distance, 254/256 restarts. No stop training was needed.

### What the night showed (summary)
- The gain came from a **frozen** change: V3 best at the slow-finish (LATE) profile and a tighter arc. In the full sequence it completes 78/128 vs 35/128 for the existing Pi pieces (39/64 on each surface); turns from rest 39/41 of 64 vs 30/21.
- **Turn training (V4 main lane, ~3.4 h) did not beat its frozen parent on held-out seeds**; later checkpoints got worse. The turn pilot (hold sole-slide penalty x2) cut hold failures 16 -> 6 but added protective stops; held-out weaker direction 37-41 vs 39 for frozen V3 (not better).
- The 32-per-direction DEV test was too noisy to rank checkpoints (two checkpoints 15k steps apart differed by up to 4/32); a 64-96-per-direction DEV test is needed for future selection.
- **Walking child (lift +25 % target) not adopted:** +9-14 % lift and same travel, but more sideways drift (~100 mm vs 60-80 mm) and 2 parquet failures on held-out seeds; the walking pilot (lift credit x2) added ~2 points of lift only.
- Remaining full-sequence failures for the recommended combination: right-turn heading misses at the end of the hold (14), left-turn tilt stops (6), walk-away tilt stops (5).

## Full presentation sequence (FINAL seeds; every attempted sequence counted)

walk -> STOP mid-stride -> hold -> turn from rest -> hold -> walk on the new heading -> STOP -> hold -> opposite turn -> hold; both orders, both surfaces, both cover placements.

| rank | candidate | completed (all) | parquet-like | mat-like | worse surface 95 % CI | turn L (of planned) | turn R (of planned) | restarts after a hold | most common first failure |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `C1_turnV3` | 78/128 (61 %) | 39/64 (61 %) | 39/64 (61 %) | 49–72 % | 62/128 | 53/128 | 273/323 | turn R: heading miss (14) |
| 2 | `C5_combined` | 78/128 (61 %) | 39/64 (61 %) | 39/64 (61 %) | 49–72 % | 62/128 | 53/128 | 273/323 | turn R: heading miss (14) |
| 3 | `C2_turn_V4_best_ckpt_4693k` | 75/128 (59 %) | 38/64 (59 %) | 37/64 (58 %) | 46–69 % | 51/128 | 48/128 | 269/319 | turn R: gyro (9) |
| 4 | `C2_turn_P_slip_ckpt_6338k` | 72/128 (56 %) | 41/64 (64 %) | 31/64 (48 %) | 37–60 % | 66/128 | 61/128 | 262/320 | turn R: heading miss (13) |
| 5 | `C0_baseline` | 35/128 (27 %) | 15/64 (23 %) | 20/64 (31 %) | 15–35 % | 40/128 | 35/128 | 182/275 | turn L: heading (46) |

- `C1_turnV3`: turn -> V3 best ckpt_15418k at the DEV-selected LATE profile, tighter arc (only the turn changed); first failures {'turn R: heading miss': 14, 'turn L: heading miss': 6, 'turn L: tilt': 6, 'walk-away+stop: tilt': 5, 'turn R: tilt': 5, 'walk+stop: gyro': 4, 'turn L: gyro': 3, 'turn L: heading': 3, 'turn R: gyro': 3, 'turn R: heading': 1}
- `C5_combined`: combination: turn V3best_LATE_tight, walker parent_V13CLclr, stop S17; first failures {'turn R: heading miss': 14, 'turn L: heading miss': 6, 'turn L: tilt': 6, 'walk-away+stop: tilt': 5, 'turn R: tilt': 5, 'walk+stop: gyro': 4, 'turn L: gyro': 3, 'turn L: heading': 3, 'turn R: gyro': 3, 'turn R: heading': 1}
- `C2_turn_V4_best_ckpt_4693k`: only the turn changed: V4_best_ckpt_4693k; first failures {'turn R: gyro': 9, 'turn R: heading miss': 7, 'turn R: tilt': 7, 'walk-away+stop: tilt': 6, 'turn L: heading miss': 6, 'turn R: heading': 5, 'turn L: tilt': 4, 'walk+stop: gyro': 4, 'turn L: heading': 2, 'walk-away+stop: heading': 1, 'turn L: gyro': 1, 'turn R: broke': 1}
- `C2_turn_P_slip_ckpt_6338k`: only the turn changed: P_slip_ckpt_6338k; first failures {'turn R: heading miss': 13, 'walk-away+stop: tilt': 8, 'turn R: gyro': 7, 'turn L: heading': 6, 'turn L: heading miss': 5, 'walk+stop: gyro': 4, 'turn L: gyro': 4, 'turn R: heading': 3, 'turn R: tilt': 3, 'walk-away+stop: broke': 1, 'turn L: tilt': 1, 'walk-away+stop: gyro': 1}
- `C0_baseline`: V13 CL clearance walk + S_hybrid_res stop + V17 T_signed half speed (K3, hybrid stop) = existing Pi pieces; first failures {'turn L: heading': 46, 'turn R: heading': 20, 'turn L: heading miss': 9, 'turn R: heading miss': 7, 'walk+stop: gyro': 4, 'walk-away+stop: tilt': 3, 'walk-away+stop: gyro': 2, 'turn R: gyro': 1, 'turn R: tilt': 1}

## Turn from rest after a real stop (FINAL seeds, 64 per direction)

| candidate | left strict | right strict | weaker 95 % CI | protective | turn time p50 (s) | displacement p50 (m) | overshoot p50 (deg) | hold failures | walk-away OK | first failures |
|---|---|---|---|---|---|---|---|---|---|---|
| `T17_halfspeed_P50` | 30/64 (47 %) | 21/64 (33 %) | 23–45 % | 50 | 12.54 / 12.54 | 0.62 / 0.49 | 1.96 / 0.19 | 10 | 75/128 | {'L sole_slide': 9, 'L protective:heading': 11, 'L overshoot': 5, 'L heading_miss': 3, 'L protective:gyro': 5, 'L before_turn:gyro': 1, 'R protective:heading': 25, 'R protective:gyro': 8, 'R heading_miss': 5, 'R overshoot': 2, 'R before_turn:gyro': 1, 'R sole_slide': 1, 'R protective:tilt': 1} |
| `V3best_LATE_tight` | 39/64 (61 %) | 41/64 (64 %) | 49–72 % | 25 | 15.39 / 14.58 | 0.82 / 0.89 | 4.09 / 4.04 | 16 | 98/128 | {'L protective:heading': 5, 'L protective:tilt': 7, 'L sole_slide': 5, 'L protective:gyro': 5, 'L overshoot': 2, 'L before_turn:gyro': 1, 'R protective:gyro': 5, 'R protective:heading': 2, 'R overshoot': 3, 'R sole_slide': 11, 'R protective:tilt': 1, 'R before_turn:gyro': 1} |
| `V4_best_ckpt_4693k` | 23/64 (36 %) | 33/64 (52 %) | 25–48 % | 32 | 15.41 / 15.02 | 0.81 / 0.88 | 4.13 / 3.69 | 33 | 92/128 | {'L sole_slide': 17, 'L protective:heading': 4, 'L protective:tilt': 11, 'L protective:gyro': 5, 'L overshoot': 3, 'L before_turn:gyro': 1, 'R protective:heading': 6, 'R heading_miss': 1, 'R protective:tilt': 3, 'R sole_slide': 16, 'R overshoot': 1, 'R protective:gyro': 3, 'R before_turn:gyro': 1} |
| `V4_final_ckpt_7341k` | 18/64 (28 %) | 30/64 (47 %) | 19–40 % | 33 | 15.48 / 15.25 | 0.82 / 0.85 | 4.35 / 4.20 | 35 | 90/128 | {'L sole_slide': 22, 'L protective:heading': 10, 'L overshoot': 2, 'L heading_miss': 2, 'L protective:tilt': 8, 'L protective:gyro': 1, 'L before_turn:gyro': 1, 'R heading_miss': 3, 'R protective:heading': 2, 'R protective:tilt': 5, 'R sole_slide': 13, 'R protective:gyro': 7, 'R overshoot': 3, 'R before_turn:gyro': 1} |
| `V4_devpooled_ckpt_1049k` | 38/64 (59 %) | 39/64 (61 %) | 47–71 % | 24 | 15.48 / 14.68 | 0.83 / 0.85 | 4.96 / 3.58 | 17 | 100/128 | {'L protective:heading': 8, 'L overshoot': 4, 'L sole_slide': 7, 'L protective:tilt': 4, 'L before_turn:gyro': 1, 'L protective:gyro': 2, 'R heading_miss': 1, 'R protective:gyro': 5, 'R overshoot': 3, 'R sole_slide': 10, 'R protective:heading': 3, 'R protective:tilt': 2, 'R before_turn:gyro': 1} |
| `P_slip_ckpt_6338k` | 34/64 (53 %) | 44/64 (69 %) | 41–65 % | 29 | 15.43 / 15.06 | 0.85 / 0.90 | 3.75 / 4.47 | 6 | 95/128 | {'L overshoot': 7, 'L protective:heading': 10, 'L protective:tilt': 6, 'L protective:gyro': 3, 'L heading_miss': 1, 'L sole_slide': 2, 'L before_turn:gyro': 1, 'R protective:heading': 3, 'R overshoot': 4, 'R protective:tilt': 3, 'R sole_slide': 4, 'R protective:gyro': 4, 'R heading_miss': 1, 'R before_turn:gyro': 1} |
| `P_slip_ckpt_1508k` | 37/64 (58 %) | 41/64 (64 %) | 46–69 % | 29 | 15.38 / 14.58 | 0.86 / 0.87 | 4.09 / 3.78 | 6 | 95/128 | {'L overshoot': 3, 'L protective:tilt': 8, 'L heading_miss': 2, 'L protective:heading': 5, 'L protective:gyro': 5, 'L sole_slide': 3, 'L before_turn:gyro': 1, 'R protective:heading': 4, 'R protective:tilt': 2, 'R sole_slide': 3, 'R overshoot': 7, 'R protective:gyro': 5, 'R heading_miss': 1, 'R before_turn:gyro': 1} |

### Before training: frozen-weight comparison from rest (DEV, 32 per direction, preliminary)

| variant | left | right | protective | first failures |
|---|---|---|---|---|
| T17_LATE_R0 | 20/32 | 18/32 | 16 | L {'protective:heading': 4, 'before_turn:heading': 2, 'protective:gyro': 3, 'heading_miss': 1, 'before_turn:gyro': 2} R {'protective:heading': 9, 'before_turn:heading': 2, 'heading_miss': 1, 'before_turn:gyro': 2} |
| T17_P40_R0 | 17/32 | 15/32 | 17 | L {'protective:heading': 7, 'before_turn:heading': 2, 'protective:gyro': 1, 'heading_miss': 3, 'before_turn:gyro': 2} R {'protective:heading': 9, 'before_turn:heading': 2, 'overshoot': 4, 'before_turn:gyro': 2} |
| T17_P50_R0 | 6/32 | 10/32 | 30 | L {'protective:heading': 14, 'overshoot': 5, 'before_turn:heading': 2, 'protective:gyro': 2, 'before_turn:gyro': 2, 'heading_miss': 1} R {'protective:heading': 14, 'before_turn:heading': 2, 'overshoot': 3, 'heading_miss': 1, 'before_turn:gyro': 2} |
| T17_P50_Rtight | 11/32 | 11/32 | 27 | L {'protective:heading': 12, 'overshoot': 3, 'before_turn:heading': 2, 'protective:gyro': 1, 'before_turn:gyro': 2, 'heading_miss': 1} R {'protective:heading': 14, 'before_turn:heading': 2, 'sole_slide': 1, 'before_turn:gyro': 2, 'overshoot': 2} |
| T17_P50_Rwide | 8/32 | 10/32 | 29 | L {'protective:heading': 13, 'before_turn:heading': 2, 'protective:gyro': 2, 'overshoot': 2, 'sole_slide': 1, 'before_turn:gyro': 2, 'heading_miss': 2} R {'protective:heading': 14, 'before_turn:heading': 2, 'sole_slide': 1, 'overshoot': 3, 'before_turn:gyro': 2} |
| V3_LATE_R0 | 17/32 | 17/32 | 5 | L {'overshoot': 5, 'before_turn:heading': 2, 'heading_miss': 1, 'sole_slide': 3, 'protective:tilt': 2, 'before_turn:gyro': 2} R {'overshoot': 4, 'sole_slide': 3, 'heading_miss': 1, 'before_turn:heading': 2, 'protective:heading': 2, 'protective:tilt': 1, 'before_turn:gyro': 2} |
| V3_P40_R0 | 21/32 | 16/32 | 11 | L {'heading_miss': 1, 'before_turn:heading': 2, 'protective:tilt': 3, 'protective:heading': 2, 'overshoot': 1, 'before_turn:gyro': 2} R {'protective:heading': 4, 'protective:gyro': 1, 'heading_miss': 1, 'before_turn:heading': 2, 'overshoot': 5, 'before_turn:gyro': 2, 'protective:tilt': 1} |
| V3_P50_R0 | 16/32 | 14/32 | 13 | L {'overshoot': 5, 'before_turn:heading': 2, 'heading_miss': 2, 'sole_slide': 1, 'protective:tilt': 2, 'protective:gyro': 1, 'protective:heading': 1, 'before_turn:gyro': 2} R {'protective:heading': 3, 'before_turn:heading': 2, 'overshoot': 5, 'protective:tilt': 4, 'before_turn:gyro': 2, 'protective:gyro': 2} |
| V3_P50_Rtight | 17/32 | 15/32 | 12 | L {'protective:gyro': 1, 'overshoot': 3, 'before_turn:heading': 2, 'protective:heading': 3, 'protective:tilt': 2, 'heading_miss': 1, 'before_turn:gyro': 2, 'sole_slide': 1} R {'protective:gyro': 5, 'before_turn:heading': 2, 'overshoot': 4, 'protective:heading': 1, 'sole_slide': 3, 'before_turn:gyro': 2} |
| V3_P50_Rwide | 15/32 | 12/32 | 13 | L {'protective:heading': 1, 'overshoot': 4, 'before_turn:heading': 2, 'heading_miss': 4, 'sole_slide': 1, 'protective:gyro': 1, 'protective:tilt': 2, 'before_turn:gyro': 2} R {'protective:heading': 3, 'before_turn:heading': 2, 'overshoot': 5, 'protective:gyro': 3, 'protective:tilt': 3, 'sole_slide': 2, 'before_turn:gyro': 2} |

Selection: {'profile': 'LATE', 'radius': 'Rtight', 'v_turn': 0.015, 'speed_variant': 'LATE_R0', 'radius_variant': 'P50_Rtight', 'rule': 'V3 policy; highest weaker-direction strict turn success, ties -> fewer protective stops -> current setting'}. V3 held-out turns while walking, first failure: {'right': {'fall': 1, 'overshoot': 7, 'sole_slide': 27, 'heading_miss': 2, 'protective:gyro': 4, 'protective:heading': 4}, 'left': {'sole_slide': 30, 'heading_miss': 1, 'protective:gyro': 4, 'protective:heading': 3, 'protective:tilt': 2, 'overshoot': 1}}

### Turn training curve (DEV transition test, 32 per direction, preliminary)

| checkpoint | steps | active min | left | right | weaker | protective | walk-away OK | completed |
|---|---|---|---|---|---|---|---|---|
| ckpt_1049k | 1,049,180 | 30.0 | 20/32 | 19/32 | 0.594 | 8 | 47 | 42 |
| ckpt_2161k | 2,161,510 | 60.0 | 22/32 | 18/32 | 0.562 | 7 | 48 | 43 |
| ckpt_3334k | 3,334,365 | 90.0 | 16/32 | 15/32 | 0.469 | 9 | 45 | 39 |
| ckpt_4491k | 4,491,330 | 120.0 | 14/32 | 17/32 | 0.438 | 9 | 47 | 41 |
| ckpt_4693k | 4,693,060 | 125.5 | 20/32 | 21/32 | 0.625 | 8 | 48 | 45 |
| ckpt_5686k | 5,686,180 | 155.5 | 18/32 | 17/32 | 0.531 | 12 | 43 | 40 |
| ckpt_6727k | 6,727,300 | 185.5 | 18/32 | 20/32 | 0.562 | 10 | 45 | 41 |
| ckpt_7326k | 7,326,080 | 200.6 | 20/32 | 17/32 | 0.531 | 6 | 49 | 45 |
| ckpt_7341k | 7,341,315 | 201.0 | 18/32 | 21/32 | 0.562 | 10 | 45 | 42 |

Best (DEV): ckpt_4693k; blocks: [('3.0', 'still improving (newest 0.625 = best 0.625; ckpt_1049k 0.594, ckpt_2161k 0.562, ckpt_3334k 0.469, ckpt_4491k 0.438, ckpt_4693k 0.625); +60 min'), ('4.0', 'plateau / decline: newest two best 0.562 < best 0.625 (parent 0.531; ckpt_1049k 0.594, ckpt_2161k 0.562, ckpt_3334k 0.469, ckpt_4491k 0.438, ckpt_4693k 0.625, ckpt_5686k 0.531, ckpt_6727k 0.562, ckpt_7326k 0.531, ckpt_7341k 0.562)')]

## Walking (FINAL seeds, 32 episodes per cell, 15 s Pi profile)

| model | surface | command | completed | travel (m) | speed after ramp (m/s) | lateral at end (m) | |heading err| mean (deg) | ankle lift L / R (mm) | lowest-foot clearance peak L / R (mm) | falls / stops |
|---|---|---|---|---|---|---|---|---|---|---|
| `child_best_checkpoint_4000k` | mat | 0.025 | 32/32 (100 %) | 1.468 | 0.103 | 0.101 | 3.0 | 13.5 / 12.5 | 29.6 / 28.6 | {} |
| `child_best_checkpoint_4000k` | mat | 0.05 | 32/32 (100 %) | 1.615 | 0.116 | 0.099 | 3.2 | 13.8 / 12.9 | 29.7 / 28.7 | {} |
| `child_best_checkpoint_4000k` | parquet | 0.025 | 30/32 (94 %) | 1.209 | 0.087 | 0.102 | 3.5 | 13.0 / 11.8 | 28.2 / 26.8 | {'broke': 1, 'tilt': 1} |
| `child_best_checkpoint_4000k` | parquet | 0.05 | 28/32 (88 %) | 1.286 | 0.100 | 0.103 | 4.0 | 13.1 / 11.8 | 27.9 / 26.4 | {'gyro': 2, 'tilt': 2} |
| `child_devbest_checkpoint_4000k` | mat | 0.025 | 32/32 (100 %) | 1.468 | 0.103 | 0.101 | 3.0 | 13.5 / 12.5 | 29.6 / 28.6 | {} |
| `child_devbest_checkpoint_4000k` | mat | 0.05 | 32/32 (100 %) | 1.615 | 0.116 | 0.099 | 3.2 | 13.8 / 12.9 | 29.7 / 28.7 | {} |
| `child_devbest_checkpoint_4000k` | parquet | 0.025 | 30/32 (94 %) | 1.209 | 0.087 | 0.102 | 3.5 | 13.0 / 11.8 | 28.2 / 26.8 | {'broke': 1, 'tilt': 1} |
| `child_devbest_checkpoint_4000k` | parquet | 0.05 | 28/32 (88 %) | 1.286 | 0.100 | 0.103 | 4.0 | 13.1 / 11.8 | 27.9 / 26.4 | {'gyro': 2, 'tilt': 2} |
| `child_final_checkpoint_6000k` | mat | 0.025 | 31/32 (97 %) | 1.463 | 0.105 | 0.096 | 3.4 | 13.5 / 12.5 | 30.1 / 29.1 | {'broke': 1} |
| `child_final_checkpoint_6000k` | mat | 0.05 | 31/32 (97 %) | 1.577 | 0.116 | 0.107 | 3.7 | 13.7 / 12.9 | 30.0 / 29.0 | {'broke': 1} |
| `child_final_checkpoint_6000k` | parquet | 0.025 | 29/32 (91 %) | 1.213 | 0.088 | 0.108 | 4.0 | 12.7 / 11.5 | 28.2 / 26.8 | {'broke': 1, 'gyro': 2} |
| `child_final_checkpoint_6000k` | parquet | 0.05 | 27/32 (84 %) | 1.242 | 0.097 | 0.113 | 4.6 | 12.9 / 11.4 | 28.0 / 25.9 | {'gyro': 3, 'heading': 2} |
| `parent_V13CLclr` | mat | 0.025 | 32/32 (100 %) | 1.377 | 0.097 | 0.079 | 3.1 | 11.8 / 10.8 | 25.0 / 23.9 | {} |
| `parent_V13CLclr` | mat | 0.05 | 32/32 (100 %) | 1.474 | 0.106 | 0.075 | 3.3 | 12.2 / 11.2 | 25.0 / 24.0 | {} |
| `parent_V13CLclr` | parquet | 0.025 | 32/32 (100 %) | 1.213 | 0.086 | 0.060 | 3.3 | 11.7 / 10.8 | 24.1 / 23.2 | {} |
| `parent_V13CLclr` | parquet | 0.05 | 28/32 (88 %) | 1.172 | 0.086 | 0.061 | 3.7 | 11.5 / 10.8 | 23.5 / 22.8 | {'broke': 2, 'heading': 1, 'tilt': 1} |

Qualification: {'child_best_checkpoint_4000k': {'qualifies': False, 'why_not': ['parquet: completion 30/32 < parent 32/32', 'parquet: |lateral end| 0.102 > parent 0.060 + 0.010', 'parquet: lift R 11.8 mm < 1.10 x parent 10.8 mm', 'mat: |lateral end| 0.101 > parent 0.079 + 0.010']}, 'child_final_checkpoint_6000k': {'qualifies': False, 'why_not': ['parquet: completion 29/32 < parent 32/32', 'parquet: |lateral end| 0.108 > parent 0.060 + 0.010', 'parquet: lift L 12.7 mm < 1.10 x parent 11.7 mm', 'parquet: lift R 11.5 mm < 1.10 x parent 10.8 mm', 'mat: |lateral end| 0.096 > parent 0.079 + 0.010']}, 'child_devbest_checkpoint_4000k': {'qualifies': False, 'why_not': ['parquet: completion 30/32 < parent 32/32', 'parquet: |lateral end| 0.102 > parent 0.060 + 0.010', 'parquet: lift R 11.8 mm < 1.10 x parent 10.8 mm', 'mat: |lateral end| 0.101 > parent 0.079 + 0.010']}}

Parent baseline (BASE seeds, 0.025 m/s, both surfaces): mean ankle lift L 10.5 mm, R 10.3 mm -> targets 13.1 / 12.9 mm (x 1.25). toe_clear_peak = lowest foot-geometry point above the floor, peak per swing (a different quantity from the old toe-clearance figures)

### Walking training curve (DEV monitor: 4 seeds nominal + forward kicks, preliminary)

| checkpoint | verdict | score | lift L / R (cm) | travel (m) | mean |cross-track| (mm) | robust balance fails |
|---|---|---|---|---|---|---|
| checkpoint_0k | ELIGIBLE | 0.8197 | 1.19 / 1.27 | 1.303 | 88.1 | 2/16 |
| checkpoint_500k | ELIGIBLE | 0.8445 | 1.21 / 1.34 | 1.33 | 94.6 | 1/16 |
| checkpoint_1000k | ELIGIBLE | 0.8617 | 1.19 / 1.34 | 1.287 | 86.8 | 0/16 |
| checkpoint_1500k | ELIGIBLE | 0.8613 | 1.19 / 1.35 | 1.259 | 91.6 | 0/16 |
| checkpoint_2000k | ELIGIBLE | 0.8604 | 1.19 / 1.36 | 1.249 | 86.0 | 0/16 |
| checkpoint_2500k | ELIGIBLE | 0.8691 | 1.24 / 1.38 | 1.248 | 86.9 | 0/16 |
| checkpoint_3000k | NOT_ELIGIBLE | 0.7527 | 1.25 / 1.39 | 1.131 | 74.2 | 4/16 |
| checkpoint_3500k | ELIGIBLE | 0.8743 | 1.27 / 1.36 | 1.291 | 76.3 | 0/16 |
| checkpoint_4000k | ELIGIBLE | 0.875 | 1.28 / 1.35 | 1.298 | 72.0 | 0/16 |
| checkpoint_4500k | NOT_ELIGIBLE | 0.86 | 1.29 / 1.39 | 1.236 | 62.5 | 0/16 |
| checkpoint_5000k | NOT_ELIGIBLE | 0.7982 | 1.28 / 1.35 | 1.101 | 64.3 | 1/16 |
| checkpoint_5500k | NOT_ELIGIBLE | 0.8048 | 1.28 / 1.35 | 1.172 | 59.7 | 1/16 |
| checkpoint_6000k | ELIGIBLE | 0.8724 | 1.26 / 1.31 | 1.297 | 66.7 | 0/16 |

## Stop_and_Stand() on the clearance gait (FINAL seeds)

| candidate | surface | v (m/s) | n | protective | stands + holds | strict hold (95 % CI) | latency to first brake tick p50 (s) | request -> standing p50 / p90 (s) | stopping distance p50 (m) | extra steps p50 | restart OK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_clr_S17stop` | parquet | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.98 / 2.10 | 0.07 | 2.00 | 64/64 |
| `A_clr_S17stop` | parquet | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.96 / 2.10 | 0.07 | 2.00 | 64/64 |
| `A_clr_S17stop` | mat | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.98 / 2.12 | 0.07 | 2.00 | 62/64 |
| `A_clr_S17stop` | mat | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.98 / 2.14 | 0.08 | 2.00 | 64/64 |
| `B_clr_ownstop` | parquet | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.91 / 2.04 | 0.07 | 2.00 | 64/64 |
| `B_clr_ownstop` | parquet | 0.05 | 64 | 0 | 64 | 58 (81–96 %) | 0.04 | 1.70 / 2.06 | 0.07 | 2.00 | 64/64 |
| `B_clr_ownstop` | mat | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.76 / 2.04 | 0.08 | 2.00 | 61/64 |
| `B_clr_ownstop` | mat | 0.05 | 64 | 0 | 64 | 62 (89–99 %) | 0.04 | 1.72 / 2.13 | 0.08 | 2.00 | 64/64 |
| `R_S17_alone` | parquet | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 1.98 / 2.11 | 0.07 | 2.00 | 62/64 |
| `R_S17_alone` | parquet | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.00 / 2.11 | 0.06 | 2.00 | 63/64 |
| `R_S17_alone` | mat | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.03 / 2.12 | 0.08 | 2.00 | 60/64 |
| `R_S17_alone` | mat | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.03 / 2.12 | 0.07 | 2.00 | 63/64 |

By gait phase at the request (stands + holds / n):
- `A_clr_S17stop|parquet|0.025`: left swing 30/30 (strict 30), right swing 24/24 (strict 24), double support 10/10 (strict 10)
- `A_clr_S17stop|parquet|0.05`: left swing 24/24 (strict 24), right swing 27/27 (strict 27), double support 12/12 (strict 12)
- `A_clr_S17stop|mat|0.025`: left swing 30/30 (strict 30), right swing 24/24 (strict 24), double support 10/10 (strict 10)
- `A_clr_S17stop|mat|0.05`: left swing 23/23 (strict 23), right swing 29/29 (strict 29), double support 12/12 (strict 12)
- `B_clr_ownstop|parquet|0.025`: left swing 30/30 (strict 30), right swing 24/24 (strict 24), double support 10/10 (strict 10)
- `B_clr_ownstop|parquet|0.05`: left swing 24/24 (strict 20), right swing 27/27 (strict 25), double support 12/12 (strict 12)
- `B_clr_ownstop|mat|0.025`: left swing 30/30 (strict 30), right swing 24/24 (strict 24), double support 10/10 (strict 10)
- `B_clr_ownstop|mat|0.05`: left swing 23/23 (strict 21), right swing 29/29 (strict 29), double support 12/12 (strict 12)
- `R_S17_alone|parquet|0.025`: left swing 31/31 (strict 31), right swing 17/17 (strict 17), double support 16/16 (strict 16)
- `R_S17_alone|parquet|0.05`: left swing 29/29 (strict 29), right swing 24/24 (strict 24), double support 11/11 (strict 11)
- `R_S17_alone|mat|0.025`: left swing 29/29 (strict 29), right swing 16/16 (strict 16), double support 19/19 (strict 19)
- `R_S17_alone|mat|0.05`: left swing 28/28 (strict 28), right swing 21/21 (strict 21), double support 15/15 (strict 15)

## Stop_and_Stand() on the clearance gait (DEV seeds)

| candidate | surface | v (m/s) | n | protective | stands + holds | strict hold (95 % CI) | latency to first brake tick p50 (s) | request -> standing p50 / p90 (s) | stopping distance p50 (m) | extra steps p50 | restart OK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_clr_S17stop` | parquet | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.16 / 2.22 | 0.07 | 2.00 | 64/64 |
| `A_clr_S17stop` | parquet | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.20 / 2.29 | 0.07 | 2.00 | 64/64 |
| `A_clr_S17stop` | mat | 0.025 | 64 | 0 | 64 | 60 (85–98 %) | 0.04 | 2.20 / 2.26 | 0.08 | 2.00 | 64/64 |
| `A_clr_S17stop` | mat | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.22 / 2.37 | 0.08 | 2.00 | 64/64 |
| `B_clr_ownstop` | parquet | 0.025 | 64 | 0 | 64 | 46 (60–81 %) | 0.04 | 2.00 / 2.20 | 0.08 | 2.00 | 64/64 |
| `B_clr_ownstop` | parquet | 0.05 | 64 | 2 | 62 | 62 (89–99 %) | 0.04 | 2.05 / 2.16 | 0.07 | 2.00 | 62/62 |
| `B_clr_ownstop` | mat | 0.025 | 64 | 0 | 64 | 58 (81–96 %) | 0.04 | 2.00 / 2.26 | 0.09 | 2.00 | 64/64 |
| `B_clr_ownstop` | mat | 0.05 | 64 | 2 | 62 | 62 (89–99 %) | 0.04 | 2.08 / 2.18 | 0.08 | 2.00 | 62/62 |
| `R_S17_alone` | parquet | 0.025 | 64 | 0 | 64 | 59 (83–97 %) | 0.04 | 2.16 / 2.24 | 0.07 | 2.00 | 64/64 |
| `R_S17_alone` | parquet | 0.05 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.24 / 2.30 | 0.07 | 2.00 | 64/64 |
| `R_S17_alone` | mat | 0.025 | 64 | 0 | 64 | 64 (94–100 %) | 0.04 | 2.18 / 2.24 | 0.08 | 2.00 | 64/64 |
| `R_S17_alone` | mat | 0.05 | 64 | 2 | 62 | 62 (89–99 %) | 0.04 | 2.26 / 2.32 | 0.08 | 2.00 | 62/62 |

By gait phase at the request (stands + holds / n):
- `A_clr_S17stop|parquet|0.025`: left swing 31/31 (strict 31), right swing 27/27 (strict 27), double support 5/5 (strict 5)
- `A_clr_S17stop|parquet|0.05`: left swing 24/24 (strict 24), right swing 33/33 (strict 33), double support 7/7 (strict 7)
- `A_clr_S17stop|mat|0.025`: left swing 29/29 (strict 27), right swing 27/27 (strict 27), double support 8/8 (strict 6)
- `A_clr_S17stop|mat|0.05`: left swing 22/22 (strict 22), right swing 30/30 (strict 30), double support 12/12 (strict 12)
- `B_clr_ownstop|parquet|0.025`: left swing 31/31 (strict 19), right swing 27/27 (strict 23), double support 5/5 (strict 3)
- `B_clr_ownstop|parquet|0.05`: left swing 24/24 (strict 24), right swing 31/33 (strict 31), double support 7/7 (strict 7)
- `B_clr_ownstop|mat|0.025`: left swing 29/29 (strict 27), right swing 27/27 (strict 24), double support 8/8 (strict 7)
- `B_clr_ownstop|mat|0.05`: left swing 22/22 (strict 22), right swing 28/30 (strict 28), double support 12/12 (strict 12)
- `R_S17_alone|parquet|0.025`: left swing 28/28 (strict 24), right swing 22/22 (strict 22), double support 14/14 (strict 13)
- `R_S17_alone|parquet|0.05`: left swing 26/26 (strict 26), right swing 25/25 (strict 25), double support 13/13 (strict 13)
- `R_S17_alone|mat|0.025`: left swing 27/27 (strict 27), right swing 18/18 (strict 18), double support 19/19 (strict 19)
- `R_S17_alone|mat|0.05`: left swing 24/26 (strict 24), right swing 22/22 (strict 22), double support 16/16 (strict 16)

## Follow-up pilots

### P-turn-slip (turning) — preliminary

- **parent:** turn_90_v4 main lane ckpt_1049k (DEV best; sha256 d8fe0561bf96...), copied to experiments/turn_models/turn_90_v4/runs/v4p_slip_20261206/parent
- **observed failure:** main-lane DEV transition test declined after ckpt_1049k (weaker 0.594 -> 0.562 -> 0.469 -> 0.438); sole slide in the post-turn hold grew from 4 to 8 failures and tilt protective stops from 1 to 5 by ckpt_3334k
- **change:** ONE variable: hold sole-slide penalty weight w_slip 0.8 -> 1.6 (same free / full thresholds); same episodes mix, rewards, profile LATE, arc 0.015 m/s, PPO settings
- **success criterion:** on the same 64 DEV transition sequences: weaker-direction strict >= 21/32 (parent 19/32) AND sole-slide failures <= 4 AND protective <= 10 (parent 8); otherwise no improvement. 30-60 min first review; extend in 60-min blocks only while improving
- **run:** experiments/turn_models/turn_90_v4/runs/v4p_slip_20261206
- **training:** ~156 min active in 3 blocks (02:39-04:17 with 5 envs, 04:47-05:50 with 8 envs), 6.34 M steps
- **result:** vs parent main-lane ckpt_1049k on the SAME 128 new DEV sequences (64 per direction): parent 37 L / 37 R; pilot 1508k 45/44, 2047k 43/44, 2630k 44/46, 3204k 44/47, 3284k 42/42, 4066k 44/42, 4795k 43/45, 5524k 42/46, 6338k 47/46. On the original 32-per-direction test the pilot looked worse (that test was too noisy: two parent-lane checkpoints 15k steps apart differed by up to 4/32).
- **verdict:** IMPROVED on DEV (preliminary; +7 to +10 per 64 in each direction over its parent, fewer protective stops), plateaued after ~45 min; held-out result in the final comparison decides; merits more training only if the held-out test confirms it

### P-walk-lift (walking) — preliminary

- **parent:** night V19 walking lane C_L125 checkpoint_4000k (DEV-monitor best; sha256 d9499c4bfde2...), copied to experiments/night_v19/runs/w19p_lift_20261206/parent
- **observed failure:** walking lane plateaued at 4.0M: on 64 matched DEV episodes mean ankle lift rose only +11 % (L) / +16 % (R) over the V13 parent (target +25 %), while completion 64/64, travel +6-13 % and drift unchanged; checkpoints 4.5-6M did not lift more and lost stability
- **change:** ONE variable: lift target credit weight w_target 0.2 -> 0.4 (credit still capped at each foot's target; every other term unchanged)
- **success criterion:** on the same 64 DEV walk episodes vs checkpoint_4000k: mean ankle lift >= +20 % over the V13 parent on BOTH feet at 0.025 m/s on both surfaces, AND completion >= 4000k - 1, travel >= 0.95 x 4000k, |lateral at end| <= 4000k + 10 mm on both surfaces; otherwise no improvement. ~45-60 min first review
- **run:** experiments/night_v19/runs/w19p_lift_20261206
- **training:** 1,000,000 steps, 03:03-03:33 (~30 min wall, 3 envs)
- **result:** matched 64 DEV episodes (0.025 m/s): mean ankle lift vs the V13 parent L +14 % / R +14 % (mat), L +14 % / R +18 % (parquet) [4000k parent: +12/+13 and +12/+16]; completion mat 16/16, parquet 14/16 (4000k 16/16, 16/16); travel 1.406 / 1.279 m (4000k 1.419 / 1.328); |lateral end| 0.061 / 0.086 m (4000k 0.046 / 0.073). Training monitor lift 1.30 / 1.36 cm (parent 1.28 / 1.35).
- **verdict:** NOT improved (preliminary): +2 percentage points of lift only, below the +20 % criterion; parquet completion fell by 2 (criterion: at most 1). Stopped after the first review; walking keeps checkpoint_4000k as its best. Does not merit more training in this form.

## Jobs that failed or were skipped

- walk_train_7500k: SKIPPED after cutoff 

## Still to be tested on hardware

- Everything here is simulation. On the robot (Pi powered by you, two-Enter workflow, existing protections):
  1. Live STOP (`--live-stop`, the `s` key or `python3 bluebot_command.py Stop_and_Stand`): code + Mac tests only (tests/test_live_stop.py 18/18); deploy and rehearse when the Pi is back.
  2. The clearance walker with the hybrid stop logic (stop candidate A) as one bundle: needs an exporter run + parity + rehearsal (only S_hybrid_res alone and V15 clearance stops were physically tested).
  3. Turn from rest after a stop: the launcher currently starts turns only while walking (`--turn-at`); a turn-from-stance mode (soft restart, plan anchored at the restart) and the LATE profile / tighter-arc command need launcher + watchdog support, then parity and rehearsal.
  4. Walk-away after a turn and the full sequence in one run: needs the multi-command controller (not on the Pi yet).
  5. Any walking child: export, parity, rehearsal, floor walks on parquet and on the mat (the simulated floor is rigid; mat compliance / catching is not modelled).
  6. Sole slide, torso drift and foot lift-off during holds need the side video / tape; the Pi measures tilt and rotation only.
