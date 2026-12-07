# Turn comparison, ±15°, seed block CMP_VALID (10 seeds per cell × 6 cells, matched, left and right separately)

|  | A1 L | A1 R | B1 L | B1 R | C1 L | C1 R |
|---|---|---|---|---|---|---|
| turns scored | 51 | 51 | 51 | 51 | 51 | 51 |
| completed (95 % CI) | 92 % (81 %–97 %) | 94 % (84 %–98 %) | 94 % (84 %–98 %) | 98 % (90 %–100 %) | 92 % (81 %–97 %) | 98 % (90 %–100 %) |
| protective stops | 4 {tilt: 4} | 3 {tilt: 3} | 3 {heading: 1, tilt: 1, gyro: 1} | 1 {gyro: 1} | 4 {gyro: 2, tilt: 2} | 1 {gyro: 1} |
| heading error mean / p95 (deg) | 0.0 / 1.7 | 0.0 / 1.3 | -5.1 / 12.3 | 3.9 / 10.3 | -2.8 / 10.5 | 1.1 / 9.1 |
| overshoot p95 (deg) | 9.9 | 5.9 | 5.9 | 5.0 | 8.6 | 10.2 |
| settled and still | 69 % | 84 % | 29 % | 43 % | 53 % | 57 % |
| turn time median (s) | 8.7 | 8.7 | 2.7 | 2.7 | 3.4 | 3.4 |
| displacement max p95 / final median (mm) | 175 / 32 | 145 / 23 | 71 / 57 | 80 / 52 | 109 / 84 | 109 / 84 |
| arc deviation p95 (mm) | n/a | n/a | 40 | 48 | 58 | 58 |
| endpoint error median / p95 (mm) | n/a | n/a | 15 / 34 | 17 / 51 | 21 / 49 | 22 / 55 |
| floor swept median / p95 (cm²) | 471 / 720 | 460 / 699 | 467 / 540 | 460 / 528 | 538 / 604 | 534 / 598 |
| clearance radius median / p95 (mm) | 168 / 284 | 164 / 252 | 180 / 197 | 180 / 202 | 208 / 225 | 210 / 228 |
| own pass criteria | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_foot_slide_p95_mm | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm |

Robot footprint at rest ≈ 277 cm². Floor swept = union of the top-down shadows of all 13 robot collision boxes during the turn (2 mm grid). Clearance radius = farthest swept point from the start torso position. Completion = HOLD_HOME without a protective stop. Settled and still = the 5 s hold meets every T6 limit.
- A1 command handling: 100 % of 4 (PASS)
- B1 command handling: 100 % of 4 (PASS)
- C1 command handling: 100 % of 4 (PASS)
