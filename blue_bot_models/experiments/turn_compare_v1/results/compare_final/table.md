# Turn comparison, ±15°, seed block CMP_FINAL (20 seeds per cell × 6 cells, matched, left and right separately)

|  | A1 L | A1 R | B1 L | B1 R | C1 L | C1 R | A2 L | A2 R | B2 L | B2 R | C2 L | C2 R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| turns scored | 104 | 104 | 104 | 104 | 104 | 104 | 104 | 104 | 104 | 104 | 104 | 104 |
| completed (95 % CI) | 94 % (88 %–97 %) | 90 % (83 %–95 %) | 96 % (91 %–98 %) | 98 % (93 %–99 %) | 91 % (84 %–95 %) | 95 % (89 %–98 %) | 96 % (91 %–98 %) | 93 % (87 %–97 %) | 97 % (92 %–99 %) | 100 % (96 %–100 %) | 97 % (92 %–99 %) | 95 % (89 %–98 %) |
| protective stops | 6 {heading: 2, tilt: 4} | 10 {heading: 4, tilt: 6} | 4 {tilt: 1, gyro: 3} | 2 {tilt: 1, gyro: 1} | 9 {heading: 3, tilt: 3, gyro: 3} | 5 {tilt: 4, gyro: 1} | 4 {heading: 1, tilt: 3} | 7 {tilt: 5, heading: 2} | 3 {tilt: 2, gyro: 1} | 0  | 3 {tilt: 1, gyro: 1, heading: 1} | 5 {gyro: 2, tilt: 3} |
| heading error mean / p95 (deg) | -0.2 / 1.9 | 0.1 / 1.5 | -4.7 / 12.2 | 3.6 / 12.3 | -2.0 / 10.0 | 1.3 / 11.5 | -0.3 / 2.6 | 0.2 / 1.7 | -3.5 / 10.6 | 2.1 / 11.0 | -1.6 / 7.2 | 0.9 / 7.1 |
| overshoot p95 (deg) | 8.3 | 9.0 | 6.6 | 8.1 | 7.2 | 8.6 | 5.8 | 6.3 | 6.9 | 9.3 | 8.5 | 9.1 |
| settled and still | 72 % | 76 % | 44 % | 41 % | 53 % | 59 % | 52 % | 53 % | 79 % | 77 % | 86 % | 86 % |
| turn time median (s) | 8.7 | 8.7 | 2.7 | 2.7 | 3.4 | 3.4 | 9.4 | 9.4 | 3.5 | 3.5 | 4.2 | 4.2 |
| displacement max p95 / final median (mm) | 182 / 27 | 143 / 26 | 81 / 55 | 74 / 52 | 111 / 83 | 106 / 81 | 203 / 27 | 138 / 26 | 85 / 55 | 79 / 53 | 118 / 85 | 107 / 84 |
| arc deviation p95 (mm) | n/a | n/a | 48 | 45 | 64 | 56 | n/a | n/a | 56 | 52 | 64 | 71 |
| endpoint error median / p95 (mm) | n/a | n/a | 18 / 45 | 18 / 43 | 24 / 60 | 22 / 55 | n/a | n/a | 19 / 50 | 19 / 46 | 25 / 66 | 25 / 64 |
| floor swept median / p95 (cm²) | 452 / 817 | 455 / 680 | 460 / 544 | 456 / 539 | 531 / 614 | 529 / 600 | 470 / 790 | 465 / 659 | 472 / 538 | 470 / 534 | 539 / 614 | 533 / 607 |
| clearance radius median / p95 (mm) | 164 / 311 | 164 / 249 | 181 / 203 | 179 / 198 | 204 / 233 | 207 / 224 | 164 / 303 | 161 / 235 | 186 / 211 | 185 / 204 | 210 / 242 | 211 / 231 |
| own pass criteria | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_foot_slide_p95_mm | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_drift_p95_mm, T6_foot_slide_p95_mm | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T5_unsafe_nominal, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm |

Robot footprint at rest ≈ 279 cm². Floor swept = union of the top-down shadows of all 13 robot collision boxes during the turn (2 mm grid). Clearance radius = farthest swept point from the start torso position. Completion = HOLD_HOME without a protective stop. Settled and still = the 5 s hold meets every T6 limit.
- A1 command handling: 100 % of 4 (PASS)
- B1 command handling: 100 % of 5 (PASS)
- C1 command handling: 100 % of 4 (PASS)
- A2 command handling: 100 % of 4 (PASS)
- B2 command handling: 100 % of 4 (PASS)
- C2 command handling: 100 % of 5 (PASS)
