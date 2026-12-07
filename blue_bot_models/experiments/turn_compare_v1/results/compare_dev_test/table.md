# Turn comparison, ±15°, seed block CMP_DEV (4 seeds per cell × 6 cells, matched, left and right separately)

|  | A1 L | A1 R | B-scripted L | B-scripted R | C-scripted L | C-scripted R |
|---|---|---|---|---|---|---|
| turns scored | 17 | 17 | 17 | 17 | 17 | 17 |
| completed (95 % CI) | 71 % (47 %–87 %) | 71 % (47 %–87 %) | 100 % (82 %–100 %) | 100 % (82 %–100 %) | 100 % (82 %–100 %) | 100 % (82 %–100 %) |
| protective stops | 5 {heading: 3, tilt: 2} | 5 {tilt: 5} | 0  | 0  | 0  | 0  |
| heading error mean / p95 (deg) | 0.0 / 1.0 | 0.5 / 1.4 | -4.9 / 12.6 | 3.4 / 11.4 | -3.2 / 9.2 | 1.7 / 12.6 |
| overshoot p95 (deg) | 3.4 | 8.1 | 11.8 | 11.7 | 10.1 | 11.8 |
| settled and still | 53 % | 59 % | 35 % | 47 % | 47 % | 29 % |
| turn time median (s) | 6.1 | 7.5 | 2.7 | 2.7 | 3.4 | 3.4 |
| displacement max p95 / final median (mm) | 110 / 22 | 88 / 35 | 82 / 51 | 61 / 46 | 111 / 81 | 92 / 80 |
| arc deviation p95 (mm) | n/a | n/a | 50 | 50 | 68 | 67 |
| endpoint error median / p95 (mm) | n/a | n/a | 16 / 44 | 21 / 45 | 23 / 71 | 19 / 60 |
| floor swept median / p95 (cm²) | 440 / 617 | 449 / 611 | 455 / 527 | 459 / 484 | 525 / 602 | 531 / 560 |
| clearance radius median / p95 (mm) | 160 / 221 | 174 / 197 | 181 / 200 | 175 / 185 | 208 / 233 | 201 / 220 |
| own pass criteria | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_foot_slide_p95_mm | fail: T2_overshoot_p95, T3_max_dist_p95_mm, T4_slip_p95_mm, T4_footprint_p95_mm, T5_unsafe_rate, T6_hold_rate, T6_turn_time_p95_s, T6_drift_p95_mm, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T6_drift_p95_mm, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T6_yaw_drift_p95_deg, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T6_foot_slide_p95_mm | fail: H1_bias, H1_p95_abs_err, H2_overshoot_p95, P1_arc_dev_p95_mm, P2_end_err_p95_mm, T6_foot_slide_p95_mm |

Robot footprint at rest ≈ 271 cm². Floor swept = union of the top-down shadows of all 13 robot collision boxes during the turn (2 mm grid). Clearance radius = farthest swept point from the start torso position. Completion = HOLD_HOME without a protective stop. Settled and still = the 5 s hold meets every T6 limit.
- A1 command handling: 100 % of 3 (PASS)
- B-scripted command handling: 100 % of 4 (PASS)
- C-scripted command handling: 100 % of 4 (PASS)
