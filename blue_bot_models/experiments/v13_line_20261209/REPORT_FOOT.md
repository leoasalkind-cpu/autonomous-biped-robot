# V13 footprint-line run - 1 h check (SIMULATION ONLY)

Generated 2026-12-10 02:44. = v13_line30p_slope final 6258k) and each line.ACTIVE_FOOT arm's 800k checkpoints + final. Robots: nominal, weak RIGHT hip roll (kp x0.45, like the real robot), weak LEFT hip roll (kp x0.45). DEV starts 30100000.. x 8, parquet, v7_cad, 30 s walks, eval_line harness via crab_hiproll_20261210/sim_crab_sweep.walk. Per model x robot: completed, torso travel angle, nose, crab (travel - nose), footprint-line angle (mean of the feet, signed and |.|), sideways at the end, time above 13 deg (est), speed. -> REPORT_FOOT.md

**v13_foot_rand** hw {'L': [0.4, 1.0], 'R': [0.4, 1.0]}; weight updates: 302k 0.15->0.22 (12.5 deg), 502k 0.22->0.34 (12.3 deg), 702k 0.34->0.51 (12.4 deg), 902k 0.51->0.76 (10.2 deg), 1102k 0.76->1.14 (9.6 deg), 1302k 1.14->1.71 (10.4 deg), 1502k 1.71->2.56 (11.3 deg), 1702k 2.56->3.00 (11.3 deg), 1902k 3.00->3.00 (12.1 deg), 2102k 3.00->2.40 (11.1 deg, back off), 2302k 2.40->3.00 (10.1 deg), 2502k 3.00->3.00 (11.0 deg), 2702k 3.00->3.00 (10.7 deg)

**v13_foot_rweak** hw {'L': [0.85, 1.0], 'R': [0.35, 0.6]}; weight updates: 302k 0.15->0.22 (17.7 deg), 502k 0.22->0.34 (17.8 deg), 702k 0.34->0.51 (15.8 deg), 902k 0.51->0.76 (18.5 deg), 1102k 0.76->1.14 (18.6 deg), 1302k 1.14->1.71 (18.2 deg), 1502k 1.71->2.56 (16.4 deg), 1702k 2.56->3.00 (16.8 deg), 1902k 3.00->3.00 (16.2 deg), 2102k 3.00->3.00 (16.3 deg), 2302k 3.00->3.00 (16.5 deg), 2502k 3.00->3.00 (16.9 deg), 2702k 3.00->3.00 (14.9 deg)

| model | robot | completed | travel deg | nose deg | crab deg | footprint line deg | abs footprint line | sideways end cm | >13 deg s/walk | speed m/s |
|---|---|---|---|---|---|---|---|---|---|---|
| start v13_line_tilt_6258k | nominal | 7/8 | +1.3 | -1.2 | +0.1 | +1.3 | 5.4 | +1.9 | 0.38 | 0.0684 |
| start v13_line_tilt_6258k | weak R hip roll x0.45 | 7/8 | -12.3 | -2.4 | -10.5 | -12.4 | 12.4 | -39.5 | 0.48 | 0.0659 |
| start v13_line_tilt_6258k | weak L hip roll x0.45 | 8/8 | +26.1 | +1.6 | +28.3 | +26.2 | 26.2 | +95.9 | 0.34 | 0.0648 |
| v13_foot_rand@800k | nominal | 7/8 | -1.2 | -1.3 | -0.4 | -1.2 | 7.4 | +1.2 | 0.43 | 0.0694 |
| v13_foot_rand@800k | weak R hip roll x0.45 | 6/8 | -13.2 | -2.2 | -11.1 | -13.3 | 13.3 | -33.9 | 0.58 | 0.0682 |
| v13_foot_rand@800k | weak L hip roll x0.45 | 7/8 | +28.0 | +1.4 | +28.7 | +28.6 | 28.6 | +93.5 | 0.37 | 0.0671 |
| v13_foot_rand@1600k | nominal | 8/8 | -0.7 | -0.3 | -0.0 | -0.7 | 8.2 | -4.5 | 0.61 | 0.0702 |
| v13_foot_rand@1600k | weak R hip roll x0.45 | 6/8 | -11.4 | -2.3 | -6.6 | -11.4 | 11.4 | -27.9 | 0.70 | 0.0713 |
| v13_foot_rand@1600k | weak L hip roll x0.45 | 7/8 | +24.9 | +2.6 | +23.7 | +25.0 | 25.0 | +83.3 | 0.57 | 0.0691 |
| v13_foot_rand@2400k | nominal | 7/8 | +1.6 | +0.9 | -1.7 | +1.6 | 6.7 | +2.0 | 0.60 | 0.0751 |
| v13_foot_rand@2400k | weak R hip roll x0.45 | 5/8 | -13.3 | -1.8 | -11.6 | -13.2 | 13.2 | -25.3 | 0.83 | 0.0744 |
| v13_foot_rand@2400k | weak L hip roll x0.45 | 6/8 | +27.4 | +2.7 | +26.3 | +27.5 | 27.5 | +87.0 | 0.71 | 0.0714 |
| v13_foot_rand@final_2843k | nominal | 7/8 | +1.7 | +1.2 | -0.9 | +1.8 | 5.7 | +1.9 | 0.56 | 0.0759 |
| v13_foot_rand@final_2843k | weak R hip roll x0.45 | 5/8 | -12.9 | -3.3 | -9.7 | -12.9 | 12.9 | -42.2 | 0.78 | 0.0756 |
| v13_foot_rand@final_2843k | weak L hip roll x0.45 | 5/8 | +24.4 | +1.3 | +23.0 | +23.1 | 23.1 | +42.4 | 0.63 | 0.0726 |
| v13_foot_rweak@800k | nominal | 8/8 | -0.5 | -1.0 | -0.4 | -0.6 | 8.8 | -2.8 | 0.48 | 0.0654 |
| v13_foot_rweak@800k | weak R hip roll x0.45 | 7/8 | -11.0 | -1.7 | -10.3 | -11.1 | 11.1 | -38.2 | 0.64 | 0.0636 |
| v13_foot_rweak@800k | weak L hip roll x0.45 | 7/8 | +27.4 | +2.2 | +30.0 | +27.5 | 27.5 | +86.7 | 0.29 | 0.0665 |
| v13_foot_rweak@1600k | nominal | 7/8 | +1.2 | -0.9 | -0.3 | +1.3 | 7.6 | +2.1 | 0.34 | 0.0646 |
| v13_foot_rweak@1600k | weak R hip roll x0.45 | 6/8 | -13.0 | -2.4 | -10.5 | -13.0 | 13.0 | -31.1 | 0.40 | 0.0697 |
| v13_foot_rweak@1600k | weak L hip roll x0.45 | 8/8 | +23.9 | +1.2 | +27.7 | +24.0 | 24.0 | +83.3 | 0.29 | 0.0655 |
| v13_foot_rweak@2400k | nominal | 8/8 | -1.2 | -0.9 | -1.3 | -1.2 | 8.9 | -5.3 | 0.31 | 0.0683 |
| v13_foot_rweak@2400k | weak R hip roll x0.45 | 7/8 | -8.2 | -2.0 | -7.6 | -8.2 | 8.2 | -28.9 | 0.33 | 0.0718 |
| v13_foot_rweak@2400k | weak L hip roll x0.45 | 8/8 | +19.4 | +1.2 | +23.3 | +19.4 | 19.4 | +70.2 | 0.26 | 0.0699 |
| v13_foot_rweak@final_2873k | nominal | 7/8 | -0.4 | +0.1 | +0.2 | -0.6 | 8.8 | -2.2 | 0.28 | 0.0726 |
| v13_foot_rweak@final_2873k | weak R hip roll x0.45 | 7/8 | -12.2 | -2.2 | -11.0 | -12.2 | 12.2 | -47.3 | 0.31 | 0.0712 |
| v13_foot_rweak@final_2873k | weak L hip roll x0.45 | 7/8 | +18.7 | +1.8 | +22.6 | +18.7 | 18.7 | +64.0 | 0.28 | 0.0691 |
