# V13 line-keeping campaign - report (SIMULATION ONLY)

Generated 2026-12-09 22:10. 30 s walks (training and evaluation). Parent v13_cl_str_4000k (frozen, sha256 e5bf6d770b75...). Training: the parent's own V13 env, 1.839 kg (converter position ESTIMATED), 55/15/30 % parquet/medium/rug (ESTIMATES), 2 h per arm in parallel. Line terms in line.py.
Weights: {"pow2": {"w": 0.1000424707032625}, "accum": {"e": 0.5002123535163125, "a": 1.000424707032625, "b": 0.5002123535163125}, "rule": "w = 0.4 x parent progress pay per gait cycle / 25 (steady 5 cm = 40 % of progress pay); e = 5w; a = 2e; b = e", "reward_per_cycle": -9.498594712001317, "progress_per_cycle": 6.252654418953905, "pow2_head": {"w": 0.1000424707032625, "wh": 0.1000424707032625}, "rule_head": "pow2_head: w as pow2; wh = w per deg^2 per cycle on |cycle-mean heading error| capped at 10 deg (5 deg costs the same as 5 cm)", "slope": {"ws": 0.1000424707032625}, "slope_pos": {"w": 0.1000424707032625, "ws": 0.1000424707032625}, "rule_slope": "ws = w = 0.100 per deg^2 per cycle on the 3-cycle travel angle (cap 15 deg): 5 deg costs the same as 5 cm"}

## Training (last logged window of 300 episodes, mixed surfaces)

| arm | steps | completed | cycle drift cm | end abs lat cm | dist m (30 s) |
|---|---|---|---|---|---|
| v13_line30p_slope | 6200000 | 0.75 -> 0.83 | 7.49 -> 9.08 | 14.4 -> 18.3 | 1.55 -> 1.72 |
| v13_line30p_slope_pos | 6300000 | 0.79 -> 0.76 | 8.05 -> 9.05 | 15.8 -> 18.0 | 1.68 -> 1.81 |

## DEV selection (32 walks per checkpoint: 8 seeds x 2 placements x parquet + rug)

| model | completed /32 | path median cm | path p95 cm | slope median deg | time >13 deg est s/walk |
|---|---|---|---|---|---|
| v13_cl_str_4000k | 28 | 8.84 | 38.27 | 9.08 | 0.93 |
| v13_line30p_slope@800k | 30 | 9.88 | 38.51 | 10.98 | 0.60 |
| v13_line30p_slope@1600k | 27 | 10.05 | 37.78 | 8.90 | 0.28 |
| v13_line30p_slope@2400k | 28 | 9.66 | 36.32 | 6.76 | 0.23 |
| v13_line30p_slope@3200k | 28 | 8.66 | 33.88 | 6.46 | 0.22 |
| v13_line30p_slope@4000k | 26 | 9.56 | 37.78 | 7.57 | 0.25 |
| v13_line30p_slope@4800k | 26 | 10.09 | 35.54 | 6.44 | 0.30 |
| v13_line30p_slope@5600k | 26 | 9.37 | 37.33 | 5.95 | 0.25 |
| v13_line30p_slope@final_6258k | 27 | 9.21 | 35.42 | 5.95 | 0.21 |
| v13_line30p_slope_pos@800k | 30 | 10.61 | 39.35 | 9.19 | 0.74 |
| v13_line30p_slope_pos@1600k | 30 | 9.40 | 37.43 | 6.98 | 0.87 |
| v13_line30p_slope_pos@2400k | 29 | 9.82 | 37.90 | 6.68 | 0.90 |
| v13_line30p_slope_pos@3200k | 28 | 9.86 | 38.20 | 6.29 | 0.69 |
| v13_line30p_slope_pos@4000k | 29 | 9.24 | 37.59 | 5.82 | 0.76 |
| v13_line30p_slope_pos@4800k | 28 | 8.27 | 38.72 | 5.53 | 0.62 |
| v13_line30p_slope_pos@5600k | 29 | 7.03 | 34.15 | 5.32 | 0.70 |
| v13_line30p_slope_pos@final_6341k | 27 | 7.23 | 33.49 | 6.13 | 0.54 |

Picks: {"v13_line30p_slope": "v13_line30p_slope@final_6258k", "v13_line30p_slope_pos": "v13_line30p_slope_pos@5600k"}

## HELD comparison (60 walks per surface per model: 30 seeds x 2 placements; every attempt counted)

| model | surface | completed | falls | watchdog (cause) | path median cm | path p95 cm | slope median deg | slope p95 deg | end abs cm (median) | dist 30 s m | speed m/s | time >13 deg est s/walk | walks >13 deg | peak est pitch median deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | parquet | 55/60 | 0 | 5 {"tilt (Pi rule)": 2, "heading": 1, "gyro": 2} | 9.11 | 32.79 | 5.79 | 15.07 | 24.1 | 2.157 | 0.0726 | 1.60 | 20/60 | 12.2 |
| v13_cl_str_4000k | rug | 50/60 | 0 | 10 {"tilt (Pi rule)": 6, "heading": 2, "ended": 2} | 5.12 | 33.66 | 10.15 | 31.90 | 9.8 | 0.876 | 0.0341 | 0.29 | 14/60 | 10.7 |
| v13_line30p_slope@final_6258k | parquet | 54/60 | 0 | 6 {"gyro": 2, "tilt (Pi rule)": 2, "ended": 2} | 9.56 | 32.81 | 7.61 | 11.09 | 25.1 | 2.106 | 0.0712 | 0.40 | 14/60 | 11.3 |
| v13_line30p_slope@final_6258k | rug | 54/60 | 0 | 6 {"tilt (Pi rule)": 4, "heading": 2} | 7.64 | 32.94 | 5.88 | 15.67 | 17.1 | 1.601 | 0.0553 | 0.55 | 12/60 | 9.7 |
| v13_line30p_slope_pos@5600k | parquet | 56/60 | 0 | 4 {"gyro": 2, "heading": 2} | 8.07 | 32.35 | 5.87 | 14.73 | 22.1 | 2.364 | 0.0789 | 1.22 | 18/60 | 12.0 |
| v13_line30p_slope_pos@5600k | rug | 52/60 | 0 | 8 {"tilt (Pi rule)": 5, "heading": 3} | 7.70 | 30.44 | 4.16 | 11.06 | 16.0 | 2.037 | 0.0705 | 1.48 | 14/60 | 11.1 |

## Target (per surface: median path error <= 50 % of baseline, p95 lower, speed >= 95 %, completions >= baseline, slope lower, time above 13 deg (est) <= baseline)

- **v13_line30p_slope@final_6258k**: not met - parquet: median path error <= 50 % of baseline NO, p95 path error lower NO, speed >= 95 % of baseline yes, completions >= baseline NO, path slope median lower NO, time above 13 deg (est) <= baseline yes; rug: median path error <= 50 % of baseline NO, p95 path error lower yes, speed >= 95 % of baseline yes, completions >= baseline yes, path slope median lower yes, time above 13 deg (est) <= baseline NO
- **v13_line30p_slope_pos@5600k**: not met - parquet: median path error <= 50 % of baseline NO, p95 path error lower yes, speed >= 95 % of baseline yes, completions >= baseline yes, path slope median lower NO, time above 13 deg (est) <= baseline yes; rug: median path error <= 50 % of baseline NO, p95 path error lower yes, speed >= 95 % of baseline yes, completions >= baseline yes, path slope median lower yes, time above 13 deg (est) <= baseline NO

Best candidate: none passes the full target

Checkpoint files: runs/<arm>/checkpoints/ln_<k>k.zip (+ _vecnormalize.pkl); final in runs/<arm>/final/. Simulation only: no Pi export, no deployment.
