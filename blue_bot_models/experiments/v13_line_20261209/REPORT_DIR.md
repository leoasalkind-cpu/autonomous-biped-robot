# V13 direction-cost run - 1 h check (SIMULATION ONLY)

Generated 2026-12-09 23:29. DEV starts, 32 walks per model (8 seeds x 2 placements x parquet + rug), 30 s walks. Start = the pick each arm started from.

## v13_dir_s6258 (from ln_final_6258k)

Weight updates (auto-tuned): 302k 0.150->0.225 (slope 7.2), 502k 0.225->0.337 (slope 7.6), 702k 0.337->0.506 (slope 7.0), 902k 0.506->0.759 (slope 7.0), 1102k 0.759->1.139 (slope 6.8), 1302k 1.139->1.500 (slope 7.7), 1502k 1.500->1.500 (slope 6.3), 1702k 1.500->1.500 (slope 5.7), 1902k 1.500->1.500 (slope 5.3), 2102k 1.500->1.500 (slope 5.7), 2302k 1.500->1.500 (slope 6.6), 2502k 1.500->1.500 (slope 5.3), 2702k 1.500->1.500 (slope 5.8)

| model | surface | completed | watchdog | slope median deg | slope p95 | path median cm | path p95 cm | speed m/s | >13 deg s/walk | walks >13 | heading at end deg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_dir_s6258:start | parquet | 14/16 | 2 {"tilt (Pi rule)": 2} | 5.71 | 14.07 | 9.70 | 35.39 | 0.0682 | 0.39 | 3 | 4.6 |
| v13_dir_s6258:start | rug | 13/16 | 3 {"tilt (Pi rule)": 2, "target jump > 0.12 rad": 1} | 5.95 | 14.61 | 8.56 | 35.42 | 0.0517 | 0.03 | 2 | 3.1 |
| v13_dir_s6258@800k | parquet | 14/16 | 2 {"heading": 2} | 7.64 | 13.52 | 11.46 | 35.63 | 0.0696 | 0.31 | 2 | 5.6 |
| v13_dir_s6258@800k | rug | 14/16 | 2 {"tilt (Pi rule)": 2} | 4.97 | 15.48 | 8.18 | 34.11 | 0.0515 | 0.01 | 2 | 3.0 |
| v13_dir_s6258@1600k | parquet | 13/16 | 3 {"tilt (Pi rule)": 1, "heading": 1, "ended": 1} | 8.52 | 16.06 | 9.69 | 37.90 | 0.0681 | 0.36 | 4 | 5.2 |
| v13_dir_s6258@1600k | rug | 13/16 | 3 {"tilt (Pi rule)": 3} | 6.68 | 18.69 | 7.81 | 36.25 | 0.0490 | 0.03 | 2 | 3.7 |
| v13_dir_s6258@2400k | parquet | 15/16 | 1 {"tilt (Pi rule)": 1} | 9.52 | 21.96 | 11.47 | 37.30 | 0.0675 | 0.54 | 4 | 4.9 |
| v13_dir_s6258@2400k | rug | 12/16 | 4 {"tilt (Pi rule)": 4} | 5.19 | 17.44 | 7.20 | 37.14 | 0.0521 | 0.09 | 2 | 2.5 |
| v13_dir_s6258@final_2770k | parquet | 14/16 | 2 {"tilt (Pi rule)": 1, "heading": 1} | 8.53 | 11.15 | 10.90 | 34.91 | 0.0716 | 0.66 | 4 | 4.6 |
| v13_dir_s6258@final_2770k | rug | 13/16 | 3 {"tilt (Pi rule)": 3} | 4.33 | 15.70 | 6.53 | 36.77 | 0.0566 | 0.07 | 2 | 3.7 |

## v13_dir_sp5600 (from ln_5600k)

Weight updates (auto-tuned): 302k 0.150->0.225 (slope 5.3), 502k 0.225->0.337 (slope 5.9), 702k 0.337->0.506 (slope 6.0), 902k 0.506->0.759 (slope 5.4), 1102k 0.759->1.139 (slope 4.7), 1302k 1.139->1.500 (slope 5.3), 1502k 1.500->1.500 (slope 5.8), 1702k 1.500->1.200 (slope 5.9), 1902k 1.200->0.960 (slope 5.7), 2102k 0.960->1.440 (slope 5.7), 2302k 1.440->1.152 (slope 5.0), 2502k 1.152->1.500 (slope 5.9), 2702k 1.500->1.500 (slope 5.8)

| model | surface | completed | watchdog | slope median deg | slope p95 | path median cm | path p95 cm | speed m/s | >13 deg s/walk | walks >13 | heading at end deg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_dir_sp5600:start | parquet | 15/16 | 1 {"heading": 1} | 7.56 | 14.64 | 10.00 | 40.63 | 0.0731 | 0.97 | 4 | 5.4 |
| v13_dir_sp5600:start | rug | 14/16 | 2 {"tilt (Pi rule)": 2} | 3.94 | 9.60 | 4.62 | 28.70 | 0.0662 | 0.42 | 2 | 4.2 |
| v13_dir_sp5600@800k | parquet | 14/16 | 2 {"ended": 2} | 6.61 | 13.75 | 9.68 | 40.57 | 0.0754 | 0.95 | 4 | 5.5 |
| v13_dir_sp5600@800k | rug | 14/16 | 2 {"tilt (Pi rule)": 2} | 4.73 | 11.76 | 7.64 | 32.10 | 0.0643 | 0.29 | 2 | 4.5 |
| v13_dir_sp5600@1600k | parquet | 12/16 | 4 {"heading": 3, "gyro": 1} | 6.56 | 13.18 | 8.30 | 33.78 | 0.0774 | 0.84 | 5 | 5.3 |
| v13_dir_sp5600@1600k | rug | 14/16 | 2 {"tilt (Pi rule)": 2} | 4.54 | 11.68 | 6.45 | 34.05 | 0.0646 | 0.24 | 2 | 3.8 |
| v13_dir_sp5600@2400k | parquet | 14/16 | 2 {"gyro": 1, "ended": 1} | 7.42 | 12.44 | 9.06 | 37.25 | 0.0762 | 1.06 | 6 | 4.8 |
| v13_dir_sp5600@2400k | rug | 12/16 | 4 {"tilt (Pi rule)": 4} | 3.90 | 9.49 | 4.51 | 30.16 | 0.0680 | 0.32 | 2 | 3.4 |
| v13_dir_sp5600@final_2814k | parquet | 12/16 | 4 {"heading": 2, "gyro": 2} | 7.94 | 16.13 | 8.07 | 36.90 | 0.0774 | 0.77 | 5 | 4.5 |
| v13_dir_sp5600@final_2814k | rug | 10/16 | 6 {"tilt (Pi rule)": 6} | 4.24 | 9.71 | 5.38 | 31.53 | 0.0692 | 0.17 | 2 | 4.6 |

