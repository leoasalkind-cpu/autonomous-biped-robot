# Heading-trim test (SIMULATION ONLY)

Generated 2026-12-10 00:12. green line?" The Pi anchors the heading target to the FIRST yaw reading, so a constant IMU rotation cancels out; the equivalent that does act is an offset on the heading target after anchoring (aim the nose by -theta). In sim: env.command.heading_target += trim right after reset (the policy's heading-error input and the 20 deg heading stop both follow it; the green line stays the start heading, line meter). Pass 1: trim 0 -> each walk's signed travel angle theta (fit of y on x after 2 s, + = left). Pass 2: 'oracle' trim = -theta of the SAME walk; 'calibrated' trim = -theta measured on the OTHER cover placement of the same seed + surface (the same simulated robot build: "measure once, apply"). HELD starts 30200000.., 30 x 2 placements x parquet + rug, 30 s walks, eval_line harness. Writes results/trim_rows.json, REPORT_TRIM.md.

| model | surface | trim | completed | stops | travel angle median deg | p90 | walks within 2 deg | path median cm | path p95 cm | end abs cm | speed m/s | nose angle at end deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | parquet | none | 55/60 | {"tilt (Pi rule)": 2, "heading": 1, "gyro": 2} | 5.79 | 13.02 | 8/56 | 9.11 | 32.79 | 24.1 | 0.0726 | 2.8 |
| v13_cl_str_4000k | parquet | calibrated | 52/56 | {"tilt (Pi rule)": 1, "heading": 3} | 0.52 | 2.60 | 44/53 | 2.42 | 9.73 | 2.8 | 0.0737 | 6.1 |
| v13_cl_str_4000k | parquet | oracle | 52/56 | {"heading": 3, "gyro": 1} | 0.43 | 2.59 | 47/53 | 2.40 | 8.99 | 2.6 | 0.0737 | 5.9 |
| v13_cl_str_4000k | rug | none | 50/60 | {"tilt (Pi rule)": 6, "heading": 2, "ended": 2} | 10.15 | 27.09 | 10/54 | 5.12 | 33.66 | 9.8 | 0.0341 | 5.3 |
| v13_cl_str_4000k | rug | calibrated | 38/54 | {"heading": 16} | 0.70 | 2.62 | 31/42 | 1.18 | 4.73 | 1.3 | 0.0370 | 6.4 |
| v13_cl_str_4000k | rug | oracle | 38/54 | {"heading": 16} | 0.62 | 2.54 | 30/42 | 1.16 | 4.69 | 1.3 | 0.0369 | 6.3 |
| v13_line30p_slope@final_6258k | parquet | none | 54/60 | {"gyro": 2, "tilt (Pi rule)": 2, "ended": 2} | 7.61 | 10.36 | 11/56 | 9.56 | 32.81 | 25.1 | 0.0712 | 4.3 |
| v13_line30p_slope@final_6258k | parquet | calibrated | 52/56 | {"tilt (Pi rule)": 2, "ended": 2} | 0.42 | 2.87 | 45/56 | 2.53 | 8.58 | 3.3 | 0.0726 | 7.6 |
| v13_line30p_slope@final_6258k | parquet | oracle | 54/56 | {"tilt (Pi rule)": 2} | 0.76 | 2.56 | 46/56 | 2.68 | 8.52 | 3.5 | 0.0714 | 7.5 |
| v13_line30p_slope@final_6258k | rug | none | 54/60 | {"tilt (Pi rule)": 4, "heading": 2} | 5.88 | 15.08 | 8/56 | 7.64 | 32.94 | 17.1 | 0.0553 | 5.2 |
| v13_line30p_slope@final_6258k | rug | calibrated | 50/56 | {"heading": 4, "tilt (Pi rule)": 2} | 0.46 | 1.16 | 50/52 | 2.04 | 5.67 | 1.7 | 0.0555 | 5.8 |
| v13_line30p_slope@final_6258k | rug | oracle | 49/56 | {"heading": 4, "tilt (Pi rule)": 2, "ended": 1} | 0.50 | 1.18 | 50/52 | 2.02 | 5.75 | 1.7 | 0.0558 | 5.7 |

## Cross-surface trim (2026-12-10 00:15): trim measured on the other surface, same robot build and placement

| model | surface | trim | completed | stops | travel angle median deg | p90 | walks within 2 deg | path median cm | path p95 cm | end abs cm | speed m/s | nose angle at end deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | parquet | other surface | 37/50 | {"heading": 12, "gyro": 1} | 7.23 | 16.67 | 5/38 | 9.81 | 53.91 | 18.4 | 0.0722 | 4.9 |
| v13_cl_str_4000k | rug | other surface | 43/50 | {"heading": 6, "ended": 1} | 7.52 | 20.03 | 3/47 | 5.10 | 32.22 | 9.0 | 0.0340 | 6.1 |
| v13_line30p_slope@final_6258k | parquet | other surface | 48/52 | {"tilt (Pi rule)": 1, "heading": 2, "ended": 1} | 5.73 | 12.79 | 3/50 | 8.58 | 34.21 | 18.4 | 0.0702 | 7.2 |
| v13_line30p_slope@final_6258k | rug | other surface | 49/52 | {"heading": 2, "tilt (Pi rule)": 1} | 5.90 | 12.65 | 2/52 | 7.05 | 30.20 | 15.8 | 0.0552 | 8.7 |
