# V126 wrap-up tables (trained governor lead, self pace, standing start, 12 s)

## A. V125 (random floor mu 0.5-1.2)

| Checkpoint | Lead | Healthy full | Weak hip full | End speed (median) | Distance | Drift | Falls < 2 s | Stops (healthy) |
|---|---|---|---|---|---|---|---|---|
| `v125_stable_34000k` | 0.03 | 273/400 (68 %) | 103/200 (52 %) | 0.391 | 4.21 m | 3.0 cm/m | 63 | broke 68, pi_tilt 59 |
| `v125_run60_34000k` | 0.1 | 245/400 (61 %) | 94/200 (47 %) | 0.455 | 4.88 m | 3.3 cm/m | 40 | broke 107, pi_tilt 48 |
| `v124c_16000k` | 0.06 | 237/400 (59 %) | 94/200 (47 %) | 0.445 | 4.69 m | 3.2 cm/m | 66 | broke 90, pi_tilt 73 |
| `v125_stable_final_48752k` | 0.03 | 58/96 (60 %) | 30/48 (62 %) | 0.439 | 4.54 m | 4.1 cm/m | 10 | broke 25, pi_tilt 13 |
| `v125_run60_final_47723k` | 0.1 | 54/96 (56 %) | 20/48 (42 %) | 0.504 | 5.24 m | 3.4 cm/m | 11 | broke 25, pi_tilt 17 |

## C. Healthy servos: full 12 s runs out of 96 by floor friction (median end speed, m/s sim)

Same 96 seeds in every column: True.

| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Sum (of 384) | Worst |
|---|---|---|---|---|---|---|
| `v126_fric1p5_final_19285k` | 51, 0.49 | 80, 0.51 | 58, 0.51 | 20, 0.40 | 209 | 20 |
| `v126_fric1_final_19837k` | 67, 0.47 | 73, 0.49 | 48, 0.47 | 14, 0.35 | 202 | 14 |
| `v126_fric1_8000k` | 79, 0.46 | 78, 0.48 | 60, 0.49 | 19, 0.44 | 236 | 19 |
| `v126_fric2_8000k` | 45, 0.47 | 75, 0.50 | 79, 0.50 | 38, 0.44 | 237 | 38 |
| `v126_fric2_final_18945k` | 20, 0.48 | 60, 0.51 | 67, 0.50 | 27, 0.47 | 174 | 20 |
| `v126_fric2p5_10000k` | 34, 0.46 | 67, 0.49 | 82, 0.47 | 76, 0.41 | 259 | 34 |
| `v126_fric2p5_final_18141k` | 12, 0.50 | 40, 0.51 | 73, 0.49 | 66, 0.45 | 191 | 12 |
| `v125_stable_34000k` | 64, 0.40 | 61, 0.44 | 53, 0.41 | 22, 0.36 | 200 | 22 |
| `v125_stable_final_48752k` | 68, 0.44 | 77, 0.43 | 58, 0.42 | 22, 0.36 | 225 | 22 |
| `v125_run60_final_47723k` | 57, 0.50 | 67, 0.52 | 53, 0.50 | 17, 0.47 | 194 | 17 |
| `v126_fric2p5_8000k` | 36, 0.39 | 65, 0.38 | 84, 0.38 | 83, 0.35 | 268 | 36 |

## D. Weak right hip servo: full 12 s runs out of 48 by floor friction (median end speed)

| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Sum (of 192) |
|---|---|---|---|---|---|
| `v126_fric1p5_final_19285k` | 26, 0.49 | 39, 0.51 | 30, 0.51 | 9, 0.42 | 104 |
| `v126_fric1_final_19837k` | 33, 0.46 | 34, 0.48 | 22, 0.48 | 5, 0.40 | 94 |
| `v126_fric1_8000k` | 34, 0.45 | 35, 0.49 | 26, 0.47 | 11, 0.40 | 106 |
| `v126_fric2_8000k` | 19, 0.45 | 35, 0.48 | 40, 0.48 | 19, 0.42 | 113 |
| `v126_fric2_final_18945k` | 12, 0.41 | 26, 0.47 | 33, 0.47 | 16, 0.44 | 87 |
| `v126_fric2p5_10000k` | 16, 0.46 | 32, 0.47 | 38, 0.47 | 35, 0.42 | 121 |
| `v126_fric2p5_final_18141k` | 4, 0.45 | 19, 0.51 | 36, 0.49 | 33, 0.42 | 92 |
| `v125_stable_34000k` | 28, 0.39 | 31, 0.40 | 22, 0.48 | 13, 0.35 | 94 |
| `v125_stable_final_48752k` | 33, 0.43 | 38, 0.43 | 23, 0.42 | 10, 0.36 | 104 |
| `v125_run60_final_47723k` | 21, 0.49 | 26, 0.52 | 16, 0.49 | 4, 0.46 | 67 |

## E. Healthy: how the failures end, by floor friction (broke = body collapse or impact over 3 bw; pi_tilt = the Pi tilt rule; falls in the first 2 s)

| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 |
|---|---|---|---|---|
| `v126_fric1p5_final_19285k` | broke 34, pi_tilt 11; <2 s 12 | broke 7, pi_tilt 9; <2 s 5 | broke 15, pi_tilt 23; <2 s 8 | broke 11, pi_tilt 65; <2 s 23 |
| `v126_fric1_final_19837k` | broke 21, pi_tilt 8; <2 s 10 | broke 17, pi_tilt 6; <2 s 4 | broke 26, pi_tilt 22; <2 s 14 | broke 20, pi_tilt 62; <2 s 33 |
| `v126_fric1_8000k` | broke 12, pi_tilt 5; <2 s 6 | broke 7, pi_tilt 11; <2 s 8 | broke 22, pi_tilt 14; <2 s 10 | broke 18, pi_tilt 59; <2 s 43 |
| `v126_fric2_8000k` | broke 44, pi_tilt 7; <2 s 21 | broke 17, pi_tilt 4; <2 s 11 | broke 9, pi_tilt 8; <2 s 5 | broke 12, pi_tilt 46; <2 s 21 |
| `v126_fric2_final_18945k` | broke 64, pi_tilt 12; <2 s 27 | broke 23, pi_tilt 13; <2 s 10 | broke 11, pi_tilt 18; <2 s 8 | broke 8, pi_tilt 61; <2 s 17 |
| `v126_fric2p5_10000k` | broke 52, pi_tilt 10; <2 s 36 | broke 21, pi_tilt 8; <2 s 15 | broke 6, pi_tilt 8; <2 s 6 | broke 4, pi_tilt 16; <2 s 8 |
| `v126_fric2p5_final_18141k` | broke 68, pi_tilt 16; <2 s 55 | broke 32, pi_tilt 24; <2 s 23 | broke 9, pi_tilt 14; <2 s 7 | broke 7, pi_tilt 23; <2 s 6 |
| `v125_stable_34000k` | broke 13, pi_tilt 19; <2 s 21 | broke 11, pi_tilt 24; <2 s 25 | broke 12, pi_tilt 31; <2 s 31 | broke 9, pi_tilt 65; <2 s 61 |
| `v125_stable_final_48752k` | broke 17, pi_tilt 11; <2 s 10 | broke 8, pi_tilt 11; <2 s 7 | broke 16, pi_tilt 22; <2 s 10 | broke 17, pi_tilt 57; <2 s 44 |
| `v125_run60_final_47723k` | broke 27, pi_tilt 12; <2 s 7 | broke 15, pi_tilt 14; <2 s 5 | broke 17, pi_tilt 26; <2 s 20 | broke 7, pi_tilt 72; <2 s 54 |
| `v126_fric2p5_8000k` | broke 42, pi_tilt 18; <2 s 41 | broke 18, pi_tilt 13; <2 s 17 | broke 4, pi_tilt 8; <2 s 5 | pi_tilt 13; <2 s 4 |

## F. Distance, drift and body motion at the walker's own friction (healthy, n 96)

| Walker | mu | Distance (full runs) | Drift | Pitch rms | Roll rms | Impact max (median) | Airborne share |
|---|---|---|---|---|---|---|---|
| `v126_fric1p5_final_19285k` | 1.5 | 5.19 m | 2.1 cm/m | 5.1° | 6.3° | 2.33 bw | 0.1 % |
| `v126_fric1_final_19837k` | 1.0 | 4.74 m | 4.0 cm/m | 4.5° | 6.2° | 2.53 bw | 0.8 % |
| `v126_fric1_8000k` | 1.0 | 4.66 m | 3.4 cm/m | 5.0° | 6.6° | 2.62 bw | 0.7 % |
| `v126_fric2_8000k` | 2.0 | 5.12 m | 3.7 cm/m | 4.8° | 7.0° | 2.28 bw | 0.1 % |
| `v126_fric2_final_18945k` | 2.0 | 5.23 m | 4.1 cm/m | 5.1° | 6.9° | 2.25 bw | 0.1 % |
| `v126_fric2p5_10000k` | 2.5 | 4.40 m | 6.9 cm/m | 4.2° | 7.7° | 2.23 bw | 0.0 % |
| `v126_fric2p5_final_18141k` | 2.5 | 4.45 m | 4.5 cm/m | 4.2° | 7.9° | 2.26 bw | 0.1 % |
| `v125_stable_34000k` | 1.0 | 4.42 m | 3.2 cm/m | 5.0° | 6.9° | 2.56 bw | 0.5 % |
| `v125_stable_final_48752k` | 1.0 | 4.54 m | 3.4 cm/m | 4.5° | 6.7° | 2.56 bw | 0.6 % |
| `v125_run60_final_47723k` | 1.0 | 5.31 m | 3.1 cm/m | 5.3° | 7.4° | 2.50 bw | 0.7 % |
| `v126_fric2p5_8000k` | 2.5 | 4.00 m | 4.2 cm/m | 4.2° | 7.8° | 2.17 bw | 0.1 % |
