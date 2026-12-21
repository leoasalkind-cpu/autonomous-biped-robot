# V61 left turn: pitch minimum 6 / 8 / 10 deg (max 13), parent V3 turn ckpt_15418k, 12-12 (simulation only)

Env = the V3 turn training env (walk -> 90 deg turn -> K3 finish -> brake -> stand, plan watchdog 20 deg) with LEFT turns only, 1.839 kg, 50 % simulated rug / 25 % friction 4-10 / 25 % V3 grips, hard 13 deg total-tilt stop + barrier. Added (x scale 11): pitch minimum per gait cycle while walking / turning (5.0 e + 5.0 e^2 + 2.0 e^3), V60 stability terms, yaw-rate overshoot, foot drag. KL anchor to the parent at 0.01. Evaluation: fixed left turns with the hybrid stop (as on the Pi). Natural selection every 30 min.

Started 2026-12-12 16:41:44; training deadline 18:41.

| arm | pitch min | best | training: turns ok (all / rug) | cycle pitch | in band | drag mm | moved from parent deg |
|---|---|---|---|---|---|---|---|
| v61_1_pitch_6_13 | 6 | g0_1000k | 0.08 / 0.02 | 4.7 | 0.38 | 182 | 0.28 |
| v61_2_pitch_8_13 | 8 | g0_1600k | 0.10 / 0.04 | 5.3 | 0.12 | 124 | 0.30 |
| v61_3_pitch_10_13 | 10 | g0_1000k | 0.13 / 0.07 | 5.5 | 0.01 | 176 | 0.32 |

## Rounds

| arm | round | candidate | steps | score cand / best | turns ok cand / best | pitch cand / best | decision |
|---|---|---|---|---|---|---|---|
| v61_1_pitch_6_13 | 1 | g0_400k | 0.40M | -54.8 / -54.0 | 0.12 / 0.12 | 4.7 / 4.9 | keep |
| v61_1_pitch_6_13 | 2 | g0_1000k | 1.00M | -70.0 / -76.3 | 0.08 / 0.08 | 2.9 / 2.7 | promote |
| v61_1_pitch_6_13 | 3 | g0_1600k | 1.60M | -75.9 / -73.6 | 0.00 / 0.04 | 3.8 / 3.7 | keep |
| v61_1_pitch_6_13 | 4 | g0_2214k | 2.21M | -50.1 / -39.3 | 0.21 / 0.21 | 2.8 / 3.3 | rollback |
| v61_2_pitch_8_13 | 1 | g0_400k | 0.40M | -66.2 / -67.4 | 0.12 / 0.12 | 5.0 / 4.9 | promote |
| v61_2_pitch_8_13 | 2 | g0_1000k | 1.00M | -81.7 / -94.8 | 0.08 / 0.08 | 3.2 / 2.6 | promote |
| v61_2_pitch_8_13 | 3 | g0_1600k | 1.60M | -68.8 / -83.8 | 0.08 / 0.04 | 4.9 / 4.1 | promote |
| v61_2_pitch_8_13 | 4 | g0_2207k | 2.21M | -64.5 / -48.9 | 0.17 / 0.17 | 3.8 / 3.8 | rollback |
| v61_3_pitch_10_13 | 1 | g0_400k | 0.40M | -88.7 / -85.7 | 0.08 / 0.12 | 5.1 / 4.9 | keep |
| v61_3_pitch_10_13 | 2 | g0_1000k | 1.00M | -111.0 / -111.9 | 0.04 / 0.08 | 3.0 / 2.7 | promote |
| v61_3_pitch_10_13 | 3 | g0_1600k | 1.60M | -109.7 / -106.9 | 0.04 / 0.00 | 3.3 / 4.0 | keep |
| v61_3_pitch_10_13 | 4 | g0_2214k | 2.21M | -90.5 / -69.8 | 0.12 / 0.25 | 3.3 / 3.6 | rollback |

## FINAL held-out evaluation (left 90 deg turns, new seeds 63500000+)

| model | checkpoint | score | turns ok (all) | rug | friction 8 | V3 grips | above / stopped at 13 deg | walking pitch | final heading err deg | yaw rate peak deg/s | drag mm | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent V3 turn ckpt_15418k | parent V3 turn ckpt_15418k | -27.3 | 0.11 | 0.00 | 0.12 | 0.31 | 0.19 | 3.5 | 55.1 | 13 | 132 | {'tilt13': 8, 'tilt': 23, 'heading': 20, 'gyro': 2} |
| v61_1_pitch_6_13 | g0_1000k | -56.9 | 0.11 | 0.00 | 0.12 | 0.31 | 0.16 | 3.3 | 55.7 | 13 | 164 | {'tilt': 21, 'tilt13': 7, 'heading': 21, 'gyro': 1} |
| v61_2_pitch_8_13 | g0_1600k | -68.8 | 0.11 | 0.00 | 0.12 | 0.31 | 0.17 | 3.9 | 57.2 | 14 | 154 | {'tilt13': 9, 'tilt': 21, 'heading': 22, 'gyro': 1} |
| v61_3_pitch_10_13 | g0_1000k | -86.7 | 0.12 | 0.00 | 0.12 | 0.38 | 0.19 | 4.0 | 55.7 | 13 | 163 | {'tilt13': 8, 'tilt': 22, 'heading': 20, 'gyro': 1} |

## Arm history

- v61_1_pitch_6_13: status final, best g0_1000k; events: 16:41:44 start g0 from parent V3 turn ckpt_15418k
- v61_2_pitch_8_13: status final, best g0_1600k; events: 16:41:44 start g0 from parent V3 turn ckpt_15418k
- v61_3_pitch_10_13: status final, best g0_1000k; events: 16:41:44 start g0 from parent V3 turn ckpt_15418k
