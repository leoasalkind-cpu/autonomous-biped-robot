# V61 left turn: pitch minimum 6 / 8 / 10 deg (max 13), parent V3 turn ckpt_15418k, 12-12 (simulation only)

Env = the V3 turn training env (walk -> 90 deg turn -> K3 finish -> brake -> stand, plan watchdog 20 deg) with LEFT turns only, 1.839 kg, 50 % simulated rug / 25 % friction 4-10 / 25 % V3 grips, hard 13 deg total-tilt stop + barrier. Added (x scale 11): pitch minimum per gait cycle while walking / turning (5.0 e + 5.0 e^2 + 2.0 e^3), V60 stability terms, yaw-rate overshoot, foot drag. KL anchor to the parent at 0.01. Evaluation: fixed left turns with the hybrid stop (as on the Pi). Natural selection every 2 min.

Started 2026-12-12 15:03:02; training deadline 15:08.

| arm | pitch min | best | training: turns ok (all / rug) | cycle pitch | in band | drag mm | moved from parent deg |
|---|---|---|---|---|---|---|---|
| v61_1_pitch_6_13 | 6 | g1_19k | - / - | - | - | - | - |
| v61_2_pitch_8_13 | 8 | g0_32k | - / - | - | - | - | - |
| v61_3_pitch_10_13 | 10 | g0_32k | - / - | - | - | - | - |

## Rounds

| arm | round | candidate | steps | score cand / best | turns ok cand / best | pitch cand / best | decision |
|---|---|---|---|---|---|---|---|
| v61_1_pitch_6_13 | 1 | g0_8k | 0.01M | -67.1 / -67.1 | 0.00 / 0.00 | 3.2 / 3.2 | rollback |
| v61_1_pitch_6_13 | 3 | g1_19k | 0.02M | -31.2 / -31.2 | 0.33 / 0.33 | 2.5 / 2.5 | promote |
| v61_2_pitch_8_13 | 1 | g0_8k | 0.01M | -87.1 / -87.1 | 0.00 / 0.00 | 3.2 / 3.2 | promote |
| v61_2_pitch_8_13 | 2 | g0_16k | 0.02M | -50.8 / -50.8 | 0.33 / 0.33 | 3.7 / 3.7 | promote |
| v61_2_pitch_8_13 | 3 | g0_32k | 0.03M | -47.2 / -47.2 | 0.33 / 0.33 | 2.5 / 2.5 | promote |
| v61_3_pitch_10_13 | 1 | g0_8k | 0.01M | -107.1 / -107.1 | 0.00 / 0.00 | 3.2 / 3.2 | promote |
| v61_3_pitch_10_13 | 2 | g0_16k | 0.02M | -70.8 / -70.8 | 0.33 / 0.33 | 3.7 / 3.7 | promote |
| v61_3_pitch_10_13 | 3 | g0_32k | 0.03M | -67.2 / -67.2 | 0.33 / 0.33 | 2.5 / 2.5 | promote |

## FINAL held-out evaluation (left 90 deg turns, new seeds 63500000+)

| model | checkpoint | score | turns ok (all) | rug | friction 8 | V3 grips | above / stopped at 13 deg | walking pitch | final heading err deg | yaw rate peak deg/s | drag mm | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent V3 turn ckpt_15418k | parent V3 turn ckpt_15418k | -95.3 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | - | 90.0 | 0 | 31 | {'tilt13': 3} |
| v61_1_pitch_6_13 | g1_19k | -95.3 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | - | 90.0 | 0 | 31 | {'tilt13': 3} |
| v61_2_pitch_8_13 | g0_32k | -95.3 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | - | 90.0 | 0 | 31 | {'tilt13': 3} |
| v61_3_pitch_10_13 | g0_32k | -95.3 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | - | 90.0 | 0 | 31 | {'tilt13': 3} |

## Arm history

- v61_1_pitch_6_13: status final, best g1_19k; events: 15:03:02 start g0 from parent V3 turn ckpt_15418k; 15:05:07 stop (rollback after round 1); 15:05:07 start g1 from parent V3 turn ckpt_15418k
- v61_2_pitch_8_13: status final, best g0_32k; events: 15:03:02 start g0 from parent V3 turn ckpt_15418k
- v61_3_pitch_10_13: status final, best g0_32k; events: 15:03:02 start g0 from parent V3 turn ckpt_15418k
