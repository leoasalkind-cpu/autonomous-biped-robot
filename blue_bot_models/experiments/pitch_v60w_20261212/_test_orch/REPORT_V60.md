# V60.7-V60.9 forward pitch (min 6 / 8 / 10, max 13) on the v19_sess_w6000k walk, 12-12 (simulation only)

Parent: w6000k checkpoint_6000k (the walk of v19_sess_w6000k; V13 clearance reward + its V19 straight terms + gait bands vs its own gait). Cost per gait cycle after the first 2 s: scale x (5.0 e + 5.0 e^2 + 2.0 e^3), e = degrees of the cycle-mean ESTIMATED pitch (sim + 3.2, as the Pi reads it) outside [min, 13]; scale 1 for v50_8, 130 for v41.2 (its reward per cycle is that much larger). Shared: hard 13 deg total-tilt stop + barrier from 11.5, gait bands vs each parent's own gait, KL anchor to each parent at fixed weight 0.01, 50 % simulated rug / 50 % friction 4-10, 1.839 kg; each family keeps its own reward (v41.2: its straightness stack at wd 5). Longitudinal stability (12-12): excess pitch rate (> 45 deg/s, 0.1 s low-passed), forward acceleration (> 2.5 m/s^2), speed overshoot (> 1.15 x running cycle speed) and cycle-to-cycle speed / pitch changes (> 0.025 m/s / 2 deg, x1.5 on reversal) charged per tick / cycle x family scale. Natural selection every 2 min (score = V50 score - 10.0 x deg outside the band - surge / pitch-rate excess).

Started 2026-12-12 15:03:02; training deadline 15:08.

| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |
|---|---|---|---|---|---|---|---|
| v60_7_pitch_6_13 | 6-13 | g1_13k | - / - | - | - | - | - |
| v60_8_pitch_8_13 | 8-13 | g0_27k | - / - | - | - | - | - |
| v60_9_pitch_10_13 | 10-13 | g0_26k | - / - | - | - | - | - |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |
|---|---|---|---|---|---|---|---|---|
| v60_7_pitch_6_13 | 1 | g0_8k | 0.01M | 42.9 / 42.9 | 6.6 / 6.6 | 0.50 / 0.50 | 0.25 / 0.25 | rollback |
| v60_7_pitch_6_13 | 3 | g1_13k | 0.01M | 68.2 / 68.2 | 7.3 / 7.3 | 0.75 / 0.75 | 0.25 / 0.25 | promote |
| v60_8_pitch_8_13 | 1 | g0_8k | 0.01M | 30.3 / 30.3 | 6.6 / 6.6 | 0.50 / 0.50 | 0.25 / 0.25 | promote |
| v60_8_pitch_8_13 | 2 | g0_16k | 0.02M | 65.8 / 65.8 | 7.4 / 7.4 | 0.75 / 0.75 | 0.25 / 0.25 | promote |
| v60_8_pitch_8_13 | 3 | g0_27k | 0.03M | 63.2 / 63.2 | 7.3 / 7.3 | 0.75 / 0.75 | 0.25 / 0.25 | promote |
| v60_9_pitch_10_13 | 1 | g0_8k | 0.01M | 15.3 / 15.3 | 6.6 / 6.6 | 0.50 / 0.50 | 0.25 / 0.25 | promote |
| v60_9_pitch_10_13 | 2 | g0_16k | 0.02M | 46.6 / 46.6 | 7.4 / 7.4 | 0.75 / 0.75 | 0.25 / 0.25 | promote |
| v60_9_pitch_10_13 | 3 | g0_26k | 0.03M | 47.4 / 47.4 | 7.3 / 7.3 | 0.75 / 0.75 | 0.25 / 0.25 | promote |

## FINAL held-out evaluation (new seeds 62500000+)

| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |
|---|---|---|---|---|---|---|---|---|---|---|
| parent w6000k checkpoint_6000k | parent w6000k checkpoint_6000k | - | 9.7 | - | 7.8 | 0.25 | 0.75 | 0.00 / 1.68 / 5.6 | 1.00 / 2.98 | 30.0 |
| v60_7_pitch_6_13 | g1_13k | 6-13 | 9.7 | 1.00 | 7.8 | 0.25 | 0.75 | 0.00 / 1.68 / 5.6 | 1.00 / 2.98 | 30.0 |
| v60_8_pitch_8_13 | g0_27k | 8-13 | 9.7 | 1.00 | 5.1 | 0.25 | 0.75 | 0.00 / 1.68 / 5.6 | 1.00 / 2.98 | 30.0 |
| v60_9_pitch_10_13 | g0_26k | 10-13 | 9.7 | 0.00 | -1.8 | 0.25 | 0.75 | 0.00 / 1.68 / 5.6 | 1.00 / 2.98 | 30.0 |

### By surface (good share / walking pitch deg / walks above 13 deg)

| model | fric8|nominal | parquet|nominal | rug|nominal | rug|weakR |
|---|---|---|---|---|
| parent w6000k checkpoint_6000k | 0.00 / 9.6 / 1.00 | 0.00 / 10.0 / 1.00 | 0.00 / 9.7 / 1.00 | 1.00 / 6.9 / 0.00 |
| v60_7_pitch_6_13 | 0.00 / 9.6 / 1.00 | 0.00 / 10.0 / 1.00 | 0.00 / 9.7 / 1.00 | 1.00 / 6.9 / 0.00 |
| v60_8_pitch_8_13 | 0.00 / 9.6 / 1.00 | 0.00 / 10.0 / 1.00 | 0.00 / 9.7 / 1.00 | 1.00 / 6.9 / 0.00 |
| v60_9_pitch_10_13 | 0.00 / 9.6 / 1.00 | 0.00 / 10.0 / 1.00 | 0.00 / 9.7 / 1.00 | 1.00 / 6.9 / 0.00 |

## Arm history

- v60_7_pitch_6_13: status final, best g1_13k; events: 15:03:02 start g0 from parent w6000k checkpoint_6000k; 15:05:31 stop (rollback after round 1); 15:05:31 start g1 from parent w6000k checkpoint_6000k
- v60_8_pitch_8_13: status final, best g0_27k; events: 15:03:02 start g0 from parent w6000k checkpoint_6000k
- v60_9_pitch_10_13: status final, best g0_26k; events: 15:03:02 start g0 from parent w6000k checkpoint_6000k
