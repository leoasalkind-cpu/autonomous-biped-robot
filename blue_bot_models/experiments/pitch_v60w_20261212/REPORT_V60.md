# V60.7-V60.9 forward pitch (min 6 / 8 / 10, max 13) on the v19_sess_w6000k walk, 12-12 (simulation only)

Parent: w6000k checkpoint_6000k (the walk of v19_sess_w6000k; V13 clearance reward + its V19 straight terms + gait bands vs its own gait). Cost per gait cycle after the first 2 s: scale x (5.0 e + 5.0 e^2 + 2.0 e^3), e = degrees of the cycle-mean ESTIMATED pitch (sim + 3.2, as the Pi reads it) outside [min, 13]; scale 1 for v50_8, 130 for v41.2 (its reward per cycle is that much larger). Shared: hard 13 deg total-tilt stop + barrier from 11.5, gait bands vs each parent's own gait, KL anchor to each parent at fixed weight 0.01, 50 % simulated rug / 50 % friction 4-10, 1.839 kg; each family keeps its own reward (v41.2: its straightness stack at wd 5). Longitudinal stability (12-12): excess pitch rate (> 45 deg/s, 0.1 s low-passed), forward acceleration (> 2.5 m/s^2), speed overshoot (> 1.15 x running cycle speed) and cycle-to-cycle speed / pitch changes (> 0.025 m/s / 2 deg, x1.5 on reversal) charged per tick / cycle x family scale. Natural selection every 30 min (score = V50 score - 10.0 x deg outside the band - surge / pitch-rate excess).

Started 2026-12-12 16:41:44; training deadline 18:41.

| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |
|---|---|---|---|---|---|---|---|
| v60_7_pitch_6_13 | 6-13 | g0_2025k | 5.0 / 4.3 | 0.30 | 0.54 | 1.40 | 0.59 |
| v60_8_pitch_8_13 | 8-13 | g0_1000k | 5.8 / 5.5 | 0.10 | 0.56 | 1.53 | 0.80 |
| v60_9_pitch_10_13 | 10-13 | g1_1454k | 5.8 / 5.5 | 0.00 | 0.53 | 1.49 | 0.92 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |
|---|---|---|---|---|---|---|---|---|
| v60_7_pitch_6_13 | 1 | g0_400k | 0.40M | 38.3 / 31.2 | 6.6 / 5.7 | 0.54 / 0.56 | 0.27 / 0.25 | promote |
| v60_7_pitch_6_13 | 2 | g0_1000k | 1.00M | 24.2 / 19.5 | 7.0 / 7.0 | 0.48 / 0.46 | 0.35 / 0.38 | promote |
| v60_7_pitch_6_13 | 3 | g0_1400k | 1.40M | 39.3 / 43.0 | 6.3 / 6.3 | 0.62 / 0.62 | 0.29 / 0.25 | keep |
| v60_7_pitch_6_13 | 4 | g0_2025k | 2.03M | 32.0 / 28.0 | 6.4 / 6.4 | 0.54 / 0.52 | 0.33 / 0.31 | promote |
| v60_8_pitch_8_13 | 1 | g0_400k | 0.40M | 22.4 / 19.7 | 6.5 / 5.7 | 0.48 / 0.56 | 0.31 / 0.25 | promote |
| v60_8_pitch_8_13 | 2 | g0_1000k | 1.00M | 18.2 / 11.2 | 7.0 / 6.8 | 0.48 / 0.48 | 0.35 / 0.38 | promote |
| v60_8_pitch_8_13 | 3 | g0_1400k | 1.40M | 28.8 / 29.6 | 6.3 / 6.1 | 0.60 / 0.62 | 0.27 / 0.25 | keep |
| v60_8_pitch_8_13 | 4 | g0_2021k | 2.02M | 18.7 / 21.9 | 6.7 / 6.3 | 0.50 / 0.54 | 0.35 / 0.29 | keep |
| v60_9_pitch_10_13 | 1 | g0_400k | 0.40M | -5.4 / 3.2 | 6.5 / 5.7 | 0.44 / 0.56 | 0.42 / 0.25 | rollback |
| v60_9_pitch_10_13 | 2 | g1_400k | 0.40M | -8.3 / -11.3 | 6.7 / 5.6 | 0.44 / 0.46 | 0.40 / 0.33 | promote |
| v60_9_pitch_10_13 | 3 | g1_800k | 0.80M | 3.3 / 4.0 | 6.5 / 6.2 | 0.54 / 0.56 | 0.33 / 0.29 | keep |
| v60_9_pitch_10_13 | 4 | g1_1454k | 1.45M | 9.7 / 7.9 | 7.2 / 6.5 | 0.52 / 0.54 | 0.38 / 0.31 | promote |

## FINAL held-out evaluation (new seeds 62500000+)

| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |
|---|---|---|---|---|---|---|---|---|---|---|
| parent w6000k checkpoint_6000k | parent w6000k checkpoint_6000k | - | 4.4 | - | 38.2 | 0.49 | 0.29 | 0.59 / 2.05 / 6.8 | 0.41 / 1.53 | 11.9 |
| v60_7_pitch_6_13 | g0_2025k | 6-13 | 5.4 | 0.52 | 37.5 | 0.55 | 0.24 | 0.66 / 2.18 / 7.3 | 0.47 / 1.57 | 10.6 |
| v60_8_pitch_8_13 | g0_1000k | 8-13 | 5.0 | 0.19 | 27.4 | 0.55 | 0.27 | 0.66 / 2.26 / 7.5 | 0.47 / 1.64 | 10.3 |
| v60_9_pitch_10_13 | g1_1454k | 10-13 | 5.9 | 0.16 | 11.0 | 0.50 | 0.31 | 0.62 / 2.17 / 7.2 | 0.31 / 1.47 | 10.2 |

### By surface (good share / walking pitch deg / walks above 13 deg)

| model | fric8|nominal | parquet|nominal | rug|nominal | rug|weakR |
|---|---|---|---|---|
| parent w6000k checkpoint_6000k | 0.59 / 5.7 / 0.28 | 0.38 / 7.7 / 0.47 | 0.59 / 4.4 / 0.25 | 0.41 / 5.8 / 0.16 |
| v60_7_pitch_6_13 | 0.62 / 6.7 / 0.25 | 0.47 / 8.0 / 0.44 | 0.66 / 5.4 / 0.16 | 0.47 / 7.1 / 0.12 |
| v60_8_pitch_8_13 | 0.69 / 6.3 / 0.25 | 0.41 / 8.0 / 0.50 | 0.66 / 5.0 / 0.19 | 0.47 / 7.0 / 0.12 |
| v60_9_pitch_10_13 | 0.72 / 7.1 / 0.22 | 0.34 / 8.7 / 0.56 | 0.62 / 5.9 / 0.22 | 0.31 / 7.9 / 0.25 |

## Arm history

- v60_7_pitch_6_13: status final, best g0_2025k; events: 16:41:44 start g0 from parent w6000k checkpoint_6000k
- v60_8_pitch_8_13: status final, best g0_1000k; events: 16:41:44 start g0 from parent w6000k checkpoint_6000k
- v60_9_pitch_10_13: status final, best g1_1454k; events: 16:41:44 start g0 from parent w6000k checkpoint_6000k; 17:17:42 stop (rollback after round 1); 17:17:42 start g1 from parent w6000k checkpoint_6000k
