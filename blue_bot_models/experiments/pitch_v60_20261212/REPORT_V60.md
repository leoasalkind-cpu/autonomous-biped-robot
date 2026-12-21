# V60 forward pitch: bands 8-13 / 10-13 deg on v50_8 and v41.2, 12-12 (simulation only)

Parents: v50_8 g0_7200k (= v19_sess_v50_8_friction_steangth_7200k) and v41.2 ln_40800k (= v19_sess_v41p2_40800k). Cost per gait cycle after the first 2 s: scale x (5.0 e + 5.0 e^2 + 2.0 e^3), e = degrees of the cycle-mean ESTIMATED pitch (sim + 3.2, as the Pi reads it) outside [min, 13]; scale 1 for v50_8, 130 for v41.2 (its reward per cycle is that much larger). Shared: hard 13 deg total-tilt stop + barrier from 11.5, gait bands vs each parent's own gait, KL anchor to each parent at fixed weight 0.01, 50 % simulated rug / 50 % friction 4-10, 1.839 kg; each family keeps its own reward (v41.2: its straightness stack at wd 5). Longitudinal stability (12-12): excess pitch rate (> 45 deg/s, 0.1 s low-passed), forward acceleration (> 2.5 m/s^2), speed overshoot (> 1.15 x running cycle speed) and cycle-to-cycle speed / pitch changes (> 0.025 m/s / 2 deg, x1.5 on reversal) charged per tick / cycle x family scale. Natural selection every 30 min (score = V50 score - 10.0 x deg outside the band - surge / pitch-rate excess).

Started 2026-12-12 14:27:32; training deadline 16:27.

| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |
|---|---|---|---|---|---|---|---|
| v60_2_pitch_8_13 | 8-13 | g1_2162k | 6.5 / 6.2 | 0.22 | 0.62 | 1.11 | 0.67 |
| v60_3_pitch_10_13 | 10-13 | g0_3104k | 6.9 / 7.1 | 0.04 | 0.63 | 1.13 | 0.74 |
| v60_5_pitch_8_13 | 8-13 | g0_1400k | 8.0 / 7.7 | 0.52 | 0.57 | 1.38 | 0.37 |
| v60_6_pitch_10_13 | 10-13 | g0_2200k | 8.1 / 7.9 | 0.10 | 0.38 | 0.96 | 0.36 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |
|---|---|---|---|---|---|---|---|---|
| v60_2_pitch_8_13 | 1 | g0_800k | 0.80M | 16.0 / 7.2 | 9.2 / 8.1 | 0.48 / 0.44 | 0.40 / 0.40 | promote |
| v60_2_pitch_8_13 | 2 | g0_1400k | 1.40M | 19.8 / 15.7 | 8.5 / 9.1 | 0.50 / 0.46 | 0.40 / 0.42 | promote |
| v60_2_pitch_8_13 | 3 | g0_2200k | 2.20M | 26.6 / 32.4 | 8.8 / 8.5 | 0.52 / 0.56 | 0.38 / 0.33 | rollback |
| v60_2_pitch_8_13 | 4 | g1_2162k | 2.16M | 39.6 / 38.0 | 8.6 / 8.6 | 0.58 / 0.56 | 0.35 / 0.35 | promote |
| v60_3_pitch_10_13 | 1 | g0_800k | 0.80M | -1.6 / -4.5 | 9.3 / 8.1 | 0.42 / 0.44 | 0.44 / 0.40 | promote |
| v60_3_pitch_10_13 | 2 | g0_1400k | 1.40M | -2.2 / -4.3 | 9.3 / 9.1 | 0.40 / 0.40 | 0.50 / 0.46 | promote |
| v60_3_pitch_10_13 | 3 | g0_2200k | 2.20M | 11.6 / 12.4 | 8.7 / 9.1 | 0.48 / 0.46 | 0.40 / 0.40 | keep |
| v60_3_pitch_10_13 | 4 | g0_3104k | 3.10M | 16.2 / 5.5 | 8.6 / 9.3 | 0.50 / 0.38 | 0.40 / 0.50 | promote |
| v60_5_pitch_8_13 | 1 | g0_600k | 0.60M | 13.7 / 14.6 | 9.3 / 9.7 | 0.31 / 0.31 | 0.60 / 0.65 | keep |
| v60_5_pitch_8_13 | 2 | g0_1400k | 1.40M | 2.2 / 0.3 | 9.6 / 9.6 | 0.27 / 0.25 | 0.67 / 0.69 | promote |
| v60_5_pitch_8_13 | 3 | g0_2200k | 2.20M | 12.2 / 13.5 | 9.4 / 9.5 | 0.31 / 0.31 | 0.58 / 0.56 | keep |
| v60_5_pitch_8_13 | 4 | g0_3009k | 3.01M | 14.8 / 16.6 | 9.5 / 9.9 | 0.33 / 0.31 | 0.54 / 0.56 | keep |
| v60_6_pitch_10_13 | 1 | g0_600k | 0.60M | 7.3 / 7.4 | 9.8 / 9.7 | 0.31 / 0.31 | 0.67 / 0.65 | keep |
| v60_6_pitch_10_13 | 2 | g0_1400k | 1.40M | 7.6 / -7.3 | 9.8 / 9.6 | 0.33 / 0.25 | 0.65 / 0.69 | promote |
| v60_6_pitch_10_13 | 3 | g0_2200k | 2.20M | 2.4 / -3.4 | 9.3 / 9.1 | 0.31 / 0.29 | 0.60 / 0.60 | promote |
| v60_6_pitch_10_13 | 4 | g0_2995k | 3.00M | 7.1 / 7.2 | 9.8 / 9.3 | 0.33 / 0.33 | 0.60 / 0.52 | keep |

## FINAL held-out evaluation (new seeds 60500000+)

| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |
|---|---|---|---|---|---|---|---|---|---|---|
| parent v41.2 ln_40800k | parent v41.2 ln_40800k | - | 9.2 | - | 32.7 | 0.38 | 0.51 | 0.56 / 2.75 / 9.2 | 0.47 / 1.93 | 3.2 |
| parent v50_8 g0_7200k | parent v50_8 g0_7200k | - | 7.9 | - | 35.8 | 0.50 | 0.30 | 0.50 / 1.78 / 5.9 | 0.31 / 0.94 | 12.3 |
| v60_2_pitch_8_13 | g1_2162k | 8-13 | 8.4 | 0.35 | 34.2 | 0.59 | 0.31 | 0.62 / 1.92 / 6.4 | 0.62 / 1.33 | 12.7 |
| v60_3_pitch_10_13 | g0_3104k | 10-13 | 8.5 | 0.19 | 18.3 | 0.55 | 0.29 | 0.56 / 1.81 / 6.0 | 0.47 / 1.02 | 11.8 |
| v60_5_pitch_8_13 | g0_1400k | 8-13 | 9.3 | 0.50 | 28.1 | 0.41 | 0.49 | 0.53 / 2.78 / 9.3 | 0.53 / 1.98 | 3.4 |
| v60_6_pitch_10_13 | g0_2200k | 10-13 | 9.4 | 0.23 | 12.8 | 0.38 | 0.52 | 0.53 / 2.78 / 9.3 | 0.47 / 1.91 | 3.3 |

### By surface (good share / walking pitch deg / walks above 13 deg)

| model | fric8|nominal | parquet|nominal | rug|nominal | rug|weakR |
|---|---|---|---|---|
| parent v41.2 ln_40800k | 0.41 / 10.0 / 0.53 | 0.09 / 10.1 / 0.81 | 0.56 / 9.2 / 0.41 | 0.47 / 8.2 / 0.28 |
| parent v50_8 g0_7200k | 0.66 / 7.5 / 0.31 | 0.53 / 8.2 / 0.44 | 0.50 / 7.9 / 0.34 | 0.31 / 7.1 / 0.12 |
| v60_2_pitch_8_13 | 0.69 / 7.8 / 0.25 | 0.41 / 8.5 / 0.56 | 0.62 / 8.4 / 0.31 | 0.62 / 8.0 / 0.12 |
| v60_3_pitch_10_13 | 0.69 / 8.0 / 0.25 | 0.47 / 8.6 / 0.50 | 0.56 / 8.5 / 0.31 | 0.47 / 8.0 / 0.09 |
| v60_5_pitch_8_13 | 0.38 / 10.1 / 0.53 | 0.19 / 10.2 / 0.75 | 0.53 / 9.3 / 0.41 | 0.53 / 8.0 / 0.28 |
| v60_6_pitch_10_13 | 0.41 / 10.1 / 0.53 | 0.12 / 10.0 / 0.78 | 0.53 / 9.4 / 0.41 | 0.47 / 7.3 / 0.38 |

## Arm history

- v60_2_pitch_8_13: status final, best g1_2162k; events: 14:27:32 start g0 from parent v50_8 g0_7200k; 16:01:33 stop (rollback after round 3); 16:01:33 start g1 from g0_1400k
- v60_3_pitch_10_13: status final, best g0_3104k; events: 14:27:32 start g0 from parent v50_8 g0_7200k
- v60_5_pitch_8_13: status final, best g0_1400k; events: 14:27:32 start g0 from parent v41.2 ln_40800k
- v60_6_pitch_10_13: status final, best g0_2200k; events: 14:27:32 start g0 from parent v41.2 ln_40800k
