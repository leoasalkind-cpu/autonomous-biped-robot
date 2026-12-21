# V60 forward pitch: bands 8-13 / 10-13 deg on v50_8 and v41.2, 12-12 (simulation only)

Parents: v50_8 g0_7200k (= v19_sess_v50_8_friction_steangth_7200k) and v41.2 ln_40800k (= v19_sess_v41p2_40800k). Cost per gait cycle after the first 2 s: scale x (5.0 e + 5.0 e^2 + 2.0 e^3), e = degrees of the cycle-mean ESTIMATED pitch (sim + 3.2, as the Pi reads it) outside [min, 13]; scale 1 for v50_8, 130 for v41.2 (its reward per cycle is that much larger). Shared: hard 13 deg total-tilt stop + barrier from 11.5, gait bands vs each parent's own gait, KL anchor to each parent at fixed weight 0.01, 50 % simulated rug / 50 % friction 4-10, 1.839 kg; each family keeps its own reward (v41.2: its straightness stack at wd 5). Natural selection every 2 min (score = V50 score - 10.0 x deg outside the band).

Started 2026-12-12 14:14:53; training deadline 14:19.

| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |
|---|---|---|---|---|---|---|---|
| v60_2_pitch_8_13 | 8-13 | g1_40k | - / - | - | - | - | - |
| v60_3_pitch_10_13 | 10-13 | g0_70k | 5.6 / 5.1 | 0.01 | 0.62 | 1.25 | 0.06 |
| v60_5_pitch_8_13 | 8-13 | g0_69k | 7.5 / 7.2 | 0.44 | 0.34 | 1.01 | 0.00 |
| v60_6_pitch_10_13 | 10-13 | g0_69k | 8.1 / 8.1 | 0.11 | 0.53 | 1.52 | 0.00 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |
|---|---|---|---|---|---|---|---|---|
| v60_2_pitch_8_13 | 1 | g0_24k | 0.02M | -50.2 / -50.2 | 11.0 / 11.0 | 0.00 / 0.00 | 1.00 / 1.00 | rollback |
| v60_2_pitch_8_13 | 2 | g1_16k | 0.02M | -92.0 / -92.0 | 8.5 / 8.5 | 0.00 / 0.00 | 0.75 / 0.75 | promote |
| v60_2_pitch_8_13 | 3 | g1_40k | 0.04M | 89.2 / 89.2 | 5.9 / 5.9 | 1.00 / 1.00 | 0.00 / 0.00 | promote |
| v60_3_pitch_10_13 | 1 | g0_24k | 0.02M | -52.6 / -52.6 | 11.0 / 11.0 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_3_pitch_10_13 | 2 | g0_40k | 0.04M | -102.0 / -102.0 | 8.5 / 8.5 | 0.00 / 0.00 | 0.75 / 0.75 | promote |
| v60_3_pitch_10_13 | 3 | g0_70k | 0.07M | 70.1 / 69.2 | 6.0 / 5.9 | 1.00 / 1.00 | 0.00 / 0.00 | promote |
| v60_5_pitch_8_13 | 1 | g0_24k | 0.02M | -25.5 / -25.5 | 11.8 / 11.8 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_5_pitch_8_13 | 2 | g0_40k | 0.04M | -32.6 / -32.6 | 10.2 / 10.2 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_5_pitch_8_13 | 3 | g0_69k | 0.07M | 84.3 / 84.1 | 8.4 / 8.4 | 0.75 / 0.75 | 0.25 / 0.25 | promote |
| v60_6_pitch_10_13 | 1 | g0_24k | 0.02M | -25.7 / -25.7 | 11.8 / 11.8 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_6_pitch_10_13 | 2 | g0_40k | 0.04M | -39.1 / -39.1 | 10.2 / 10.2 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_6_pitch_10_13 | 3 | g0_69k | 0.07M | 69.8 / 69.1 | 8.4 / 8.4 | 0.75 / 0.75 | 0.25 / 0.25 | promote |

## FINAL held-out evaluation (new seeds 60500000+)

| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |
|---|---|---|---|---|---|---|---|---|---|---|
| parent v41.2 ln_40800k | parent v41.2 ln_40800k | - | 6.4 | - | 86.1 | 0.75 | 0.25 | 1.00 / 3.41 / 11.4 | 1.00 / 2.21 | 0.0 |
| parent v50_8 g0_7200k | parent v50_8 g0_7200k | - | 6.5 | - | 104.1 | 1.00 | 0.00 | 1.00 / 1.15 / 3.8 | 1.00 / 1.29 | 7.2 |
| v60_2_pitch_8_13 | g1_40k | 8-13 | 6.5 | 0.00 | 84.6 | 1.00 | 0.00 | 1.00 / 1.15 / 3.8 | 1.00 / 1.29 | 7.2 |
| v60_3_pitch_10_13 | g0_70k | 10-13 | 6.6 | 0.00 | 65.4 | 1.00 | 0.00 | 1.00 / 1.17 / 3.9 | 1.00 / 1.28 | 7.0 |
| v60_5_pitch_8_13 | g0_69k | 8-13 | 6.3 | 0.00 | 78.3 | 0.75 | 0.25 | 1.00 / 3.42 / 11.4 | 1.00 / 2.24 | 0.1 |
| v60_6_pitch_10_13 | g0_69k | 10-13 | 6.5 | 0.00 | 61.9 | 0.75 | 0.25 | 1.00 / 3.40 / 11.3 | 1.00 / 2.20 | 0.1 |

### By surface (good share / walking pitch deg / walks above 13 deg)

| model | fric8|nominal | parquet|nominal | rug|nominal | rug|weakR |
|---|---|---|---|---|
| parent v41.2 ln_40800k | 1.00 / 6.2 / 0.00 | 0.00 / 8.3 / 1.00 | 1.00 / 6.4 / 0.00 | 1.00 / 9.1 / 0.00 |
| parent v50_8 g0_7200k | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.5 / 0.00 | 1.00 / 7.3 / 0.00 |
| v60_2_pitch_8_13 | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.5 / 0.00 | 1.00 / 7.3 / 0.00 |
| v60_3_pitch_10_13 | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.6 / 0.00 | 1.00 / 7.4 / 0.00 |
| v60_5_pitch_8_13 | 1.00 / 6.2 / 0.00 | 0.00 / 8.3 / 1.00 | 1.00 / 6.3 / 0.00 | 1.00 / 9.0 / 0.00 |
| v60_6_pitch_10_13 | 1.00 / 6.3 / 0.00 | 0.00 / 8.3 / 1.00 | 1.00 / 6.5 / 0.00 | 1.00 / 9.1 / 0.00 |

## Arm history

- v60_2_pitch_8_13: status final, best g1_40k; events: 14:14:53 start g0 from parent v50_8 g0_7200k; 14:17:02 stop (rollback after round 1); 14:17:02 start g1 from parent v50_8 g0_7200k
- v60_3_pitch_10_13: status final, best g0_70k; events: 14:14:53 start g0 from parent v50_8 g0_7200k
- v60_5_pitch_8_13: status final, best g0_69k; events: 14:14:53 start g0 from parent v41.2 ln_40800k
- v60_6_pitch_10_13: status final, best g0_69k; events: 14:14:53 start g0 from parent v41.2 ln_40800k
