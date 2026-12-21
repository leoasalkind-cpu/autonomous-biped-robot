# V60 forward pitch: 6-8 / 8-10 / 10-13 deg, 12-12 (simulation only)

Parent v50_8_friction_steangth g0_7200k (= v19_sess_v50_8_friction_steangth_7200k walk). Only difference between the arms: the forward-pitch band. Cost per gait cycle after the first 2 s: 3.0 e + 1.5 e^2, e = degrees of the cycle-mean ESTIMATED pitch (sim + 3.2, as the Pi reads it) outside the band. Shared: V13 clearance reward, hard 13 deg total-tilt stop + barrier from 11.5, V50 gait bands (k 3), KL anchor to the original walk at fixed weight 0.01, 50 % simulated rug / 50 % friction 4-10, 1.839 kg. Natural selection every 2 min (score = V50 score - 5.0 x deg outside the band).

Started 2026-12-12 14:01:53; training deadline 14:06.

| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |
|---|---|---|---|---|---|---|---|
| v60_1_pitch_6_8 | 6-8 | g1_24k | 6.7 / 6.5 | 0.35 | 0.64 | 1.38 | 0.06 |
| v60_2_pitch_8_10 | 8-10 | g0_108k | 6.4 / 6.6 | 0.19 | 0.54 | 1.08 | 0.19 |
| v60_3_pitch_10_13 | 10-13 | g0_57k | 6.2 / 5.6 | 0.00 | 0.62 | 1.22 | 0.16 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |
|---|---|---|---|---|---|---|---|---|
| v60_1_pitch_6_8 | 1 | g0_32k | 0.03M | -61.5 / -61.5 | 11.0 / 11.0 | 0.00 / 0.00 | 1.00 / 1.00 | rollback |
| v60_1_pitch_6_8 | 2 | g1_24k | 0.02M | -91.6 / -91.6 | 8.5 / 8.5 | 0.00 / 0.00 | 0.75 / 0.75 | promote |
| v60_1_pitch_6_8 | 3 | g1_70k | 0.07M | 107.7 / 108.7 | 5.9 / 5.9 | 1.00 / 1.00 | 0.00 / 0.00 | keep |
| v60_2_pitch_8_10 | 1 | g0_32k | 0.03M | -52.7 / -52.7 | 11.0 / 11.0 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_2_pitch_8_10 | 2 | g0_57k | 0.06M | -89.4 / -89.6 | 8.5 / 8.5 | 0.00 / 0.00 | 0.75 / 0.75 | promote |
| v60_2_pitch_8_10 | 3 | g0_108k | 0.11M | 100.8 / 100.3 | 6.0 / 5.9 | 1.00 / 1.00 | 0.00 / 0.00 | promote |
| v60_3_pitch_10_13 | 1 | g0_32k | 0.03M | -49.5 / -49.5 | 11.0 / 11.0 | 0.00 / 0.00 | 1.00 / 1.00 | promote |
| v60_3_pitch_10_13 | 2 | g0_57k | 0.06M | -93.7 / -94.0 | 8.6 / 8.5 | 0.00 / 0.00 | 0.75 / 0.75 | promote |
| v60_3_pitch_10_13 | 3 | g0_107k | 0.11M | 89.9 / 90.2 | 5.9 / 5.9 | 1.00 / 1.00 | 0.00 / 0.00 | keep |

## FINAL held-out evaluation (new seeds 60500000+)

| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |
|---|---|---|---|---|---|---|---|---|---|---|
| parent v50_8 g0_7200k | parent v50_8 g0_7200k | - | 6.5 | - | 104.1 | 1.00 | 0.00 | 1.00 / 1.15 / 3.8 | 1.00 / 1.29 | 7.2 |
| v60_1_pitch_6_8 | g1_24k | 6-8 | 6.5 | 1.00 | 101.7 | 1.00 | 0.00 | 1.00 / 1.15 / 3.8 | 1.00 / 1.29 | 7.2 |
| v60_2_pitch_8_10 | g0_108k | 8-10 | 6.6 | 0.00 | 96.1 | 1.00 | 0.00 | 1.00 / 1.26 / 4.2 | 1.00 / 1.39 | 6.4 |
| v60_3_pitch_10_13 | g0_57k | 10-13 | 6.5 | 0.00 | 84.2 | 1.00 | 0.00 | 1.00 / 1.16 / 3.9 | 1.00 / 1.30 | 7.4 |

### By surface (good share / walking pitch deg / walks above 13 deg)

| model | fric8|nominal | parquet|nominal | rug|nominal | rug|weakR |
|---|---|---|---|---|
| parent v50_8 g0_7200k | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.5 / 0.00 | 1.00 / 7.3 / 0.00 |
| v60_1_pitch_6_8 | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.5 / 0.00 | 1.00 / 7.3 / 0.00 |
| v60_2_pitch_8_10 | 1.00 / 4.2 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.6 / 0.00 | 1.00 / 7.5 / 0.00 |
| v60_3_pitch_10_13 | 1.00 / 4.1 / 0.00 | 1.00 / 6.3 / 0.00 | 1.00 / 6.5 / 0.00 | 1.00 / 7.4 / 0.00 |

## Arm history

- v60_1_pitch_6_8: status final, best g1_24k; events: 14:01:53 start g0 from parent v50_8 g0_7200k; 14:03:45 stop (rollback after round 1); 14:03:45 start g1 from parent v50_8 g0_7200k
- v60_2_pitch_8_10: status final, best g0_108k; events: 14:01:53 start g0 from parent v50_8 g0_7200k
- v60_3_pitch_10_13: status final, best g0_57k; events: 14:01:53 start g0 from parent v50_8 g0_7200k
