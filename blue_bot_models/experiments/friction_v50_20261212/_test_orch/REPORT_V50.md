# V50 friction strength: overnight 12-12 (simulation only)

Parent v13_CL_clearance_3500k (zip sha256 c218db63c7f0). Arms train on one friction level each (mu 0.45 + 0.205 i, torsion 0.005 + 0.0055 i). Gait lock: KL anchor to the parent (budget 1 deg RMS joint command, weight never below 1, doubles above 1.5 deg) + per-cycle step / toe lift / torso height bands vs the parent's parquet gait. Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every hour (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 00:44:00; selection 2026-12-12 00:55:03; deadline 10:00.

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | decision |
|---|---|---|---|---|---|---|---|---|
| v50_4_friction_steangth | 1 | g0_24k | 0.02M | -0.6 | -0.6 | 0.29 / 0.29 | 0.71 / 0.71 | rollback |
| v50_4_friction_steangth | 2 | g1_40k | 0.04M | 10.7 | 9.3 | 0.29 / 0.29 | 0.71 / 0.71 | promote |
| v50_4_friction_steangth | 5 | g2_87k | 0.09M | 93.8 | 93.5 | 0.86 / 0.86 | 0.14 / 0.14 | promote |
| v50_6_friction_steangth | 1 | g0_24k | 0.02M | -9.4 | -9.4 | 0.29 / 0.29 | 0.71 / 0.71 | rollback |
| v50_6_friction_steangth | 2 | g1_40k | 0.04M | 7.9 | 8.8 | 0.29 / 0.29 | 0.71 / 0.71 | keep |
| v50_8_friction_steangth | 1 | g0_24k | 0.02M | -28.9 | -28.9 | 0.14 / 0.14 | 0.71 / 0.71 | rollback |
| v50_8_friction_steangth | 2 | g1_40k | 0.04M | 31.5 | 30.3 | 0.43 / 0.43 | 0.57 / 0.57 | promote |
| v50_8_friction_steangth | 5 | g2_87k | 0.09M | 91.2 | 91.4 | 0.86 / 0.86 | 0.14 / 0.14 | keep |
| v50_10_friction_steangth | 1 | g0_24k | 0.02M | -9.5 | -9.5 | 0.43 / 0.43 | 0.57 / 0.57 | rollback |
| v50_10_friction_steangth | 2 | g1_40k | 0.04M | 12.8 | 11.5 | 0.29 / 0.29 | 0.57 / 0.57 | promote |

## Selection (5 h): common set friction 4/6/8/10 + parquet + rug

| model | score | good | tilt>13 | dist m | drift cm/m | completed |
|---|---|---|---|---|---|---|
| v50_4_friction_steangth | 24.8 | 0.50 | 0.33 | 2.13 | 14.9 | 0.83 |
| v50_8_friction_steangth | 24.6 | 0.50 | 0.33 | 2.13 | 15.0 | 0.83 |
| v50_6_friction_steangth | 24.5 | 0.50 | 0.33 | 2.13 | 15.1 | 0.83 |
| parent | 24.5 | 0.50 | 0.33 | 2.13 | 15.1 | 0.83 |
| v50_10_friction_steangth | 24.4 | 0.50 | 0.33 | 2.13 | 15.1 | 0.83 |

Winners: v50_4_friction_steangth, v50_8_friction_steangth

## FINAL held-out evaluation (seeds 52000000+, 32 per surface)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v50_8_friction_steangth | g1_40k | -32.4 | 0.00 | 1.00 | 2.46 | 3.5 | 0.75 | 7.3 | 20.7 |
| parent | parent | -32.8 | 0.00 | 1.00 | 2.47 | 3.8 | 0.75 | 7.4 | 20.6 |
| v50_6_friction_steangth | g0_24k | -32.8 | 0.00 | 1.00 | 2.47 | 3.8 | 0.75 | 7.4 | 20.6 |
| v50_10_friction_steangth | g1_40k | -33.1 | 0.00 | 1.00 | 2.46 | 3.9 | 0.75 | 7.4 | 20.7 |
| v50_4_friction_steangth | g2_87k | -33.1 | 0.00 | 1.00 | 2.48 | 3.9 | 0.75 | 7.4 | 20.7 |

### Good walks by surface

| model | fric4 | fric6 | fric8 | fric10 | parquet | rug |
|---|---|---|---|---|---|---|
| parent | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v50_10_friction_steangth | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v50_4_friction_steangth | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v50_6_friction_steangth | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v50_8_friction_steangth | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |

(good share, in brackets the share of walks above 13 deg tilt)

## Arm history

- v50_4_friction_steangth: status final, final/best g2_87k; events: 00:44:00 start g0 from parent; 00:49:38 stop (rollback after round 1); 00:49:38 start g1 from g0_24k; 00:55:05 stop (selection: winner, restart with 10 envs); 01:00:10 start g2 from g1_40k
- v50_6_friction_steangth: status final, final/best g0_24k; events: 00:44:00 start g0 from parent; 00:49:40 stop (rollback after round 1); 00:49:40 start g1 from g0_24k; 00:55:07 stop (selection: not selected (final = its best checkpoint))
- v50_8_friction_steangth: status final, final/best g1_40k; events: 00:44:00 start g0 from parent; 00:49:42 stop (rollback after round 1); 00:49:42 start g1 from g0_24k; 01:00:08 stop (selection: winner, restart with 10 envs); 01:00:10 start g2 from g1_40k
- v50_10_friction_steangth: status final, final/best g1_40k; events: 00:44:00 start g0 from parent; 00:49:46 stop (rollback after round 1); 00:49:46 start g1 from g0_24k; 01:00:10 stop (selection: not selected (final = its best checkpoint))
