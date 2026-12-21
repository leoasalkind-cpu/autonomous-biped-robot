# V50 friction strength: overnight 12-12 (simulation only)

Parent v13_CL_clearance_3500k (zip sha256 c218db63c7f0). Arms train on one friction level each (mu 0.45 + 0.205 i, torsion 0.005 + 0.0055 i). Gait lock: KL anchor to the parent (budget 1 deg RMS joint command, weight never below 1, doubles above 1.5 deg) + per-cycle step / toe lift / torso height bands vs the parent's parquet gait. Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every hour (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 00:41:27; selection 2026-12-12 05:50:12; deadline 10:00.

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | decision |
|---|---|---|---|---|---|---|---|---|
| v50_4_friction_steangth | 1 | g0_1600k | 1.60M | 19.8 | 18.5 | 0.41 / 0.41 | 0.55 / 0.56 | promote |
| v50_4_friction_steangth | 2 | g0_3600k | 3.60M | 22.0 | 24.5 | 0.39 / 0.41 | 0.56 / 0.56 | keep |
| v50_4_friction_steangth | 3 | g0_5400k | 5.40M | 14.4 | 14.3 | 0.39 / 0.39 | 0.59 / 0.59 | promote |
| v50_4_friction_steangth | 4 | g0_7200k | 7.20M | 35.0 | 36.8 | 0.50 / 0.52 | 0.44 / 0.44 | keep |
| v50_4_friction_steangth | 5 | g0_9000k | 9.00M | 29.0 | 31.5 | 0.47 / 0.48 | 0.48 / 0.48 | keep |
| v50_6_friction_steangth | 1 | g0_1600k | 1.60M | 26.5 | 25.0 | 0.47 / 0.45 | 0.52 / 0.52 | promote |
| v50_6_friction_steangth | 2 | g0_3400k | 3.40M | 31.8 | 32.2 | 0.47 / 0.47 | 0.50 / 0.48 | keep |
| v50_6_friction_steangth | 3 | g0_5400k | 5.40M | 23.8 | 22.1 | 0.45 / 0.44 | 0.53 / 0.55 | promote |
| v50_6_friction_steangth | 4 | g0_7200k | 7.20M | 48.9 | 51.1 | 0.58 / 0.61 | 0.36 / 0.36 | keep |
| v50_6_friction_steangth | 5 | g0_9000k | 9.00M | 39.2 | 36.7 | 0.55 / 0.53 | 0.42 / 0.42 | promote |
| v50_6_friction_steangth | 6 | g1_12000k | 12.00M | 41.9 | 40.5 | 0.58 / 0.56 | 0.38 / 0.38 | promote |
| v50_6_friction_steangth | 7 | g1_15600k | 15.60M | 38.9 | 38.3 | 0.55 / 0.53 | 0.42 / 0.42 | promote |
| v50_6_friction_steangth | 8 | g1_19200k | 19.20M | 47.7 | 45.3 | 0.59 / 0.56 | 0.38 / 0.39 | promote |
| v50_6_friction_steangth | 9 | g1_23912k | 23.91M | 53.6 | 55.2 | 0.62 / 0.64 | 0.28 / 0.28 | keep |
| v50_8_friction_steangth | 1 | g0_1600k | 1.60M | 21.7 | 21.9 | 0.42 / 0.42 | 0.53 / 0.53 | keep |
| v50_8_friction_steangth | 2 | g0_3600k | 3.60M | 41.3 | 37.6 | 0.53 / 0.50 | 0.42 / 0.42 | promote |
| v50_8_friction_steangth | 3 | g0_5400k | 5.40M | 32.1 | 34.1 | 0.52 / 0.53 | 0.47 / 0.45 | keep |
| v50_8_friction_steangth | 4 | g0_7200k | 7.20M | 41.7 | 34.7 | 0.53 / 0.47 | 0.42 / 0.42 | promote |
| v50_8_friction_steangth | 5 | g0_9000k | 9.00M | 45.4 | 45.4 | 0.58 / 0.58 | 0.38 / 0.38 | keep |
| v50_10_friction_steangth | 1 | g0_1600k | 1.60M | 19.2 | 22.7 | 0.42 / 0.45 | 0.52 / 0.50 | keep |
| v50_10_friction_steangth | 2 | g0_3400k | 3.40M | 37.5 | 34.6 | 0.48 / 0.47 | 0.38 / 0.38 | promote |
| v50_10_friction_steangth | 3 | g0_5400k | 5.40M | 24.1 | 23.4 | 0.47 / 0.47 | 0.45 / 0.45 | promote |
| v50_10_friction_steangth | 4 | g0_7200k | 7.20M | 34.9 | 38.3 | 0.52 / 0.53 | 0.42 / 0.39 | keep |
| v50_10_friction_steangth | 5 | g0_9000k | 9.00M | 36.0 | 36.1 | 0.53 / 0.53 | 0.41 / 0.41 | keep |
| v50_10_friction_steangth | 6 | g1_8400k | 8.40M | 24.0 | 28.0 | 0.48 / 0.52 | 0.33 / 0.31 | keep |
| v50_10_friction_steangth | 7 | g1_11800k | 11.80M | 19.7 | 22.1 | 0.39 / 0.41 | 0.45 / 0.44 | keep |
| v50_10_friction_steangth | 8 | g1_15400k | 15.40M | 53.3 | 56.2 | 0.59 / 0.62 | 0.28 / 0.27 | keep |
| v50_10_friction_steangth | 9 | g1_19998k | 20.00M | 51.1 | 52.6 | 0.61 / 0.62 | 0.25 / 0.25 | keep |

## Selection (5 h): common set friction 4/6/8/10 + parquet + rug

| model | score | good | tilt>13 | dist m | drift cm/m | completed |
|---|---|---|---|---|---|---|
| v50_10_friction_steangth | 50.4 | 0.62 | 0.31 | 2.32 | 9.8 | 0.94 |
| v50_6_friction_steangth | 48.6 | 0.61 | 0.32 | 2.32 | 9.9 | 0.94 |
| v50_8_friction_steangth | 47.4 | 0.60 | 0.33 | 2.32 | 9.8 | 0.94 |
| parent | 47.1 | 0.60 | 0.33 | 2.32 | 9.9 | 0.94 |
| v50_4_friction_steangth | 46.9 | 0.60 | 0.33 | 2.32 | 10.0 | 0.94 |

Winners: v50_10_friction_steangth, v50_6_friction_steangth

## FINAL held-out evaluation (seeds 52000000+, 32 per surface)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v50_8_friction_steangth | g0_7200k | 45.4 | 0.58 | 0.34 | 2.27 | 9.4 | 0.90 | 8.0 | 17.9 |
| v50_10_friction_steangth | g0_5400k | 45.1 | 0.58 | 0.33 | 2.26 | 9.6 | 0.89 | 8.0 | 17.9 |
| v50_6_friction_steangth | g1_19200k | 45.0 | 0.58 | 0.33 | 2.25 | 9.6 | 0.89 | 8.0 | 18.0 |
| parent | parent | 43.7 | 0.58 | 0.34 | 2.23 | 9.7 | 0.88 | 7.9 | 17.9 |
| v50_4_friction_steangth | g0_5400k | 43.7 | 0.57 | 0.33 | 2.22 | 9.6 | 0.88 | 8.0 | 17.8 |

### Good walks by surface

| model | fric4 | fric6 | fric8 | fric10 | parquet | rug |
|---|---|---|---|---|---|---|
| parent | 0.56 (0.38) | 0.62 (0.31) | 0.62 (0.28) | 0.56 (0.31) | 0.53 (0.44) | 0.56 (0.31) |
| v50_10_friction_steangth | 0.56 (0.38) | 0.66 (0.31) | 0.62 (0.28) | 0.56 (0.31) | 0.53 (0.44) | 0.56 (0.28) |
| v50_4_friction_steangth | 0.53 (0.41) | 0.62 (0.31) | 0.62 (0.28) | 0.56 (0.28) | 0.53 (0.44) | 0.56 (0.28) |
| v50_6_friction_steangth | 0.56 (0.38) | 0.62 (0.31) | 0.66 (0.28) | 0.56 (0.31) | 0.53 (0.44) | 0.56 (0.28) |
| v50_8_friction_steangth | 0.53 (0.41) | 0.62 (0.34) | 0.69 (0.28) | 0.56 (0.28) | 0.53 (0.44) | 0.56 (0.28) |

(good share, in brackets the share of walks above 13 deg tilt)

## Arm history

- v50_4_friction_steangth: status final, final/best g0_5400k; events: 05:50:16 stop (selection: not selected (final = its best checkpoint))
- v50_6_friction_steangth: status final, final/best g1_19200k; events: 05:50:18 stop (selection: winner, restart with 10 envs); 05:50:22 start g1 from g0_9000k
- v50_8_friction_steangth: status final, final/best g0_7200k; events: 05:50:20 stop (selection: not selected (final = its best checkpoint))
- v50_10_friction_steangth: status final, final/best g0_5400k; events: 05:50:22 stop (selection: winner, restart with 10 envs); 05:50:22 start g1 from g0_5400k
