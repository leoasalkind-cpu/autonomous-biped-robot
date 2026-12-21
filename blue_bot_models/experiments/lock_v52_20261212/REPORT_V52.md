# V52 lock strength + V41.2 straightness penalty, 12-12 (simulation only)

Each arm = its V51 checkpoint (fork) + the v41.2 straightness penalty (footprint line, feet / torso distance from the line 1.5 d + 0.2 / 0.1 d^2, hip roll, foot / torso direction, stop charge, launch limits, twist; auto-tuned weight wd 0.5 -> max 5) and weak hip-roll robots (left x0.7-1, right x0.35-1). Rounds and the final also walk the weak-right robot. Friction level drawn per walk from 4 / 6 / 8 / 10. The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 30 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 12:41:19; training deadline 22:02.

| arm | lock share | anchor beta | gait-band k | started from | moved from original (deg) | wd now | footprint line deg (training) |
|---|---|---|---|---|---|---|---|
| v52_lock_1in10 | 1/10 | 0.1 | 0.3 | start (v51_lock_1in10 g0_789k) | 0.24 | 5.00 | 7.2 |
| v52_lock_1in30 | 1/30 | 0.03333 | 0.1 | start (v51_lock_1in30 g0_789k) | 0.37 | 5.00 | 7.4 |
| v52_lock_1in100 | 1/100 | 0.01 | 0.03 | start (v51_lock_1in100 g0_786k) | 0.78 | 5.00 | 6.8 |
| v52_lock_off | off | 0 | 0 | start (v51_lock_off g0_788k) | 1.07 | 5.00 | 5.7 |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v52_lock_1in10 | 1 | g0_800k | 0.80M | 27.4 | 27.6 | 0.42 / 0.45 | 0.49 / 0.49 | 0.21 | keep |
| v52_lock_1in10 | 2 | g0_1400k | 1.40M | 35.4 | 33.4 | 0.53 / 0.51 | 0.38 / 0.40 | 0.23 | promote |
| v52_lock_1in10 | 3 | g1_2000k | 2.00M | 34.6 | 33.0 | 0.50 / 0.50 | 0.44 / 0.45 | 0.24 | promote |
| v52_lock_1in10 | 4 | g1_2972k | 2.97M | 29.9 | 29.5 | 0.47 / 0.49 | 0.44 / 0.45 | 0.24 | promote |
| v52_lock_1in30 | 1 | g0_800k | 0.80M | 34.7 | 28.5 | 0.47 / 0.45 | 0.47 / 0.49 | 0.31 | promote |
| v52_lock_1in30 | 2 | g0_1400k | 1.40M | 34.9 | 37.3 | 0.50 / 0.50 | 0.41 / 0.38 | 0.36 | keep |
| v52_lock_1in30 | 3 | g1_2000k | 2.00M | 36.0 | 41.1 | 0.51 / 0.54 | 0.42 / 0.39 | 0.42 | rollback |
| v52_lock_1in30 | 4 | g2_1602k | 1.60M | 28.4 | 35.8 | 0.46 / 0.51 | 0.44 / 0.40 | 0.37 | rollback |
| v52_lock_1in100 | 1 | g0_800k | 0.80M | 35.7 | 34.1 | 0.50 / 0.50 | 0.45 / 0.44 | 0.48 | promote |
| v52_lock_1in100 | 2 | g0_1400k | 1.40M | 41.7 | 36.7 | 0.55 / 0.51 | 0.36 / 0.35 | 0.58 | promote |
| v52_lock_1in100 | 3 | g1_2000k | 2.00M | 35.9 | 40.2 | 0.53 / 0.53 | 0.45 / 0.40 | 0.59 | keep |
| v52_lock_1in100 | 4 | g1_2940k | 2.94M | 24.3 | 37.7 | 0.44 / 0.54 | 0.54 / 0.41 | 0.78 | rollback |
| v52_lock_off | 1 | g0_800k | 0.80M | 33.9 | 27.9 | 0.47 / 0.46 | 0.45 / 0.45 | 0.70 | promote |
| v52_lock_off | 2 | g0_1400k | 1.40M | 46.6 | 39.9 | 0.56 / 0.53 | 0.30 / 0.33 | 0.86 | promote |
| v52_lock_off | 3 | g1_2000k | 2.00M | 44.2 | 56.3 | 0.57 / 0.65 | 0.39 / 0.31 | 1.12 | rollback |
| v52_lock_off | 4 | g2_2187k | 2.19M | 43.7 | 38.2 | 0.56 / 0.54 | 0.40 / 0.42 | 1.07 | promote |

## FINAL held-out evaluation (new seeds 54500000+, 32 per surface, 6 surfaces)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v52_lock_off | g2_2187k | 32.7 | 0.49 | 0.44 | 2.42 | 9.3 | 0.91 | 7.7 | 17.4 |
| v52_lock_1in30 | g0_800k | 31.1 | 0.49 | 0.41 | 2.28 | 10.1 | 0.89 | 7.0 | 16.6 |
| v52_lock_1in100 | g0_1400k | 27.9 | 0.48 | 0.43 | 2.24 | 10.4 | 0.90 | 7.1 | 16.4 |
| v52_lock_1in10 | g1_2972k | 26.4 | 0.47 | 0.45 | 2.26 | 10.3 | 0.89 | 7.0 | 16.5 |
| v50_6 g1_19200k (V51 start) | v50_6_friction_steangth g1_19200k | 25.4 | 0.46 | 0.43 | 2.21 | 10.7 | 0.88 | 6.9 | 16.3 |
| original v13_CL_clearance_3500k | v13_CL_clearance_3500k | 24.5 | 0.45 | 0.43 | 2.21 | 10.6 | 0.87 | 6.8 | 16.1 |
| v41.2 40.8M (straight walker, reference) | v41.2 ln_40800k | 9.3 | 0.25 | 0.70 | 2.76 | 4.2 | 0.82 | 6.0 | 21.5 |

### Good walks by surface and robot

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| original v13_CL_clearance_3500k | 0.53 (0.34) | 0.44 (0.56) | 0.53 (0.47) | 0.62 (0.34) | 0.31 (0.69) | 0.41 (0.44) | 0.59 (0.34) | 0.19 (0.28) |
| v41.2 40.8M (straight walker, reference) | 0.47 (0.53) | 0.00 (1.00) | 0.09 (0.88) | 0.31 (0.66) | 0.00 (0.97) | 0.19 (0.69) | 0.50 (0.47) | 0.44 (0.41) |
| v50_6 g1_19200k (V51 start) | 0.56 (0.31) | 0.44 (0.56) | 0.53 (0.47) | 0.62 (0.34) | 0.31 (0.69) | 0.41 (0.44) | 0.59 (0.34) | 0.22 (0.28) |
| v52_lock_1in10 | 0.56 (0.34) | 0.41 (0.59) | 0.53 (0.47) | 0.59 (0.41) | 0.31 (0.69) | 0.47 (0.47) | 0.62 (0.34) | 0.25 (0.28) |
| v52_lock_1in100 | 0.59 (0.31) | 0.44 (0.56) | 0.56 (0.44) | 0.62 (0.34) | 0.28 (0.72) | 0.41 (0.47) | 0.66 (0.31) | 0.25 (0.28) |
| v52_lock_1in30 | 0.59 (0.31) | 0.44 (0.56) | 0.56 (0.44) | 0.62 (0.34) | 0.28 (0.69) | 0.47 (0.44) | 0.66 (0.31) | 0.31 (0.22) |
| v52_lock_off | 0.66 (0.28) | 0.34 (0.66) | 0.56 (0.44) | 0.66 (0.34) | 0.34 (0.66) | 0.44 (0.50) | 0.69 (0.31) | 0.25 (0.34) |

(good share, in brackets the share of walks above 13 deg tilt)

### Straightness: sideways drift (cm per m, median of completed walks)

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| original v13_CL_clearance_3500k | 9.7 | 5.5 | 8.4 | 5.9 | 7.6 | 36.1 | 12.9 | 28.7 |
| v41.2 40.8M (straight walker, reference) | 2.9 | 4.5 | 4.1 | 3.7 | 5.6 | 7.5 | 3.2 | 6.7 |
| v50_6 g1_19200k (V51 start) | 9.6 | 5.8 | 8.2 | 5.8 | 8.7 | 35.2 | 12.9 | 29.7 |
| v52_lock_1in10 | 10.0 | 6.1 | 7.9 | 5.3 | 8.3 | 34.3 | 12.0 | 27.4 |
| v52_lock_1in100 | 8.3 | 6.0 | 8.2 | 5.7 | 8.7 | 32.1 | 11.5 | 30.6 |
| v52_lock_1in30 | 8.6 | 5.6 | 8.6 | 5.5 | 8.8 | 35.4 | 12.8 | 29.2 |
| v52_lock_off | 8.7 | 6.1 | 6.3 | 6.3 | 7.5 | 31.2 | 10.8 | 22.7 |

## Arm history

- v52_lock_1in10: status final, best g1_2972k; events: 12:41:19 start g0 from start (v51_lock_1in10 g0_789k); 21:18:40 start g1 from g0_1738k
- v52_lock_1in30: status final, best g0_800k; events: 12:41:19 start g0 from start (v51_lock_1in30 g0_789k); 21:18:40 start g1 from g0_1736k; 21:38:36 stop (rollback after round 3); 21:38:36 start g2 from g0_800k
- v52_lock_1in100: status final, best g0_1400k; events: 12:41:19 start g0 from start (v51_lock_1in100 g0_786k); 21:18:40 start g1 from g0_1722k
- v52_lock_off: status final, best g2_2187k; events: 12:41:19 start g0 from start (v51_lock_off g0_788k); 21:18:40 start g1 from g0_1732k; 21:38:38 stop (rollback after round 3); 21:38:38 start g2 from g0_1400k
