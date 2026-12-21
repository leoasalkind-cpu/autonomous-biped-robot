# V52 lock strength + V41.2 straightness penalty, 12-12 (simulation only)

Each arm = its V51 checkpoint (fork) + the v41.2 straightness penalty (footprint line, feet / torso distance from the line 1.5 d + 0.2 / 0.1 d^2, hip roll, foot / torso direction, stop charge, launch limits, twist; auto-tuned weight wd 0.5 -> max 5) and weak hip-roll robots (left x0.7-1, right x0.35-1). Rounds and the final also walk the weak-right robot. Friction level drawn per walk from 4 / 6 / 8 / 10. The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 2 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 12:28:27; training deadline 12:33.

| arm | lock share | anchor beta | gait-band k | started from | moved from original (deg) | wd now | footprint line deg (training) |
|---|---|---|---|---|---|---|---|
| v52_lock_1in10 | 1/10 | 0.1 | 0.3 | start (v51_lock_1in10 g0_400k) | - | 0.50 | - |
| v52_lock_1in30 | 1/30 | 0.03333 | 0.1 | start (v51_lock_1in30 g0_400k) | - | 0.50 | - |
| v52_lock_1in100 | 1/100 | 0.01 | 0.03 | start (v51_lock_1in100 g0_400k) | - | 0.50 | - |
| v52_lock_off | off | 0 | 0 | start (v51_lock_off g0_400k) | - | 0.50 | - |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v52_lock_1in10 | 1 | g0_8k | 0.01M | 41.3 | 41.3 | 0.43 / 0.43 | 0.43 / 0.43 | - | rollback |
| v52_lock_1in10 | 3 | g1_15k | 0.02M | 94.0 | 94.0 | 0.86 / 0.86 | 0.14 / 0.14 | - | promote |
| v52_lock_1in30 | 1 | g0_8k | 0.01M | 56.0 | 56.0 | 0.57 / 0.57 | 0.43 / 0.43 | - | promote |
| v52_lock_1in30 | 3 | g0_29k | 0.03M | 116.0 | 116.0 | 1.00 / 1.00 | 0.00 / 0.00 | - | promote |
| v52_lock_1in100 | 1 | g0_8k | 0.01M | 56.5 | 56.5 | 0.57 / 0.57 | 0.43 / 0.43 | - | promote |
| v52_lock_1in100 | 3 | g0_29k | 0.03M | 116.7 | 116.7 | 1.00 / 1.00 | 0.00 / 0.00 | - | promote |
| v52_lock_off | 1 | g0_8k | 0.01M | 55.8 | 55.8 | 0.57 / 0.57 | 0.43 / 0.43 | - | promote |
| v52_lock_off | 3 | g0_29k | 0.03M | 115.4 | 115.4 | 1.00 / 1.00 | 0.00 / 0.00 | - | promote |

## FINAL held-out evaluation (new seeds 54500000+, 1 per surface, 6 surfaces)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v50_6 g1_19200k (V51 start) | v50_6_friction_steangth g1_19200k | -30.7 | 0.00 | 1.00 | 2.39 | 2.3 | 1.00 | 5.9 | 16.5 |
| v52_lock_1in10 | g1_15k | -31.0 | 0.00 | 1.00 | 2.35 | 2.3 | 1.00 | 5.8 | 16.2 |
| original v13_CL_clearance_3500k | v13_CL_clearance_3500k | -31.1 | 0.00 | 1.00 | 2.38 | 2.5 | 1.00 | 5.9 | 16.5 |
| v52_lock_1in30 | g0_29k | -31.2 | 0.00 | 1.00 | 2.39 | 2.6 | 1.00 | 5.9 | 16.5 |
| v41.2 40.8M (straight walker, reference) | v41.2 ln_40800k | -31.3 | 0.00 | 1.00 | 2.27 | 2.0 | 0.75 | 4.1 | 17.1 |
| v52_lock_off | g0_29k | -33.0 | 0.00 | 1.00 | 2.31 | 3.1 | 1.00 | 6.0 | 16.3 |
| v52_lock_1in100 | g0_29k | -33.6 | 0.00 | 1.00 | 2.15 | 2.6 | 0.88 | 5.5 | 15.0 |

### Good walks by surface and robot

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| original v13_CL_clearance_3500k | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v41.2 40.8M (straight walker, reference) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v50_6 g1_19200k (V51 start) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v52_lock_1in10 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v52_lock_1in100 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v52_lock_1in30 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v52_lock_off | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |

(good share, in brackets the share of walks above 13 deg tilt)

### Straightness: sideways drift (cm per m, median of completed walks)

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| original v13_CL_clearance_3500k | 1.4 | 2.6 | 1.9 | 2.3 | 0.5 | 7.2 | 3.3 | 33.1 |
| v41.2 40.8M (straight walker, reference) | 30.0 | 4.6 | 1.9 | 0.6 | 2.1 | 8.1 | 1.7 | 30.0 |
| v50_6 g1_19200k (V51 start) | 1.3 | 2.6 | 1.9 | 2.0 | 0.6 | 7.6 | 3.3 | 32.9 |
| v52_lock_1in10 | 1.5 | 2.3 | 1.6 | 2.2 | 0.1 | 6.8 | 3.5 | 35.4 |
| v52_lock_1in100 | 1.8 | 2.6 | 2.3 | 2.7 | 0.0 | 30.0 | 3.3 | 36.0 |
| v52_lock_1in30 | 1.6 | 2.8 | 1.5 | 2.3 | 0.2 | 7.2 | 3.8 | 32.4 |
| v52_lock_off | 2.2 | 3.0 | 3.0 | 3.1 | 0.7 | 8.9 | 4.2 | 35.8 |

## Arm history

- v52_lock_1in10: status final, best g1_15k; events: 12:28:27 start g0 from start (v51_lock_1in10 g0_400k); 12:31:45 stop (rollback after round 1); 12:31:45 start g1 from start (v51_lock_1in10 g0_400k)
- v52_lock_1in30: status final, best g0_29k; events: 12:28:27 start g0 from start (v51_lock_1in30 g0_400k)
- v52_lock_1in100: status final, best g0_29k; events: 12:28:27 start g0 from start (v51_lock_1in100 g0_400k)
- v52_lock_off: status final, best g0_29k; events: 12:28:27 start g0 from start (v51_lock_off g0_400k)
