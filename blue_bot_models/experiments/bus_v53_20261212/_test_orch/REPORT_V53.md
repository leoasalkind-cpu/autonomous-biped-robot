# V53 one controller vs two controllers, 12-12 (simulation only)

Both arms start from the best V52 final model (v52_lock_1in30 g0_36k, lock 1/30) and train with the same rewards (V41.2 straightness stack, weak hip-roll robots, friction 4-10, hard 13 deg stop); only the servo bus differs: v53_one_controller = bus A one controller (8 servos, ~16 Hz each), v53_two_controllers = bus C two controllers (4 + 4 servos, ~31 Hz each). The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 2 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 12:48:08; training deadline 12:53.

| arm | lock share | anchor beta | gait-band k | started from | moved from original (deg) | wd now | footprint line deg (training) |
|---|---|---|---|---|---|---|---|
| v53_one_controller | 1/30 | 0.03333 | 0.1 | start (_test_orch g0_36k) | - | 0.60 | - |
| v53_two_controllers | 1/30 | 0.03333 | 0.1 | start (_test_orch g0_36k) | - | 0.60 | - |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v53_one_controller | 1 | g0_8k | 0.01M | 62.6 | 62.6 | 0.71 / 0.71 | 0.00 / 0.00 | - | rollback |
| v53_one_controller | 3 | g1_23k | 0.02M | -3.4 | -3.4 | 0.14 / 0.14 | 0.86 / 0.86 | - | keep |
| v53_two_controllers | 1 | g0_8k | 0.01M | 77.7 | 77.7 | 0.71 / 0.71 | 0.00 / 0.00 | - | promote |
| v53_two_controllers | 2 | g0_16k | 0.02M | 53.3 | 53.3 | 0.71 / 0.71 | 0.29 / 0.29 | - | promote |
| v53_two_controllers | 3 | g0_30k | 0.03M | -21.8 | -21.8 | 0.14 / 0.14 | 0.86 / 0.86 | - | promote |

## FINAL held-out evaluation (new seeds 55500000+, 1 per surface, 6 surfaces)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| V52 parent (v52_lock_1in30) | bus C | start (_test_orch g0_36k) | 42.1 | 0.50 | 0.50 | 2.17 | 2.3 | 1.00 | 6.1 | 15.4 |
| v53_one_controller | bus C | g0_8k | 42.1 | 0.50 | 0.50 | 2.17 | 2.3 | 1.00 | 6.1 | 15.4 |
| v53_two_controllers | bus C | g0_30k | 42.1 | 0.50 | 0.50 | 2.17 | 2.3 | 1.00 | 6.1 | 15.4 |
| V52 parent (v52_lock_1in30) | bus A | start (_test_orch g0_36k) | 23.7 | 0.38 | 0.62 | 2.26 | 2.6 | 1.00 | 6.0 | 16.6 |
| v53_one_controller | bus A | g0_8k | 23.7 | 0.38 | 0.62 | 2.26 | 2.6 | 1.00 | 6.0 | 16.6 |
| v53_two_controllers | bus A | g0_30k | 23.7 | 0.38 | 0.62 | 2.26 | 2.6 | 1.00 | 6.0 | 16.6 |

### One vs two controllers (score, all final walks of that model on that bus)

| model | bus A (one controller) | bus C (two controllers) |
|---|---|---|
| v53_one_controller | 23.7 (good 0.38, tilt>13 0.62) | 42.1 (good 0.50, tilt>13 0.50) |
| v53_two_controllers | 23.7 (good 0.38, tilt>13 0.62) | 42.1 (good 0.50, tilt>13 0.50) |
| V52 parent (v52_lock_1in30) | 23.7 (good 0.38, tilt>13 0.62) | 42.1 (good 0.50, tilt>13 0.50) |

### Good walks by surface and robot

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| V52 parent (v52_lock_1in30) | bus A | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |
| V52 parent (v52_lock_1in30) | bus C | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |
| v53_one_controller | bus A | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |
| v53_one_controller | bus C | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |
| v53_two_controllers | bus A | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |
| v53_two_controllers | bus C | 1.00 (0.00) | 0.00 (1.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) | 0.00 (1.00) | 1.00 (0.00) |

(good share, in brackets the share of walks above 13 deg tilt)

### Straightness: sideways drift (cm per m, median of completed walks)

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| V52 parent (v52_lock_1in30) | bus A | 3.0 | 1.8 | 3.5 | 2.1 | 1.3 | 29.0 | 1.2 | 22.7 |
| V52 parent (v52_lock_1in30) | bus C | 0.4 | 0.4 | 2.6 | 0.4 | 4.0 | 33.7 | 2.0 | 31.0 |
| v53_one_controller | bus A | 3.0 | 1.8 | 3.5 | 2.1 | 1.3 | 29.0 | 1.2 | 22.7 |
| v53_one_controller | bus C | 0.4 | 0.4 | 2.6 | 0.4 | 4.0 | 33.7 | 2.0 | 31.0 |
| v53_two_controllers | bus A | 3.0 | 1.8 | 3.5 | 2.1 | 1.3 | 29.0 | 1.2 | 22.7 |
| v53_two_controllers | bus C | 0.4 | 0.4 | 2.6 | 0.4 | 4.0 | 33.7 | 2.0 | 31.0 |

## Arm history

- v53_one_controller: status final, best g0_8k; events: 12:48:08 start g0 from start (_test_orch g0_36k); 12:50:39 stop (rollback after round 1); 12:50:39 start g1 from g0_8k
- v53_two_controllers: status final, best g0_30k; events: 12:48:08 start g0 from start (_test_orch g0_36k)
