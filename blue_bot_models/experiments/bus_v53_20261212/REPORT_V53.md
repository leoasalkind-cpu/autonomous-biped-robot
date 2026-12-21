# V53 one controller vs two controllers, 12-12 (simulation only)

Both arms start from the best V52 final model (v52_lock_off g2_2187k, lock off) and train with the same rewards (V41.2 straightness stack, weak hip-roll robots, friction 4-10, hard 13 deg stop); only the servo bus differs: v53_one_controller = bus A one controller (8 servos, ~16 Hz each), v53_two_controllers = bus C two controllers (4 + 4 servos, ~31 Hz each). The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 30 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 22:24:01; training deadline 00:24.

| arm | lock share | anchor beta | gait-band k | started from | moved from original (deg) | wd now | footprint line deg (training) |
|---|---|---|---|---|---|---|---|
| v53_one_controller | off | 0 | 0 | start (v52_lock_off g2_2187k) | 2.59 | 4.00 | 4.4 |
| v53_two_controllers | off | 0 | 0 | start (v52_lock_off g2_2187k) | 1.38 | 5.00 | 5.3 |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v53_one_controller | 1 | g0_1600k | 1.60M | 36.1 | 32.7 | 0.51 / 0.53 | 0.34 / 0.36 | 1.70 | promote |
| v53_one_controller | 2 | g0_3200k | 3.20M | 40.0 | 39.0 | 0.53 / 0.53 | 0.45 / 0.47 | 2.16 | promote |
| v53_one_controller | 3 | g0_4600k | 4.60M | 22.4 | 37.4 | 0.39 / 0.47 | 0.49 / 0.42 | 2.73 | rollback |
| v53_one_controller | 4 | g1_4560k | 4.56M | 35.8 | 32.4 | 0.46 / 0.45 | 0.46 / 0.44 | 2.59 | promote |
| v53_two_controllers | 1 | g0_1600k | 1.60M | 30.7 | 35.3 | 0.44 / 0.49 | 0.36 / 0.31 | 1.64 | keep |
| v53_two_controllers | 2 | g0_3200k | 3.20M | 35.4 | 48.8 | 0.46 / 0.60 | 0.51 / 0.39 | 2.30 | rollback |
| v53_two_controllers | 3 | g1_1400k | 1.40M | 31.4 | 42.1 | 0.45 / 0.53 | 0.44 / 0.36 | 1.36 | rollback |
| v53_two_controllers | 4 | g2_1357k | 1.36M | 44.9 | 43.1 | 0.54 / 0.55 | 0.38 / 0.39 | 1.38 | promote |

## FINAL held-out evaluation (new seeds 55500000+, 32 per surface, 6 surfaces)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v53_one_controller | bus C | g1_4560k | 37.8 | 0.47 | 0.40 | 2.41 | 6.5 | 0.83 | 7.8 | 18.8 |
| v53_two_controllers | bus C | g2_1357k | 36.0 | 0.48 | 0.39 | 2.30 | 8.1 | 0.86 | 7.1 | 17.5 |
| v53_one_controller | bus A | g1_4560k | 34.3 | 0.46 | 0.45 | 2.57 | 7.6 | 0.86 | 8.9 | 20.3 |
| V52 parent (v52_lock_off) | bus C | start (v52_lock_off g2_2187k) | 33.5 | 0.50 | 0.37 | 2.19 | 9.9 | 0.87 | 7.0 | 16.4 |
| v53_two_controllers | bus A | g2_1357k | 31.5 | 0.48 | 0.43 | 2.44 | 9.5 | 0.88 | 7.9 | 18.5 |
| V52 parent (v52_lock_off) | bus A | start (v52_lock_off g2_2187k) | 25.5 | 0.46 | 0.44 | 2.29 | 10.5 | 0.88 | 7.7 | 17.3 |

### One vs two controllers (score, all final walks of that model on that bus)

| model | bus A (one controller) | bus C (two controllers) |
|---|---|---|
| v53_one_controller | 34.3 (good 0.46, tilt>13 0.45) | 37.8 (good 0.47, tilt>13 0.40) |
| v53_two_controllers | 31.5 (good 0.48, tilt>13 0.43) | 36.0 (good 0.48, tilt>13 0.39) |
| V52 parent (v52_lock_off) | 25.5 (good 0.46, tilt>13 0.44) | 33.5 (good 0.50, tilt>13 0.37) |

### Good walks by surface and robot

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| V52 parent (v52_lock_off) | bus A | 0.41 (0.41) | 0.41 (0.56) | 0.50 (0.47) | 0.53 (0.44) | 0.41 (0.56) | 0.41 (0.47) | 0.47 (0.41) | 0.53 (0.22) |
| V52 parent (v52_lock_off) | bus C | 0.44 (0.38) | 0.53 (0.41) | 0.56 (0.38) | 0.62 (0.34) | 0.47 (0.47) | 0.47 (0.38) | 0.44 (0.44) | 0.47 (0.19) |
| v53_one_controller | bus A | 0.44 (0.44) | 0.50 (0.50) | 0.50 (0.50) | 0.56 (0.38) | 0.41 (0.56) | 0.34 (0.50) | 0.41 (0.41) | 0.53 (0.28) |
| v53_one_controller | bus C | 0.44 (0.34) | 0.56 (0.41) | 0.56 (0.41) | 0.59 (0.38) | 0.38 (0.53) | 0.31 (0.44) | 0.38 (0.47) | 0.53 (0.25) |
| v53_two_controllers | bus A | 0.41 (0.44) | 0.47 (0.50) | 0.53 (0.47) | 0.56 (0.38) | 0.41 (0.50) | 0.34 (0.53) | 0.47 (0.44) | 0.62 (0.19) |
| v53_two_controllers | bus C | 0.41 (0.38) | 0.56 (0.44) | 0.56 (0.38) | 0.59 (0.38) | 0.34 (0.50) | 0.50 (0.41) | 0.41 (0.44) | 0.50 (0.19) |

(good share, in brackets the share of walks above 13 deg tilt)

### Straightness: sideways drift (cm per m, median of completed walks)

| model | fric10|nominal | fric4|nominal | fric6|nominal | fric8|nominal | parquet|nominal | parquet|weakR | rug|nominal | rug|weakR |
|---|---|---|---|---|---|---|---|---|
| V52 parent (v52_lock_off) | bus A | 8.9 | 8.5 | 7.3 | 9.0 | 10.8 | 29.1 | 11.0 | 22.3 |
| V52 parent (v52_lock_off) | bus C | 6.5 | 7.9 | 7.6 | 8.1 | 9.7 | 36.7 | 8.8 | 18.8 |
| v53_one_controller | bus A | 7.0 | 5.6 | 5.7 | 4.8 | 8.1 | 27.8 | 8.9 | 15.2 |
| v53_one_controller | bus C | 4.8 | 3.7 | 4.0 | 4.7 | 9.1 | 32.2 | 8.0 | 16.9 |
| v53_two_controllers | bus A | 7.5 | 8.1 | 6.7 | 7.5 | 13.5 | 26.1 | 9.1 | 17.8 |
| v53_two_controllers | bus C | 5.2 | 7.5 | 5.3 | 5.6 | 7.4 | 32.4 | 7.0 | 16.7 |

## Arm history

- v53_one_controller: status final, best g1_4560k; events: 22:24:01 start g0 from start (v52_lock_off g2_2187k); 23:57:11 stop (rollback after round 3); 23:57:11 start g1 from g0_3200k
- v53_two_controllers: status final, best g2_1357k; events: 22:24:01 start g0 from start (v52_lock_off g2_2187k); 23:27:22 stop (rollback after round 2); 23:27:22 start g1 from start (v52_lock_off g2_2187k); 23:57:13 stop (rollback after round 3); 23:57:13 start g2 from start (v52_lock_off g2_2187k)
