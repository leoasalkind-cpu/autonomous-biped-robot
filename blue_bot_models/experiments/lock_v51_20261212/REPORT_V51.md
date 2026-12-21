# V51 lock strength: 2 h, 12-12 (simulation only)

Start v50_6_friction_steangth g1_19200k (the V50 winner, practically the original walk). Friction level drawn per walk from 4 / 6 / 8 / 10. The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 30 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 12:04:18; training deadline 14:04.

| arm | lock share | anchor beta | gait-band k | moved from original (deg RMS joint command, latest) |
|---|---|---|---|---|
| v51_lock_1in10 | 1/10 | 0.1 | 0.3 | 0.19 |
| v51_lock_1in30 | 1/30 | 0.03333 | 0.1 | 0.26 |
| v51_lock_1in100 | 1/100 | 0.01 | 0.03 | 0.41 |
| v51_lock_off | off | 0 | 0 | 0.57 |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v51_lock_1in10 | 1 | g0_600k | 0.60M | 60.8 | 52.9 | 0.69 / 0.64 | 0.22 / 0.28 | 0.19 | promote |
| v51_lock_1in30 | 1 | g0_600k | 0.60M | 59.1 | 52.9 | 0.69 / 0.64 | 0.22 / 0.28 | 0.26 | promote |
| v51_lock_1in100 | 1 | g0_600k | 0.60M | 62.5 | 52.9 | 0.70 / 0.64 | 0.22 / 0.28 | 0.41 | promote |
| v51_lock_off | 1 | g0_600k | 0.60M | 52.2 | 52.9 | 0.64 / 0.64 | 0.20 / 0.28 | 0.57 | keep |

## Arm history

- v51_lock_1in10: status training, best g0_600k; events: 12:04:18 start g0 from v50_6_friction_steangth g1_19200k
- v51_lock_1in30: status training, best g0_600k; events: 12:04:18 start g0 from v50_6_friction_steangth g1_19200k
- v51_lock_1in100: status training, best g0_600k; events: 12:04:18 start g0 from v50_6_friction_steangth g1_19200k
- v51_lock_off: status training, best v50_6_friction_steangth g1_19200k; events: 12:04:18 start g0 from v50_6_friction_steangth g1_19200k
