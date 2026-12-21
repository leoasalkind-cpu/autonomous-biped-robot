# V51 lock strength: 2 h, 12-12 (simulation only)

Start v50_6_friction_steangth g1_19200k (the V50 winner, practically the original walk). Friction level drawn per walk from 4 / 6 / 8 / 10. The "don't change your walk" lock is measured against the original v13_CL_clearance_3500k; each arm runs it at a fixed share of last night's strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every 2 min (paired candidate vs best-so-far, rollback if worse by > 5.0 points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.

Started 2026-12-12 11:58:08; training deadline 12:03.

| arm | lock share | anchor beta | gait-band k | moved from original (deg RMS joint command, latest) |
|---|---|---|---|---|
| v51_lock_1in10 | 1/10 | 0.1 | 0.3 | - |
| v51_lock_1in30 | 1/30 | 0.03333 | 0.1 | 0.06 |
| v51_lock_1in100 | 1/100 | 0.01 | 0.03 | 0.06 |
| v51_lock_off | off | 0 | 0 | 0.06 |

## Rounds

| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |
|---|---|---|---|---|---|---|---|---|---|
| v51_lock_1in10 | 1 | g0_24k | 0.02M | 70.8 | 70.8 | 0.67 / 0.67 | 0.00 / 0.00 | - | rollback |
| v51_lock_1in10 | 2 | g1_32k | 0.03M | 53.0 | 27.9 | 0.67 / 0.50 | 0.33 / 0.50 | - | promote |
| v51_lock_1in10 | 3 | g1_73k | 0.07M | -91.9 | -90.3 | 0.00 / 0.00 | 1.00 / 1.00 | - | keep |
| v51_lock_1in30 | 1 | g0_24k | 0.02M | 70.8 | 70.8 | 0.67 / 0.67 | 0.00 / 0.00 | - | promote |
| v51_lock_1in30 | 2 | g0_40k | 0.04M | 27.9 | 27.9 | 0.50 / 0.50 | 0.50 / 0.50 | - | promote |
| v51_lock_1in30 | 3 | g0_82k | 0.08M | -88.9 | -89.8 | 0.00 / 0.00 | 1.00 / 1.00 | 0.06 | promote |
| v51_lock_1in100 | 1 | g0_24k | 0.02M | 70.8 | 70.8 | 0.67 / 0.67 | 0.00 / 0.00 | - | promote |
| v51_lock_1in100 | 2 | g0_40k | 0.04M | 27.9 | 27.9 | 0.50 / 0.50 | 0.50 / 0.50 | - | promote |
| v51_lock_1in100 | 3 | g0_83k | 0.08M | -90.2 | -89.8 | 0.00 / 0.00 | 1.00 / 1.00 | 0.06 | keep |
| v51_lock_off | 1 | g0_24k | 0.02M | 70.8 | 70.8 | 0.67 / 0.67 | 0.00 / 0.00 | - | promote |
| v51_lock_off | 2 | g0_40k | 0.04M | 27.9 | 27.9 | 0.50 / 0.50 | 0.50 / 0.50 | - | promote |
| v51_lock_off | 3 | g0_82k | 0.08M | -90.8 | -89.8 | 0.00 / 0.00 | 1.00 / 1.00 | 0.06 | keep |

## FINAL held-out evaluation (new seeds 53500000+, 1 per surface, 6 surfaces)

| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |
|---|---|---|---|---|---|---|---|---|---|
| v51_lock_1in30 | g0_82k | -26.0 | 0.00 | 1.00 | 2.83 | 2.1 | 1.00 | 6.6 | 22.3 |
| start v50_6 g1_19200k | v50_6_friction_steangth g1_19200k | -26.3 | 0.00 | 1.00 | 2.81 | 2.2 | 1.00 | 6.6 | 22.1 |
| v51_lock_off | g0_40k | -26.3 | 0.00 | 1.00 | 2.81 | 2.2 | 1.00 | 6.6 | 22.1 |
| v51_lock_1in100 | g0_40k | -26.3 | 0.00 | 1.00 | 2.81 | 2.2 | 1.00 | 6.6 | 22.1 |
| v51_lock_1in10 | g1_32k | -26.4 | 0.00 | 1.00 | 2.81 | 2.3 | 1.00 | 6.6 | 22.4 |
| original v13_CL_clearance_3500k | v13_CL_clearance_3500k | -26.5 | 0.00 | 1.00 | 2.81 | 2.3 | 1.00 | 6.5 | 22.1 |

### Good walks by surface

| model | fric4 | fric6 | fric8 | fric10 | parquet | rug |
|---|---|---|---|---|---|---|
| original v13_CL_clearance_3500k | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| start v50_6 g1_19200k | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v51_lock_1in10 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v51_lock_1in100 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v51_lock_1in30 | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| v51_lock_off | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |

(good share, in brackets the share of walks above 13 deg tilt)

## Arm history

- v51_lock_1in10: status final, best g1_32k; events: 11:58:08 start g0 from v50_6_friction_steangth g1_19200k; 12:00:14 stop (rollback after round 1); 12:00:14 start g1 from g0_24k
- v51_lock_1in30: status final, best g0_82k; events: 11:58:08 start g0 from v50_6_friction_steangth g1_19200k
- v51_lock_1in100: status final, best g0_40k; events: 11:58:08 start g0 from v50_6_friction_steangth g1_19200k
- v51_lock_off: status final, best g0_40k; events: 11:58:08 start g0 from v50_6_friction_steangth g1_19200k
