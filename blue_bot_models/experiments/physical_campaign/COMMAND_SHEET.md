# Physical campaign command sheet (updated 2026-12-05 20:05)

All commands run in the Pi terminal from `~/bluebot_walk_v13_ism330`.

**Floor runs use the two-Enter workflow:**
1. Start the command with Blue Bot resting still. Wait for "IMU calibrated".
2. Suspend the robot and press Enter 1 to home.
3. Lower it onto the start line and press Enter 2 for the static check and the walk.

**Floor gate:** every floor run is refused unless that walker's own latest rehearsal (same name and bundle hash) passed the gate.

**Protections:** tilt, rotation rate, IMU freshness, servo feedback, voltage, temperature, stall, watchdog and torque-off stay active in every mode.

Earlier walking-campaign sheet (17:05): S1–S4 / C1–C4 below are unchanged.

## Physically tested today
| Model | Pi name | Physical result (logs on the Pi) |
|---|---|---|
| V13 CL straight | `v13_cl_str_4000k` | reference walker (88.9 cm with fingertip assistance) |
| V14 A straight 5000k | `v14_a_str_5000k` | floor 16:57 |
| V16 A_4cm 5000k | `v16_a_4cm_5000k` | floor 17:08: heading safety stop at 7.6 s |
| V16 B_4cm 500k | `v16_b_4cm_500k` | 6 floor runs 18:36–18:39: safety stops (2 rotation-rate, 3 heading, 1 tilt), the longest 14.1 s |
| **V15 clearance stop** | `v15_stop_clr_4000k` | floor 18:47: **stop PASS** (Pi-measured part: standing 1.80 s after the request, held 7.2 s) |
| **V17 hybrid stop (current stop baseline)** | `v17_stop_hres_3500k` | floor 18:53: **stop PASS** (standing 2.78 s after the request, held 6.2 s) |
| V18 high-step L_ref13 (13 mm swing reference) | `v18_lref13_1000k` | 3 floor runs 19:17: safety stops at 1.4–1.8 s (2 heading, 1 rotation rate); effective lift 13.00 mm logged |

## Commands (literal names)
### V17 hybrid stop (current stop baseline)
```
python3 ppo_suspended_test.py --walker v17_stop_hres_3500k --seconds 5 --command 0.025 --stop-at 3
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v17_stop_hres_3500k --enable-motion --floor --floor-speed 0.025 --floor-seconds 15 --hold-for-lowering --cover both --mass-kg 1.76 --stop-at 6
```
### V15 clearance stop
```
python3 ppo_suspended_test.py --walker v15_stop_clr_4000k --seconds 5 --command 0.025 --stop-at 3
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v15_stop_clr_4000k --enable-motion --floor --floor-speed 0.025 --floor-seconds 15 --hold-for-lowering --cover both --mass-kg 1.76 --stop-at 6
```
### V18 high-step (13 mm reference, this bundle only)
```
python3 ppo_suspended_test.py --walker v18_lref13_1000k --seconds 5 --command 0.025
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v18_lref13_1000k --enable-motion --floor --floor-speed 0.025 --floor-seconds 15 --hold-for-lowering --cover both --mass-kg 1.76
```
### V16 A_4cm / V16 B_4cm (reference)
```
python3 ppo_suspended_test.py --walker v16_a_4cm_5000k --seconds 5 --command 0.025
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v16_a_4cm_5000k --enable-motion --floor --floor-speed 0.025 --floor-seconds 15 --hold-for-lowering --cover both --mass-kg 1.76
```
```
python3 ppo_suspended_test.py --walker v16_b_4cm_500k --seconds 5 --command 0.025
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v16_b_4cm_500k --enable-motion --floor --floor-speed 0.025 --floor-seconds 15 --hold-for-lowering --cover both --mass-kg 1.76
```

## V17 turns (status per stage)
| Pi name | Profile | Verified in simulation | Installed on Pi | Rehearsal passed | Physically tested |
|---|---|---|---|---|---|
| `v17_turn_k3_2500k_p50` (recommended) | 7.5°/s (50 %): 90° plan over 12 s | yes: tick-for-tick parity 6/6 episodes; DEV frozen 23/48 left, 11/48 right under the plan watchdog | **pending: Pi offline since ~19:55** | pending | no |
| `v17_turn_k3_2500k` | 15°/s (V17 original): 90° over 6 s | yes: parity 6/6; DEV frozen 5/48 left, 2/48 right (84/96 stopped by the plan watchdog) | pending | pending | no |

The turn commands are added here once the rehearsals pass. Each run: 30 s, 0.025 m/s, turn commanded at 3 s.

## Earlier walking sheet (17:05)
| # | Family | Pi name | Own Pi rehearsal |
|---|---|---|---|
| S1 / S4 | straight | `v13_cl_str_4000k` | PASS |
| S2 | straight | `v14_a_str_5000k` | PASS 16:51:07 |
| S3 | straight | `v16_a_4cm_5000k` | PASS 17:05:55 |
| C1 / C4 | clearance | `v13_cl_clr_3500k` | PASS |
| C2 | clearance | `v14_b_clr_2000k` | PASS 17:16:51 |
| C3 | clearance | `v14_b_clr_13000k` | PASS 17:24:58 |
