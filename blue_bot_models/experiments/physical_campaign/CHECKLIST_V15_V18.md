# Physical-test checklist: V15–V18 candidates (updated 2026-12-05 20:05)

Status comes from the Pi deployment and today's Pi logs. Commands are in `COMMAND_SHEET.md`.

| # | Candidate | Pi name | Verified in sim | Installed on Pi | Rehearsal passed | Physically tested |
|---|---|---|---|---|---|---|
| 1 | ✅ V17 stop-and-stand: S_hybrid_res 3500k, 0.8 s handoff (**current stop baseline**) | `v17_stop_hres_3500k` | yes | yes | yes (18:32:48) | **yes**: 18:53, stop PASS (standing 2.78 s after the request, held 6.2 s) |
| 2a | ⬜ V17 left/right turn, half-speed profile (recommended) | `v17_turn_k3_2500k_p50` | yes | pending (Pi offline) | pending | no |
| 2b | ⬜ V17 left/right turn, original profile | `v17_turn_k3_2500k` | yes | pending (Pi offline) | pending | no |
| 3 | ✅ V15 stop-and-stand baseline: v15_v14_clearance 4000k | `v15_stop_clr_4000k` | yes | yes | yes (18:41:47) | **yes**: 18:47, stop PASS (standing 1.80 s after the request, held 7.2 s) |
| 4 | ✅ V18 higher-step pilot: L_ref13 1000k, 13 mm swing reference | `v18_lref13_1000k` | yes | yes (19:11) | yes (19:16:20, 19:25:42) | **yes**: 3 runs at 19:17, safety stops at 1.4–1.8 s |
| 5 | ✅ V16 A_4cm final 5000k | `v16_a_4cm_5000k` | yes | yes | yes | **yes**: 17:08, heading stop at 7.6 s |
| 6 | ✅ V16 B_4cm 500k | `v16_b_4cm_500k` | yes | yes | yes | **yes**: 6 runs at 18:36–18:39, safety stops (longest 14.1 s) |

## Turn watchdog (turn walkers only; approved 2026-12-05)
**Before the turn command:** the existing rule, 20° from the starting yaw.

**From the command:** 20° from the planned heading.
- The plan is anchored once at the command and runs from the start heading to command yaw ± 90°.
- It follows a minimum-jerk profile advanced by the command clock only.
- It does not depend on measured yaw, the controller's lead-limited steering target, or its PI correction.
- After the plan's duration, the reference is the commanded final heading, also while braking and standing.
- The error is the shortest signed angle across ±180°.

**Turn success** is scored separately: ±5° of the final heading for the whole hold, plus the quiet-hold checks.

**Every other walker** (straight, stop-and-stand, V18) keeps the previous expression, bit for bit (tested on yaw traces including ±180°).

**Mac checks** (`tests/test_heading_watchdog.py`, 22/22):
- correct left and right turns cross 20° from the starting yaw and finish, also across ±180°;
- wrong-way rotation, excessive lag (slow and stalled turns), overshoot, a sudden slip and drift while standing all fault;
- the straight-walk regression is identical;
- the launcher's options and refusals work, and the turn run is logged: per-tick phase, planned and measured heading, signed tracking error, stop reason, final hold result.

**Pi yaw sign:** checked on 28 floor logs. When gyro z > +0.3 rad/s (counter-clockwise, left), yaw rose in 2,736 of 2,739 ticks. When gyro z < −0.3 rad/s (clockwise, right), yaw fell in 2,989 of 2,990 ticks.

## What a turn rehearsal exercises, and what needs physical motion
**Rehearsal (robot resting, nothing driven) exercises:**
- the bundle identity;
- the 50 Hz timing gate (reads/tick, overruns, feedback age, bus errors);
- turn command latching at 3 s;
- the plan and steering-target computation;
- the 4 turn inputs and both residual networks running on the Pi CPU;
- the per-tick turn log.

**Needs physical motion:** whether the robot actually rotates and tracks the plan within 20°, the K3 finish and brake, the stop handoff, the ±5° hold, quiet standing, and sole slide.

Because the resting robot never rotates, its plan error grows by design. A 5 s rehearsal ends 2 s after the command, with the plan at about 19° for the original profile and about 3° for the half-speed one (the fault limit is 20°).
