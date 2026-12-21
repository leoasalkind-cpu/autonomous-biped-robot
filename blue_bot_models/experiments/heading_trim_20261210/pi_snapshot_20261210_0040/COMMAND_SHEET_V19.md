# Blue Bot V19 physical campaign: command sheet

Generated 2026-12-06 16:43 by `experiments/physical_campaign/make_sheet_v19.py`. Pi copy: `~/bluebot_walk_v13_ism330/COMMAND_SHEET_V19.md`.

**Terminals.** *Terminal A* = the Pi terminal that runs the launcher (you type Enter 1 / Enter 2 and the command keys here). *Terminal B* = a second Pi terminal, only for agent commands (optional; the keys in Terminal A do the same). *Mac terminal* = only for section 0.

Every Pi command runs in `~/bluebot_walk_v13_ism330`. Open Terminal A (and B) with:
Mac -> Pi (for Terminal A and Terminal B)
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

Terminal A and Terminal B, once
```
cd ~/bluebot_walk_v13_ism330
```

**Floor workflow (unchanged).** Start the powered command with Blue Bot resting still; wait for `IMU calibrated`; suspend Blue Bot and press **Enter 1** (homing while suspended); lower it onto the start line and press **Enter 2** (static check, then walking starts). Every protection is unchanged (tilt, rotation rate, IMU freshness, servo feedback, voltage, temperature, stall, watchdog, torque off); the floor gate refuses a walker whose latest rehearsal (same name and bundle hash) did not pass. **Ctrl+C**, any safety stop, the physical power cutoff and the trial timeout abort exactly as before (TORQUE OFF).

**Command keys (session walkers, Terminal A, single key, NO Enter):** `s` = Stop_and_Stand, `w` = Walk_Forward, `l` = Turn_Left(90), `r` = Turn_Right(90). They are live from the line `LIVE COMMANDS armed` (printed when walking starts: after Enter 2 and the 2 s static check). Do not press them during homing. `s` is accepted while a WALK segment walks; a press in the first 3.0 s of walking waits until 3.0 s. `w`, `l`, `r` are accepted only from the standing hold (after the line `[...] standing at session t = ...`). A turn stops by itself (its `s` is ignored and logged); Ctrl+C aborts anything. The same commands from an agent / Terminal B go through the same handler:

Terminal B: Stop_and_Stand
```
python3 bluebot_command.py Stop_and_Stand
```

Terminal B: Walk_Forward
```
python3 bluebot_command.py Walk_Forward
```

Terminal B: Turn_Left
```
python3 bluebot_command.py Turn_Left
```

Terminal B: Turn_Right
```
python3 bluebot_command.py Turn_Right
```

## Status checklist

| # | Trial | Walker (literal name) | Bundle sha256 | Status | Rehearsal |
|---|---|---|---|---|---|
| 1 | V13 clearance reference walk | `v13_cl_clr_3500k` | `4cb793c650fd` | already physically tested (V13 clearance walk, ~50 cm unassisted) | gate rehearsal PASS 2026-12-06 16:05:11 (ppo_rehearsal_v13_cl_clr_3500k_20261206_160511.json) |
| 2 | V13 clearance + live STOP | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 3 | walk -> STOP -> stand -> restart (one session) | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 4 | slow-finish V3 LEFT 90 from standing | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 5 | slow-finish V3 RIGHT 90 from standing | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 6a | full presentation sequence, LEFT first | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 6b | full presentation sequence, RIGHT first | `v19_sess_v3late` | `9b2047a83c65` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:36:47 (ppo_rehearsal_v19_sess_v3late_20261206_163646.json) |
| 7.1 | optional: the EXISTING turn from rest | `v19_sess_t17p50` | `53bdcc331d8c` | ready to test | gate rehearsal PASS 2026-12-06 16:38:12 (ppo_rehearsal_v19_sess_t17p50_20261206_163811.json) |
| 7.2 | optional: trained turn V4 main ckpt_1049k | `v19_sess_v4m1049k` | `ad4f550e9fa1` | ready to test | gate rehearsal PASS 2026-12-06 16:25:25 (ppo_rehearsal_v19_sess_v4m1049k_20261206_162525.json) |
| 7.3 | optional: trained turn V4 main ckpt_4693k | `v19_sess_v4m4693k` | `4c71f6ae7305` | ready to test | gate rehearsal PASS 2026-12-06 16:39:37 (ppo_rehearsal_v19_sess_v4m4693k_20261206_163937.json) |
| 7.4 | optional: trained turn V4 main final ckpt_7341k | `v19_sess_v4m7341k` | `615881bee70d` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": false, "no stale-feedback fault tic) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:41:02 (ppo_rehearsal_v19_sess_v4m7341k_20261206_164102.json) |
| 7.5 | optional: turn pilot ckpt_1508k | `v19_sess_p1508k` | `a6a0e32f352e` | ready to test | gate rehearsal PASS 2026-12-06 16:29:41 (ppo_rehearsal_v19_sess_p1508k_20261206_162941.json) |
| 7.6 | optional: turn pilot ckpt_6338k | `v19_sess_p6338k` | `3e99af0029f6` | ready to test | gate rehearsal PASS 2026-12-06 16:42:27 (ppo_rehearsal_v19_sess_p6338k_20261206_164227.json) |
| 7.7 | optional: walking child 4.0M | `v19_sess_w4000k` | `4c62c3b99021` | ready to test | gate rehearsal PASS 2026-12-06 16:32:31 (ppo_rehearsal_v19_sess_w4000k_20261206_163231.json) |
| 7.8 | optional: walking child final 6M with the selected turn | `v19_sess_w6000k` | `5193ad0c79ba` | BLOCKED: its latest gate rehearsal FAILED (POWERED-PPO GATE: FAIL {"reads/tick >= 2.5": true, "no stale-feedback fault tick) - rerun its rehearsal command; the floor gate needs a PASS | gate rehearsal FAIL 2026-12-06 16:43:52 (ppo_rehearsal_v19_sess_w6000k_20261206_164352.json) |
| 7.9 | optional: walking pilot 1M with the selected turn | `v19_sess_wp1000k` | `f1541337aa0c` | ready to test | gate rehearsal PASS 2026-12-06 16:35:21 (ppo_rehearsal_v19_sess_wp1000k_20261206_163521.json) |

Physical behaviour still to be tested on the robot for EVERY row except #1 (a passed rehearsal proves the software path, timing gate, IMU / bus and command pipeline on the Pi with nothing moving; it does not prove walking, stopping, turning or restarting on the floor). Trial #1 was physically tested before (unassisted ~50 cm); re-run it as today's reference.

## 0. Finish the Pi preparation (only if the status above says BLOCKED / pending)

One resumable Mac command: waits for the Pi to be online and idle (never while a launcher runs or within 120 s of your last log), stages the batch, compares every mirrored launcher file (stops if anything outside this batch differs), backs up and installs, verifies every file by sha256, confirms every walker and flag, runs the Pi test suites (fake bus, nothing moves), runs every motion-disabled rehearsal (transition rehearsals first, each walker's 5 s gate rehearsal last), then regenerates this sheet and copies it to the Pi. Run it again after any interruption; finished steps are skipped.

Mac terminal
```
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/deploy_v19.py
```

Progress / results: `experiments/physical_campaign/v19_deploy_state.json`; copied rehearsal logs: `experiments/physical_campaign/v19_rehearsal_logs/`.

## 1. V13 clearance reference walk

Walker `v13_cl_clr_3500k` (bundle `4cb793c650fd8e5f381aafd233047c94dbcadf878a57390b7a7c37b9bfc62ec9`). Trial length 15 s (`--floor-seconds`). 

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v13_cl_clr_3500k --seconds 5 --command 0.025
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_cl_clr_3500k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 15
```

**Inputs, in order:**

1. Terminal A: Enter 1: suspended, after `IMU calibrated`
2. Terminal A: Enter 2: lowered on the start line

**What you should see:** the plain walker (no live commands): it walks 15 s at 0.025 m/s, then homes and torques off.

**Completion message:** `FLOOR TRIAL complete (15.0 s, command up to 0.025 m/s)`, then `POWERED-PPO GATE: ...` and `log: ...`.

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v13_cl_clr_3500k_*.json` (rehearsal: `ppo_rehearsal_v13_cl_clr_3500k_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v13_cl_clr_3500k_*.json | head -1
```

## 2. V13 clearance + live STOP (the exact V19 combination: clearance gait, frozen V17 hybrid braking / standing)

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 20 s (`--floor-seconds`). Simulation (V19 final, 256 stops per condition): 256/256 strict holds, standing ~2.0 s after STOP, 6-8 cm stopping distance.

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 20
```

**Inputs, in order:**

1. Terminal A: Enter 1: suspended
2. Terminal A: Enter 2: lowered
3. Terminal A: key `s` (no Enter): when you choose, after `LIVE COMMANDS armed` and at least 3 s of walking (e.g. ~6 s into the walk); or Terminal B: `python3 bluebot_command.py Stop_and_Stand`

**What you should see:** `LIVE COMMANDS armed ...` when walking starts (after Enter 2 and the static check). On `s`: `STOP received (keyboard) at t = X s` immediately, then `[walk] braking at session t = X+0.02 s ...` (the first braking tick) and about 2 s later `[walk] standing at session t = ...`. It holds the standing pose until 20 s.

**Completion message:** `FLOOR TRIAL complete (20.0 s, ...)`, then `SESSION: #0 walk (session start (Enter 2)): stop by keyboard at ... s, standing +... s` and `SESSION COMMANDS: Stop_and_Stand (keyboard) at ... s accepted, acted at ... s`, then `log: ...`.

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 3. Walk -> STOP -> stand -> restart, one session

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 35 s (`--floor-seconds`). The REHEARSAL line uses scripted (timer) commands so it runs unattended; on the floor you give them yourself.

Terminal A: optional transition rehearsal (nothing moves; exercises this trial's command transitions on the Pi). Run it BEFORE the gate rehearsal below
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 20 --command 0.025 --script 4:Stop_and_Stand,8:Walk_Forward,13:Stop_and_Stand
```

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 35
```

**Inputs, in order:**

1. Terminal A: Enter 1 / Enter 2: as always
2. Terminal A: key `s`: ~6 s into the walk
3. Terminal A: key `w` (the restart input): after `[walk] standing at ...` has appeared and the robot is still (~2-3 s); or Terminal B: `python3 bluebot_command.py Walk_Forward`
4. Terminal A: key `s`: ~6 s after the restart
5. -: nothing: it holds until 35 s

**What you should see:** after `w`: `Walk_Forward received (keyboard) at t = ...`, then `[walk] walk at session t = ...` (a NEW walk segment, same session: no re-homing, same pose, observation history = the current reading, start-up assist and command ramp restart from 0), walking on the CURRENT heading; then braking / standing again.

**Completion message:** `FLOOR TRIAL complete (35.0 s, ...)` and `SESSION: #0 walk ...; #1 walk (Walk_Forward (keyboard)): stop by keyboard ...`.

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 4. Slow-finish V3 LEFT 90 deg from standing

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 60 s (`--floor-seconds`). Turn timing: profile 14 s; finish timeout 37.0 s after the command (then it brakes anyway); a typical turn segment ends standing ~17-20 s after the command. Simulation (V19 held-out, from rest after a real stop): left 39/64, right 41/64 strict.

Terminal A: optional transition rehearsal (nothing moves; exercises this trial's command transitions on the Pi). Run it BEFORE the gate rehearsal below
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
```

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 60
```

**Inputs, in order:**

1. Terminal A: Enter 1 / Enter 2: as always
2. Terminal A: key `s`: ~6 s into the walk
3. Terminal A: key `l`: after `[walk] standing at ...` and ~2-3 s of stillness; or Terminal B: `python3 bluebot_command.py Turn_Left`
4. -: nothing: the turn brakes and stands by itself; it holds until 60 s

**What you should see:** `Turn_Left received (keyboard) ...`, then `[turn_left] turn at session t = ... (planned final heading H deg, profile 14.0 s)`: the plan is anchored at the heading at the start of the turn (H = that heading + 90 deg). The robot steps an arc (0.015 m/s command) while turning, slowly over the last 25 deg; `[turn_left] finish ...` (K3 correction), `[turn_left] braking ... (request from turn finish)`, `[turn_left] standing ...`. The heading watchdog follows the clock-anchored plan (20 deg) and then the final heading.

**Completion message:** `FLOOR TRIAL complete (60.0 s, ...)` and `SESSION: ...; #1 turn_left (... ): stop by turn finish at ... s, standing +... s, final heading err max over hold ... deg` (the +-5 deg turn score is that number).

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 5. Slow-finish V3 RIGHT 90 deg from standing

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 60 s (`--floor-seconds`). Turn timing: profile 14 s; finish timeout 37.0 s after the command (then it brakes anyway); a typical turn segment ends standing ~17-20 s after the command. Simulation (V19 held-out, from rest after a real stop): left 39/64, right 41/64 strict.

Terminal A: optional transition rehearsal (nothing moves; exercises this trial's command transitions on the Pi). Run it BEFORE the gate rehearsal below
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Right
```

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 60
```

**Inputs, in order:**

1. Terminal A: Enter 1 / Enter 2: as always
2. Terminal A: key `s`: ~6 s into the walk
3. Terminal A: key `r`: after `[walk] standing at ...` and ~2-3 s of stillness; or Terminal B: `python3 bluebot_command.py Turn_Right`
4. -: nothing: the turn brakes and stands by itself; it holds until 60 s

**What you should see:** `Turn_Right received (keyboard) ...`, then `[turn_right] turn at session t = ... (planned final heading H deg, profile 14.0 s)`: the plan is anchored at the heading at the start of the turn (H = that heading - 90 deg). The robot steps an arc (0.015 m/s command) while turning, slowly over the last 25 deg; `[turn_right] finish ...` (K3 correction), `[turn_right] braking ... (request from turn finish)`, `[turn_right] standing ...`. The heading watchdog follows the clock-anchored plan (20 deg) and then the final heading.

**Completion message:** `FLOOR TRIAL complete (60.0 s, ...)` and `SESSION: ...; #1 turn_right (... ): stop by turn finish at ... s, standing +... s, final heading err max over hold ... deg` (the +-5 deg turn score is that number).

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 6a. Full presentation sequence, LEFT turn first

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 120 s (`--floor-seconds`). Simulation (V19 held-out, 128 sequences): 78/128 completed (61 %, 95 % CI 52-69 %), 39/64 on each surface; most common failures: right-turn heading misses at the end of the hold, tilt stops in turns. Typical simulated timeline: STOP ~6 s, turn starts ~12 s, walk ~41 s, second turn ~54 s, done ~77 s; 120 s leaves room for your pauses and the 37.0 s finish timeouts. The rehearsal line exercises the transition on the Pi; the full sequence needs the floor.

Terminal A: optional transition rehearsal (nothing moves; exercises this trial's command transitions on the Pi). Run it BEFORE the gate rehearsal below
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
```

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

**Inputs, in order:**

1. Terminal A: Enter 1 / Enter 2: as always
2. Terminal A: key `s`: ~6 s into the walk
3. Terminal A: key `l`: after `[walk] standing` + ~2-3 s
4. Terminal A: key `w`: after `[turn_left] standing` + ~2-3 s (walks on the NEW heading = the commanded final heading)
5. Terminal A: key `s`: ~6 s after `w`
6. Terminal A: key `r`: after `[walk] standing` + ~2-3 s
7. -: nothing: it stands until 120 s

**What you should see:** segments `[walk]` -> `[turn_...]` -> `[walk]` -> `[turn_...]` in ONE session (no re-homing, repositioning or restart). Agent equivalents in Terminal B, in the same order: `Stop_and_Stand`, `Turn_Left`, `Walk_Forward`, `Stop_and_Stand`, `Turn_Right`.

**Completion message:** `FLOOR TRIAL complete (120.0 s, ...)` and `SESSION: #0 walk ...; #1 turn_...; #2 walk ...; #3 turn_...`.

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 6b. Full presentation sequence, RIGHT turn first

Walker `v19_sess_v3late` (bundle `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`). Trial length 120 s (`--floor-seconds`). Simulation (V19 held-out, 128 sequences): 78/128 completed (61 %, 95 % CI 52-69 %), 39/64 on each surface; most common failures: right-turn heading misses at the end of the hold, tilt stops in turns. Typical simulated timeline: STOP ~6 s, turn starts ~12 s, walk ~41 s, second turn ~54 s, done ~77 s; 120 s leaves room for your pauses and the 37.0 s finish timeouts. The rehearsal line exercises the transition on the Pi; the full sequence needs the floor.

Terminal A: optional transition rehearsal (nothing moves; exercises this trial's command transitions on the Pi). Run it BEFORE the gate rehearsal below
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Right
```

Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker's LATEST rehearsal passes, so run this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)
```
python3 ppo_suspended_test.py --walker v19_sess_v3late --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial (you launch it)
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v3late --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

**Inputs, in order:**

1. Terminal A: Enter 1 / Enter 2: as always
2. Terminal A: key `s`: ~6 s into the walk
3. Terminal A: key `r`: after `[walk] standing` + ~2-3 s
4. Terminal A: key `w`: after `[turn_right] standing` + ~2-3 s (walks on the NEW heading = the commanded final heading)
5. Terminal A: key `s`: ~6 s after `w`
6. Terminal A: key `l`: after `[walk] standing` + ~2-3 s
7. -: nothing: it stands until 120 s

**What you should see:** segments `[walk]` -> `[turn_...]` -> `[walk]` -> `[turn_...]` in ONE session (no re-homing, repositioning or restart). Agent equivalents in Terminal B, in the same order: `Stop_and_Stand`, `Turn_Right`, `Walk_Forward`, `Stop_and_Stand`, `Turn_Left`.

**Completion message:** `FLOOR TRIAL complete (120.0 s, ...)` and `SESSION: #0 walk ...; #1 turn_...; #2 walk ...; #3 turn_...`.

**Log:** the newest `~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json` (rehearsal: `ppo_rehearsal_v19_sess_v3late_*.json`); its path is printed on the last line (`log: ...`). Show it with:
Terminal A or B
```
ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v3late_*.json | head -1
```

## 7. Optional model comparisons (one entry per distinct verified candidate)

Same keys and inputs as trial 6a (full sequence, LEFT first) unless you choose otherwise; each needs its OWN rehearsal pass (the floor gate is per walker and bundle hash). Each changes ONE component of the selected combination.

### 7.1 `v19_sess_t17p50`

Tests: the EXISTING turn from rest (minimum jerk 12 s, 0.025 m/s arc, S_hybrid_res stop after the turn): the baseline the V19 combination replaced (sim held-out: 35/128 sequences vs 78/128). Parent: V17 T_signed checkpoint_2500k (the existing Pi turn), frozen. Turn settings: P50 12 s, arc 0.025 m/s, stop after the turn by the S_hybrid_res residual (K3). Bundle `53bdcc331d8ceb9ad23fdd73daf056d0d1c59671f0d27d1a4cad354e9b5b0c81`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_t17p50 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_t17p50 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_t17p50_*.json | head -1`.

### 7.2 `v19_sess_v4m1049k`

Tests: trained turn V4 main ckpt_1049k (pooled-DEV best; sim held-out 38 / 39 of 64, tied frozen V3). Parent: V3 best ckpt_15418k -> V4 main lane. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `ad4f550e9fa16433c56023ebfeb8923449b203de5985c90718fe3f08ac9d95b5`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_v4m1049k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v4m1049k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v4m1049k_*.json | head -1`.

### 7.3 `v19_sess_v4m4693k`

Tests: trained turn V4 main ckpt_4693k (small-DEV best = runs/v4_20261206/best; sim held-out 23 / 33 of 64). Parent: V3 best ckpt_15418k -> V4 main lane. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `4c71f6ae7305aeee6c9b7632a408b31e0208ba350c4b1606c17e0f85a0b605cd`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_v4m4693k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v4m4693k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v4m4693k_*.json | head -1`.

### 7.4 `v19_sess_v4m7341k`

Tests: trained turn V4 main final ckpt_7341k (sim held-out 18 / 30 of 64, the weakest). Parent: V3 best ckpt_15418k -> V4 main lane. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `615881bee70d9c15735a153c8f662e9f5ed86ec5ddecc5d494ca01735fe16ce5`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_v4m7341k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v4m7341k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_v4m7341k_*.json | head -1`.

### 7.5 `v19_sess_p1508k`

Tests: turn pilot ckpt_1508k (pooled-DEV best; sim held-out 37 / 41, hold failures 6 vs 16). Parent: V4 main ckpt_1049k -> turn pilot (hold sole-slide penalty x2). Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `a6a0e32f352ed87e7b4b1431b7c4209a948bd23c447ef8d5348b8a1d02ff9f20`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_p1508k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_p1508k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_p1508k_*.json | head -1`.

### 7.6 `v19_sess_p6338k`

Tests: turn pilot ckpt_6338k (pilot final; sim held-out 34 / 44; sequence 72/128, weaker on mat). Parent: V4 main ckpt_1049k -> turn pilot. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `3e99af0029f671a63944b3e369c9ba9f8acf3f3f43dfa149c4108600e8605ee8`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_p6338k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_p6338k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_p6338k_*.json | head -1`.

### 7.7 `v19_sess_w4000k`

Tests: walking child 4.0M (+9-14 % ankle lift; sim held-out: more sideways drift ~100 mm vs 60-80 mm, 30/32 parquet) with the selected turn. Parent: V13 CL clearance 3500k -> walking lane C_L125. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `4c62c3b99021dedcbd4d46d0887a3175338bf4e7c138db11c6daa0623e37a9d7`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_w4000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_w4000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_w4000k_*.json | head -1`.

### 7.8 `v19_sess_w6000k`

Tests: walking child final 6M with the selected turn (sim: similar lift, drift, 29/32 parquet). Parent: V13 CL clearance 3500k -> walking lane C_L125. Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `5193ad0c79baa6a4566e50bbb3429c0f31cd383424ea0ae7cf835b8a90406614`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_w6000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_w6000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_w6000k_*.json | head -1`.

### 7.9 `v19_sess_wp1000k`

Tests: walking pilot 1M with the selected turn (sim DEV: +2 points of lift, 14/16 parquet). Parent: walking child 4.0M -> walking pilot (lift credit x2). Turn settings: LATE 14 s, arc 0.015 m/s, stop after the turn by the turn policy itself. Bundle `f1541337aa0c08b457024cbc3801acd008bc437cd4321dd141f9cf4639fedb2b`.

Terminal A: rehearsal
```
python3 ppo_suspended_test.py --walker v19_sess_wp1000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```

Terminal A: powered floor trial
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_wp1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 120
```

Completion: `FLOOR TRIAL complete (120.0 s, ...)` + `SESSION: ...`; log `ls -t ~/bluebot_walk_v13_ism330/logs/ppo_floor_v19_sess_wp1000k_*.json | head -1`.

**Duplicates (do not test twice under another name):**

- turn_90_v4/runs/v4_20261206/best/ckpt_4693k.zip = v4_20261206/checkpoints/ckpt_4693k.zip -> `v19_sess_v4m4693k`
- turn_90_v4/runs/v4p_slip_20261206/parent/ckpt_1049k.zip = v4_20261206/checkpoints/ckpt_1049k.zip -> `v19_sess_v4m1049k`
- turn_90_v4/runs/v4p_slip_20261206/best/ (supervisor copy) = a v4p_slip_20261206/checkpoints/ckpt_*.zip -> `v19_sess_p1508k / v19_sess_p6338k`
- night_v19 final report "child_best_checkpoint_4000k" and "child_devbest_checkpoint_4000k" = w19_20261206/C_L125/checkpoints/checkpoint_4000k.zip -> `v19_sess_w4000k`
- w19p_lift_20261206/parent/checkpoint_4000k.zip = w19_20261206/C_L125/checkpoints/checkpoint_4000k.zip -> `v19_sess_w4000k`
- V3 "V3best_LATE_tight" (final report) = C1_turnV3 = C5_combined (identical candidate twice in the sequence table) = turn_90_v3/runs/v3_20261205/best/ckpt_15418k.zip -> `v19_sess_v3late`
- the selected combination's walk residual / stop residual = byte-identical to the deployed v13_cl_clr_3500k / v17_stop_hres_3500k files -> `v19_sess_v3late`

## Mac verification (done before deployment)

- **Bundles:** exported from the exact checkpoints (sources and sha256 in each `controller.json`); every residual matches its SB3 checkpoint on a simulated presentation sequence to <= 3.3e-7; test vectors replay exactly. The selected bundle's base, start-up and walk residual are the deployed `v13_cl_clr_3500k` files and its stop residual the deployed `v17_stop_hres_3500k` file (byte-identical).
- **Before STOP the session walker = V13 clearance exactly** (joint targets, 8 s of varied sensors: max difference 0.0 rad).
- `v19_sess_p1508k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.5e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 1/4.
- `v19_sess_p6338k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.5e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 0/4.
- `v19_sess_t17p50` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.6e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 1/4.
- `v19_sess_v3late` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 23 sequences, max |observation / action difference| 1.6e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: double support / agent, double support / keyboard, double support / timer, left swing / agent, left swing / timer, right swing / agent, right swing / keyboard, right swing / timer; sequences completed 9/23 (native SB3 run of the same episodes 7/12; float32 vs float64 rounding grows in a 70 s closed loop, so single episodes can end differently; rates agree with the held-out 61 %).
- `v19_sess_v4m1049k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.5e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 1/4.
- `v19_sess_v4m4693k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.4e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 1/4.
- `v19_sess_v4m7341k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.5e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 3/4.
- `v19_sess_w4000k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.6e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 2/4.
- `v19_sess_w6000k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.6e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: right swing / agent; sequences completed 1/4.
- `v19_sess_wp1000k` closed loop vs the Night V19 simulator (full sequences through the command handler): PASS, 4 sequences, max |observation / action difference| 1.4e-07, every STOP / standing / restart / brake time identical; STOP phase / source pairs: left swing / keyboard, right swing / agent; sequences completed 1/4.
- **Launcher / controller tests (Mac):** tests/test_session.py 42/42 (keyboard `s` through a real terminal, agent FIFO, timer script, refusals, Ctrl+C abort, restart from the held pose, turn anchored at the turn-start heading, the walk after a turn holds the commanded final heading, watchdog reference), test_live_stop 18/18, test_stop_adapter 21/21, test_heading_watchdog 22/22, test_floor_gate, test_ref_override 10/10, test_cmdline_auth 16/16; turn_vs_sim (existing v17 turn bundle) unchanged PASS.
- **Configured timeouts:** session length = `--floor-seconds` (launcher maximum for session walkers 150 s; minimum 15 s powered / 5 s rehearsal): trial 2 20 s, 3 35 s, 4-5 60 s, 6-7 120 s. Turn: profile 14 s, finish timeout 37.0 s after the command (brakes anyway), standing test as every stop (0.5 s quiet, 4 s rule scored). STOP accepted from 3.0 s of walking. Walker V13 reference trial 15 s (floor_limits.json).
- **Pi test suites:** test_session PASS, test_live_stop PASS, test_stop_adapter PASS, test_floor_gate PASS, test_ref_override PASS, test_cmdline_auth PASS, test_pickup_flow PASS, test_heading_watchdog PASS

## Pi rehearsal record

| rehearsal | walker | kind | result | session / commands | log |
|---|---|---|---|---|---|
| clr_gate | `v13_cl_clr_3500k` | gate | GATE PASS |  | ppo_rehearsal_v13_cl_clr_3500k_20261206_160511.json |
| v19_sess_v3late_restart | `v19_sess_v3late` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 walk (Walk_Forward (timer)): s | ppo_rehearsal_v19_sess_v3late_20261206_160535.json |
| v19_sess_v3late_left | `v19_sess_v3late` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_v3late_20261206_160605.json |
| v19_sess_v3late_right | `v19_sess_v3late` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_right (Turn_Right (timer) | ppo_rehearsal_v19_sess_v3late_20261206_160636.json |
| v19_sess_v3late_agent | `v19_sess_v3late` | transition | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by agent at 5.76 s, standing +1.44 s; #1 walk (Walk_Forward (agent)): n | ppo_rehearsal_v19_sess_v3late_20261206_160656.json |
| v19_sess_v3late_gate | `v19_sess_v3late` | gate | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_v3late_20261206_163646.json |
| v19_sess_t17p50_left | `v19_sess_t17p50` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_t17p50_20261206_160730.json |
| v19_sess_t17p50_gate | `v19_sess_t17p50` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_t17p50_20261206_163811.json |
| v19_sess_v4m1049k_left | `v19_sess_v4m1049k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_v4m1049k_20261206_160803.json |
| v19_sess_v4m1049k_gate | `v19_sess_v4m1049k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_v4m1049k_20261206_162525.json |
| v19_sess_v4m4693k_left | `v19_sess_v4m4693k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_v4m4693k_20261206_160837.json |
| v19_sess_v4m4693k_gate | `v19_sess_v4m4693k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_v4m4693k_20261206_163937.json |
| v19_sess_v4m7341k_left | `v19_sess_v4m7341k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_v4m7341k_20261206_160910.json |
| v19_sess_v4m7341k_gate | `v19_sess_v4m7341k` | gate | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_v4m7341k_20261206_164102.json |
| v19_sess_p1508k_left | `v19_sess_p1508k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_p1508k_20261206_160944.json |
| v19_sess_p1508k_gate | `v19_sess_p1508k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_p1508k_20261206_162941.json |
| v19_sess_p6338k_left | `v19_sess_p6338k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_p6338k_20261206_161018.json |
| v19_sess_p6338k_gate | `v19_sess_p6338k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_p6338k_20261206_164227.json |
| v19_sess_w4000k_left | `v19_sess_w4000k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_w4000k_20261206_161051.json |
| v19_sess_w4000k_gate | `v19_sess_w4000k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_w4000k_20261206_163231.json |
| v19_sess_w6000k_left | `v19_sess_w6000k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_w6000k_20261206_161125.json |
| v19_sess_w6000k_gate | `v19_sess_w6000k` | gate | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_w6000k_20261206_164352.json |
| v19_sess_wp1000k_left | `v19_sess_wp1000k` | transition | gate FAIL | SESSION: #0 walk (session start (Enter 2)): stop by timer at 4.02 s, standing +1.44 s; #1 turn_left (Turn_Left (timer)): | ppo_rehearsal_v19_sess_wp1000k_20261206_161158.json |
| v19_sess_wp1000k_gate | `v19_sess_wp1000k` | gate | GATE PASS | SESSION: #0 walk (session start (Enter 2)): stop by timer at 3.02 s, standing +1.44 s | ppo_rehearsal_v19_sess_wp1000k_20261206_163521.json |

Transition rehearsals check the command pipeline on the Pi (latched commands, segments, plan anchoring, networks on the Pi CPU) with nothing moving; their reads/tick gate is informational (the Pi CPU governor slows long motion-disabled runs). The FLOOR GATE uses each walker's latest rehearsal = its 5 s gate rehearsal.
