# Blue-Bot December 8 floor trials: investigation

Written 2026-12-08, 18:20, on the Pi. Read-only analysis of the saved logs, plus two offline-tested software fixes. Nothing was powered. The servo bus and IMU were not opened, and no calibration, limit, gait or watchdog was changed. The dashboard and hub were not touched.
Scripts, diffs and test outputs are in this folder (`runs.py`, `vin.py`, `table.py`, `*.diff`, `*_output.txt`).

## 0. Short answer

1. **Why it moves right.** The rightward motion is a heading (yaw) drift. It is not roll, and sideways travel was not measured. Every run, including all earlier successes, yaws right by 7–11° in each half-step where the **left** foot is the support foot (right leg swinging). It yaws back left in each half-step where the **right** foot supports (left leg swinging). In the successes these nearly cancel: −0.9 to −1.6° net per gait cycle. In today's eight V19 heading/stale runs, the leftward return while standing on the right foot dropped from +6.9…+8.2° to −0.1…+3.6° per half-step on average (seven of eight; 16:08:11 completed only one such half-step, +7.1°). The net drift became −3.5 to −10.5° per cycle, which reaches the 20° watchdog in 1.4–3.0 s. Clearest example: `ppo_floor_v19_sess_t17p50_20261208_171608.json`. With the same preset as the Dec 6 success, its commands and joints match that run within about 1° through 1.2 s. Its right-support half-steps then returned only +5.2° and −0.2° at 1.54–1.80 s and 2.05–2.31 s, against +10.9° and +10.2° on Dec 6. The watchdog fired at 2.58 s.
   **What the controller commanded at that moment:** the normal mirrored swing. Hip rolls ID 8 and ID 4 moved together as common-mode sway within about 0.5°. Left/right commanded asymmetry stayed below 1°. Nothing in the commands, servo map, bundle hashes, starting pose or supply voltage separates the failures from the successes.
   **Confidence:** moderate (about 70%) that the difference is in foot–floor interaction during the right-support / left-swing half-step. Low that the logs can say which foot: there is no contact sensing, no video and no measured sideways travel. **The logs identify the stop trigger (heading watchdog, 8 of 10 powered runs) but not the physical cause of the rightward drift.**
2. **Battery sag: contradicted as the cause.** Fresh per-servo voltage samples (one every 0.2 s) show the same 0.1–0.6 V dips during the first 3 s in the successful runs. Today's starting voltages (10.34–11.08 V) were inside the range the earlier successes started from (10.64–12.48 V). The 17:16 failure started at 11.08 V, higher than the Dec 4 successes at 10.64 V and 10.89 V. One sample per servo every 1.6 s is too sparse to test a single-leg dip within one step.
3. **Fixed** (walker folder; backup in `backup_20261208_175254_pre_reporting_fix/`):
   - `bluebot_deploy/commands.py`: the FIFO listener shutdown race (`OSError: [Errno 9] Bad file descriptor` at `os.read(self._fd, 256)`). On the old code the listener also read an unrelated file that reused its descriptor number, 150 of 150 times in the offline test.
   - `ppo_suspended_test.py`: aborted runs no longer print `overruns None`, `stale fault ticks None` or `SESSION … no stop`. The gate has the same PASS/FAIL as before in every tested case.
   - New `tests/test_run_reporting.py`: 46/46 passed. Regressions: test_floor_gate 8/8, test_live_stop 18/18, test_session 42/42, test_heading_watchdog 25/25, test_stop_adapter 21/21.
4. **Physical check (servo power disconnected):** left ankle (ID 5) horn and linkage play, compared with the right ankle (ID 1). Details in §6.
5. **Preset to try first:** `v13_cl_str_4000k`. Reasons and command in §7. Its latest rehearsal (17:29:09) passed; the battery charge and the §6 check are still pending.

## 1. Every attempt

Heading change is unwrapped yaw relative to the first walking tick; negative means right. The fault tick itself is not in `ticks`, so the last logged value is a little under the stop value. "Walked" is the time of the fault tick.

| launched | walk start | preset | type | walked | measured heading change | stop / result | log |
|---|---|---|---|---|---|---|---|
| 16:03:29 | 16:03:56 | t17p50 | floor | 0.88 s | ≈straight (-2.1°) | tilt watchdog 15.1° > 15° (forward pitch) | `ppo_floor_v19_sess_t17p50_20261208_160357.json` |
| 16:04:27 | 16:04:46 | t17p50 | floor | 1.54 s | right (-18.6° at last tick) | heading watchdog (20°, limit 20°) | `ppo_floor_v19_sess_t17p50_20261208_160448.json` |
| 16:04:56 | — | t17p50 | floor | 0 | n/a | homing refused: ID 5 (left ankle) at -22.8° (unpowered) | `ppo_floor_v19_sess_t17p50_20261208_160501.json` |
| 16:05:11 | 16:05:26 | t17p50 | floor | 3.02 s | right (-19.1° at last tick) | heading watchdog (21°, limit 20°) | `ppo_floor_v19_sess_t17p50_20261208_160529.json` |
| 16:07:51 | 16:08:10 | t17p50 | floor | 1.34 s | right (-19.7° at last tick) | heading watchdog (22°, limit 20°) | `ppo_floor_v19_sess_t17p50_20261208_160811.json` |
| 16:19:11 | 16:19:42 | t17p50 | floor | 1.52 s | right (-19.7° at last tick) | heading watchdog (21°, limit 20°) | `ppo_floor_v19_sess_t17p50_20261208_161943.json` |
| 16:20:01 | — | t17p50 | floor | 0 | n/a | homing refused: ID 5 (left ankle) at -23.0° (unpowered) | `ppo_floor_v19_sess_t17p50_20261208_162006.json` |
| 16:20:15 | 16:20:49 | t17p50 | floor | 1.64 s | right (-16.0° at last tick) | stale servo 6 (left_knee) 121 ms | `ppo_floor_v19_sess_t17p50_20261208_162051.json` |
| 17:13:52 | 17:14:12 | t17p50 | floor | 0 ticks | n/a | stale IMU (53 ms) at tick 0 | `ppo_floor_v19_sess_t17p50_20261208_171412.json` |
| 17:15:49 | 17:16:05 | t17p50 | floor | 2.58 s | right (-18.9° at last tick) | heading watchdog (20°, limit 20°) | `ppo_floor_v19_sess_t17p50_20261208_171608.json` |
| 17:17:59 | 17:18:00 | w4000k | rehearsal (motion off) | — (5 s, torque off) | n/a | gate FAIL: reads/tick >= 2.5, no stale-feedback fault ticks, no overruns, max feedback age / same-joint gap <= 120 ms; overruns 146, max age/gap 387 ms | `ppo_rehearsal_v19_sess_w4000k_20261208_171807.json` |
| 17:22:18 | 17:22:20 | wp1000k | rehearsal (motion off) | — (5 s, torque off) | n/a | gate PASS; overruns 0, max age/gap 104 ms | `ppo_rehearsal_v19_sess_wp1000k_20261208_172225.json` |
| 17:23:36 | 17:23:58 | wp1000k | floor | 1.42 s | right (-19.7° at last tick) | heading watchdog (22°, limit 20°) | `ppo_floor_v19_sess_wp1000k_20261208_172400.json` |
| 17:24:14 | — | wp1000k | floor | 0 | n/a | homing refused: ID 5 (left ankle) at -25.0° (unpowered) | `ppo_floor_v19_sess_wp1000k_20261208_172420.json` |
| 17:24:31 | 17:24:47 | wp1000k | floor | 2.10 s | right (-18.4° at last tick) | heading watchdog (20°, limit 20°) | `ppo_floor_v19_sess_wp1000k_20261208_172449.json` |
| 17:27:21 | 17:27:22 | w6000k | rehearsal (motion off) | — (5 s, torque off) | n/a | gate FAIL: no overruns; overruns 1, max age/gap 114 ms | `ppo_rehearsal_v19_sess_w6000k_20261208_172727.json` |
| 17:29:02 | 17:29:04 | V13 Straight 4000k | rehearsal (motion off) | — (5 s, torque off) | n/a | gate PASS; overruns 0, max age/gap 96 ms | `ppo_rehearsal_v13_cl_str_4000k_20261208_172909.json` |
| 17:29:34 | 17:30:05 | V13 Straight 4000k | floor, ASSISTED (hand at torso) | 4.62 s | right (-19.4° at last tick) | heading watchdog (22°, limit 20°) | `ppo_floor_v13_cl_str_4000k_20261208_173010.json` |

- **Video:** IMG_4290.mov is not on the Pi (searched the whole filesystem), so nothing here uses it.
- **Weights verified by sha256.** All five presets share base actor 7123b8, normalizer 90f18d, startup actor 8e07fb, stop residual ad532d and reference lift 0.0085687 m. Walk residuals:
  - t17p50: 83d7a918 (= the V13 Clearance residual)
  - wp1000k: ba06ca57 (w19p_lift_20261206/C_L125/checkpoint_1000k)
  - w4000k: ffb88ca4 (w19_20261206/C_L125/checkpoint_4000k)
  - w6000k: 49cbdaae (checkpoint_6000k)
  - V13 Straight: eafc7ac7 (CL_straight 4000k)

  The V19 banner's `policy.source_run` names the turn checkpoint (t17p50: V17 T_signed 2500k; w*: turn_90_v3 ckpt_15418k). It is not the walking weights.
- **Servo map and safety:** identical in all six bundles (map 72091c857f, safety aef29aa02d). Neutrals, signs and IDs are unchanged since the successes.
- **Trial record:** cover "both" and mass 1.76 kg on every run. Floor surface is not recorded, so it is unknown whether it matched Dec 4–6.
- **Software changed since the Dec 6 success** (agent bridge, servo-bus claim, servo-health thread, command tags, IMU ownership lock): none of it is in the control computation. The dashboard-only hip display correction is never read by the walker (grep confirmed).

## 2. What moved first

The order in every run, the successes included:

1. **0–0.3 s:** the body leans forward (pitch rises +8 to +13° by about 0.9 s; the successes also walk at +10 to +13°) and yaws slightly **left** (+4 to +9°).
2. **First left-support half-step (about 0.26–0.51 s):** yaw goes right. This is the first rightward motion, and it happens in the successes too.
3. **Roll** peaks at +3.4 to +5.4° (right side down) around 1.14 s in every run. The Dec 6 success had +4.5°. Roll range over 3 s is 7–9° in every run; nothing is specific to the failures.
4. **Failures:** the right-support half-steps stop bringing the heading back. The heading walks right until the 20° watchdog.

Yaw change per half-step, first 3 s (`table.py` / the half-cycle script in `runs.py`):

| run | right-support halves (left leg swings) | left-support halves (right leg swings) | net per cycle |
|---|---|---|---|
| V13 clr 12-04 OK | +10.0 +9.5 +9.5 +7.7 +4.2 | −5.7 −11.3 −5.7 −12.2 −11.9 | −1.2 |
| V13 str 12-04 OK | +5.7 +13.2 +6.0 +6.9 +6.7 | −14.0 −12.4 −13.9 −1.7 −4.9 | −1.6 |
| V13 str 12-05 OK | +11.1 +2.5 +12.8 −1.9 +10.0 | −7.5 −10.9 −6.1 −6.0 −11.4 | −1.5 |
| t17p50 12-06 OK | +7.9 −0.5 +10.9 +10.2 +6.3 | −14.1 −13.2 −1.6 −5.0 −5.5 | −0.9 |
| t17p50 16:04:48 | +5.0 −3.4 | −6.9 −6.8 | −6.0 |
| t17p50 16:05:29 | +7.4 −2.8 +3.1 +3.7 +1.2 | −5.5 −10.1 −6.7 −6.9 −4.4 | −4.2 |
| t17p50 16:08:11 | +7.1 | −7.3 −13.9 | −3.5 |
| t17p50 16:19:43 | +8.0 −4.9 | −5.3 −14.8 | −8.5 |
| t17p50 16:20:51 | +8.4 −5.0 | −8.2 −9.5 −6.5 | −6.3 |
| t17p50 17:16:08 | +10.1 −0.5 +5.2 −0.2 | −8.9 −7.4 −10.4 −6.7 | −4.7 |
| wp1000k 17:24:00 | +4.2 −4.3 | −10.2 −10.6 | −10.5 |
| wp1000k 17:24:49 | +4.9 +0.5 +4.7 | −10.4 −13.8 +0.3 | −4.6 |
| V13 str 17:30:10 (assisted) | +7.4 +11.7 +1.1 +7.1 +14.6 | −13.9 −12.0 −2.0 −12.9 −1.6 | −0.1 |

- **Earliest repeatable difference:** the yaw recovery during right-foot support, starting in the second right-support half (1.03–1.29 s). It is a *body yaw outcome*, not a command, and individual half-steps overlap (the Dec 6 success also had a −0.5° half at 1.03 s). The separation is clearest in the mean over the first 3 s: successes +6.9…+8.2°, today's V19 runs −0.1…+3.6° (16:08:11, with one half-step, +7.1°).
- **Zoom, 17:16:08 vs Dec 6 17:52 (same preset):** commands, measured joints, roll, pitch and yaw rate are nearly identical for 0–1.2 s. Example at 1.08 s (phase 0.10, right support):

  | | ID 8 hip roll, cmd/meas | ID 4 hip roll, cmd/meas | ID 5 ankle, cmd/meas |
  |---|---|---|---|
  | 17:16:08 | +3.6/+1.0 | +3.8/−0.7 | −9.8/−13.9 |
  | Dec 6 | +4.3/+0.5 | +3.8/+0.2 | −7.9/−13.4 |

  Both runs show the usual ~4–6° servo lag. Tracking RMS is similar left and right: ID 5 2.7–3.3° vs ID 1 1.8–3.2°; ID 4 3.8–4.4° vs ID 8 3.4–3.8°.
- **Tick 0 of the 17:16:08 failure** was taken at an IMU sample 9.8 ms old with 7.7 ms of CPU. Feedback ages were normal throughout (p95 59 ms, max 76 ms; 2.64 reads/tick).
- **Later knee asymmetry is probably a reaction.** From 0.5 s on, the failures show more right-knee and less left-knee swing, partly commanded. Before 1.03 s the asymmetry overlaps the successes (−0.7…−3.2° vs −1.0…+0.9°), so it most likely follows the yaw error rather than causing it.
- **The heading watchdog fired before any fall.** At every stop the robot was leaning forward (+5 to +14° pitch). Torque-off followed the fault by 54–65 ms. A limp robot leaning forward falls forward, so the forward falls you saw are a consequence of the stop, not its cause. The exception is 16:03:57, which was stopped *by* forward tilt (15.1° at 0.88 s). Its pitch peak of 14.3° compares with 12–13° in successes, and it stopped before any heading drift.
- **The sideways torso swing** in the assisted 17:30 run: logged roll range was 8.4°, the same as the Dec 4/5 V13 Straight runs. Yaw oscillated 20° peak to peak at up to 96°/s, which looks like a sideways swing by eye. Nothing abnormal was logged, and your hand was on the torso.
- **Ruled out or bounded:**
  - IMU signs and mounting: verified 2026-12-04, unchanged config.
  - Gyro bias: calibrations at 16:04:48, 16:05:29, 16:20:51 and 17:24:49 differ from the usual bias, which suggests the robot moved during those launch calibrations. The worst-case yaw error from static gyro is 0.2–2.4° over 3 s, against the 16–20° observed.
  - Heading target offset: zero at onset.
  - Startup actor: full weight until 1.5 s in both failures and successes; no controller transition near 1.0 s.
- **Unresolved:**
  - Which foot is responsible. A slipping right stance foot and a left foot that scuffs or catches during its swing both reduce the leftward return.
  - Sideways travel (not measured).
  - Surface and covers. The logs carry no surface field, and there is no video.
- **History:** from Dec 4 to Dec 7, heading stops were common across nearly all walkers, almost all to the right. Even the successes came within 1–4° of the 20° limit (worst excursions −15.8°, −17.3°, −18.7°). The right bias is not new; today the margin ran out within 3 s on every V19 attempt.

## 3. Battery (servo supply) hypothesis

Source: per-tick `vin_v`. The bus reads one servo's voltage every 0.2 s in round robin, so each servo gets one fresh sample per 1.6 s. Every sample counted below changed value, so no cached repeats are included. The starting value comes from the warm-up read of all eight servos just before walking.

| run | start (min of 8) | samples ≤3 s | min, left leg (IDs 5–8) | min, right leg (IDs 1–4) | largest single drop |
|---|---|---|---|---|---|
| V13 clr 12-04 OK | 10.64 | 13 | 10.49 | 10.34 | −0.25 (ID 3, 2.88 s) |
| V13 str 12-04 OK | 10.89 | 14 | 10.46 | 10.87 | −0.49 (ID 6, 2.28 s) |
| V13 str 12-05 OK | 12.48 | 14 | 12.34 | 12.40 | −0.21 |
| t17p50 12-06 OK | 11.35 | 14 | 10.70 | 11.26 | −0.60 (ID 6, 2.26 s) |
| 16:03:57 | 10.82 | 4 | 10.41 | — | −0.45 (ID 6, 0.56 s) |
| 16:04:48 | 10.81 | 7 | 10.70 | 10.66 | −0.27 |
| 16:05:29 | 10.82 | 14 | 10.66 | 10.69 | −0.14 |
| 16:08:11 | 10.78 | 6 | 10.64 | 10.72 | −0.21 |
| 16:19:43 | 10.46 | 7 | 10.32 | 9.91 | −0.59 (ID 3, 1.22 s) |
| 16:20:51 | 10.34 | 7 | 10.18 | 10.29 | −0.38 |
| 17:16:08 | 11.08 | 12 | 10.82 | 10.94 | −0.43 (ID 7, 2.04 s) |
| wp 17:24:00 | 11.07 | 6 | 10.63 | 10.98 | −0.49 (ID 8, 0.18 s) |
| wp 17:24:49 | 11.03 | 10 | 10.70 | 10.66 | −0.44 (ID 2, 1.42 s) |
| V13 str 17:30:10 | 11.00 | 14 | 10.90 | 10.90 | −0.16 |

- **Did a common drop precede tracking error or torso motion?** No. The drop pattern (−0.1 to −0.2 V in the first second, occasional −0.4 to −0.6 V samples) is the same in the successes. The 17:16 failure ran at higher voltage than two of the successes. The 16:19:43 ID 3 sample of 9.91 V (1.22 s) is the lowest of the day, but that run had already yawed −16.8° by 1.5 s, like the higher-voltage runs.
- **Did only one leg dip?** No consistent side. Left-leg minima are lower in some runs and right-leg minima in others, in both successes and failures.
- **Too sparse to tell?** Yes, for anything faster than about 1.6 s per servo. A within-step dip on one leg cannot be seen.
- **Battery vs wiring:** there is no pack-terminal voltage or current measurement, only each servo's own input voltage. The eight servos read within 0.16–0.20 V of each other at rest, consistent with one shared supply. A drop during motion cannot be split between pack sag and harness/connector loss.
- **Session trend:** the supply ran down from 10.82 V (16:03) to 10.34 V (16:20), then read 11.08 V at 17:14, so the pack was charged or swapped in between. The heading failures happened at both voltages.
- The 11.02–11.19 V dashboard value is an idle snapshot and was not used here.

## 4. Other faults

### ID 5 homing refusals (−22.8°, −23.0°, −25.0°)

- **Timing:** each came 13–25 s after a heading stop, with the robot limp after a fall. The very next attempt read +1.7°, +6.2° and +2.4° once the robot had been repositioned.
- **Unpowered rest varies a lot.** ID 5 rested anywhere from +7.9° to −25.0° across Dec 8 preflights. Earlier successes started from −18.7° (Dec 4) and +0.7° (Dec 6). The right ankle (ID 1) varied less: −1.9° to −13.4°.
- **Powered tracking is normal.** ID 5 tracking RMS (2.7–3.3°) and its mean offset from the reference (+5.5…+6.7°) match the right ankle and the successes.
- **Supports a resting-pose explanation:** the refusals line up with post-fall limp poses, and powered tracking is normal.
- **Not new:** two ID 5 refusals on Dec 5.
- **Would require inspecting the horn, linkage or cable:**
  - Today's −25.0° is the most extreme ID 5 rest on record, and the ID 5 rest spread (33°) is about 3× ID 1's (11.5°). That is weak evidence.
  - A horn slipping on its spline would not show in the servo's own encoder. Normal tracking therefore cannot rule it out; only a physical check can. See §6.

### ID 6 gap at 16:20:51 (121 ms)

- **ID 6 alone missed one read.** In the sweep at t = 1.601 s, IDs 5, 4 and 3 refreshed on schedule while ID 6 kept its 1.72 s-old stamp. The log counts one servo read error (`servo_errors` 1).
- **Bus timing was normal:** reads/tick 2.56; same-joint gap p50 61 ms, max 123 ms.
- This is one unanswered or corrupted reply from ID 6, not a scheduling delay and not several servos late. One event cannot tell a marginal cable or connector from a one-off.

### IMU 53 ms at 17:14:12

- The stop came at tick 0: IMU sample age 52.7 ms against the 50 ms limit; the IMU read itself took at most 1.55 ms.
- **This was scheduling delay, and I caused the load.** My dashboard browser test (`test_health_tabs --live`, headless Chromium with software WebGL) ran on the Pi from about 17:13:50 to 17:14:55.
- Lock files were isolated, so the walker's devices were never shared. The effect was CPU load plus one extra dashboard client. Real tick-0 IMU ages on all other runs were 3–32 ms.

### Rehearsal timing

| rehearsal | reads/tick | overruns | max age/gap | result |
|---|---|---|---|---|
| w4000k 17:17:59 | 1.86 | 146 | 387 ms | FAIL, all timing checks |
| wp1000k 17:22:18 | 2.79 | 0 | 104 ms | PASS |
| w6000k 17:27:21 | 2.77 | 1 | 114 ms | FAIL, overruns only |
| V13 str 17:29:02 | 2.78 | 0 | 96 ms | PASS |

- **w4000k:** CPU starved. Single ticks took 22–40 ms each for observation, inference and safety. It overlapped my `test_body_tilt` run (about 17:17:45–17:19:06), so treat this FAIL as my interference, not as evidence about the w4000k weights.
- **w6000k:** nothing of mine was running. One tick overran with no bus problem; its worst tick gap was 29 ms.
- **Memory pressure:** the Pi currently has 1.2 GB of swap in use (of 1.8 GB RAM) and kswapd is active. Page-in stalls are a plausible cause of single overruns like this one.
- **Fake-test evidence:** the offline launcher runs hit a 300 ms first-tick stall 3 times today, on the unchanged launcher as well as the fixed one.
- **Recommendation:** check the swap before the next powered session. Close the browser and dashboard clients, or reboot.

### Hub log (dashboard), reported only

`captures/hub.log` has 131 lines of `hub background: RuntimeError('deque mutated during iteration')`.

- **Likely cause:** `lidar.py:69–78` iterates `sweep_times`, `packet_times` and `gap_window` while the LiDAR reader thread appends to them.
- **Effect:** status frames are skipped, and the hub process uses about 50% of one core.
- Not changed and not restarted, as instructed.

### commands.py shutdown exception (fixed)

- **Cause:** `FifoListener.__exit__` called `os.close(fd)` while the reader thread could be between `select()` and `os.read()`. The thread was never joined.
- **Two failures:**
  - `OSError: [Errno 9] Bad file descriptor` printed after runs.
  - The freed descriptor number could be reused by the next `open()` (in the real abort path, the log writer). The listener would then poll and read that file.
- **Reproduced offline:** 97 EBADF in 300 idle shutdowns; reads of a reused descriptor 150/150; the traceback on a fake launcher run.

### "overruns None", "stale fault ticks None", "SESSION … no stop" (fixed)

- A safety stop raises out of `ppo_loop`, so the counters (`log['ppo']`) were never written.
- The printout showed `None`, and the gate's two counter checks fell back to their fail value, so they looked like measured failures.
- `session_outcome` printed "no stop" for the segment the safety stop had ended.
- Reproduced with a fake floor session and a simulated dead servo.

## 5. Fixes, files and tests

Before editing, the walker folder (not a git repo) was backed up to `backup_20261208_175254_pre_reporting_fix/` (sha256 of the originals recorded). `~/bluebot-peripherals` was not changed (`git status` clean).

**`bluebot_deploy/commands.py`, FifoListener:**
- `__exit__` sets the stop flag, then, under a lock, `dup2`s `/dev/null` over the FIFO's descriptor:
  - the FIFO's read end closes at once, so a late `bluebot_command.py` is still refused, as before;
  - the descriptor number stays taken.
- The reader thread closes the number itself on the way out.
- `__exit__` never waits for the thread. It runs in `ppo_loop`'s `finally`, before TORQUE OFF, so it must add no latency.
- Nothing is dispatched once the stop flag is set.

**`ppo_suspended_test.py`:**
- **Counters survive an abort:** `ppo_loop`'s `finally` writes `log['ppo_counters']` (ticks, overruns, fault ticks, stale fault ticks, `complete`). `log['ppo']` is still written only for a completed loop, because other code uses `'ppo' in log` to mean completed.
- **Counter provenance:** the new `gate_counters()` labels each counter "measured over the whole run", "measured until the run ended early (tick N)" or "unavailable (not recorded)". It also reports how the loop ended: `completed`, `safety abort: <reason>` or `aborted: <reason>`.
- **Gate (`summarize()`):** adds the check `run completed (counters cover the whole run)`.
  - An unavailable counter still fails its check (fail closed).
  - The gate's PASS/FAIL is unchanged for every case: an aborted loop can never pass, and a completed loop is judged exactly as before. `last_rehearsal_passed` reads only `gate.pass`, so existing logs give the same floor eligibility.
- **Printout:** for example `overruns 0 (counted until the run ended early (tick 129))`, a `PPO LOOP: safety abort: SAFETY STOP: …` line, and `POWERED-PPO GATE: FAIL {…} | failed: …`.
- **`session_outcome()`:** each segment gets `ended_by`:
  - `safety abort`, `aborted`, `stop request`, `scripted stop`, `turn finish`, `end of run` or `next command`;
  - the text reads e.g. `ENDED BY SAFETY ABORT at 2.58 s: SAFETY STOP: …`, `stop by timer (scripted --script / --stop-at) at 3.0 s`, or `no stop request (ran to the end of the run)`.

**New `tests/test_run_reporting.py` (46 checks):**
- FIFO shutdown idle, after a command, and during an abort, 150 cycles each:
  - no thread exception;
  - `__exit__` returns immediately;
  - the reader exits within 0.2 s;
  - a reused descriptor is never read;
  - nothing is dispatched late;
  - a late client is refused.
- Gate, from synthetic records:
  - a genuine timing failure (completed, 3 overruns) → FAIL on `no overruns` only, run end `completed`;
  - an early safety abort with incomplete counters → FAIL on `run completed`, counters "counted until the run ended early";
  - an abort with a stale fault;
  - unavailable counters → "unavailable", FAIL;
  - a clean run → PASS;
  - in every case, the same PASS/FAIL as the previous formula.
- Session texts.
- End-to-end `--fake` launcher runs in a **temporary copy** of the walker, which has its own `logs/`:
  - a safety-aborted fake floor session;
  - a completed fake rehearsal with a measured stale-feedback failure.

  The test asserts that the real `logs/` was not written. If a simulated run hits this Pi's first-tick swap stall, it is reported and repeated, at most 3 times. Real runs are never repeated.

**Results:**
- `test_run_reporting` 46/46 (`test_run_reporting_output.txt`).
- Regressions run in a shadow copy so the real `logs/` was never written: test_floor_gate 8/8, test_live_stop 18/18, test_session 42/42, test_heading_watchdog 25/25, test_stop_adapter 21/21 (`regression_tests_output.txt`). Before the fix: 8/8, 18/18, 42/42 (`regression_tests_before_fix.txt`).
- The same new test on the old code fails: reused descriptor read 150/150, and no gate counters.

**Verification of the walker folder:**
- Only `bluebot_deploy/commands.py`, `ppo_suspended_test.py` and the new test file differ from the backup.
- No file in `logs/` is newer than 17:31; the 18 Dec 8 logs are unchanged.
- `SHA256SUMS` was already stale for `ppo_suspended_test.py` before today and is not checked by any code; it was not updated.

**Not changed:** gait, residuals, any left/right bias, servo neutrals, calibration, the heading limit (20°), tilt limit (15°), stale limits, watchdogs, the floor gate rule, the dashboard and hub.

## 6. Physical check with servo power disconnected

**Single check: left ankle (ID 5) horn and linkage, against the right ankle (ID 1).**

1. Hold the left shank still and rock the left foot gently in pitch.
2. Watch the servo horn and the screw on the ID 5 output, and the linkage between the horn and the foot.
3. Do the same on the right ankle (ID 1).
4. With the robot held in the standing crouch, compare where each sole touches the floor:
   - Is each sole flat, or toe-down / heel-down?
   - Does either foot rock?
   - Are the sole covers alike, clean, and not worn smooth?

**What each outcome means:**
- **The left foot moves without the horn turning** (spline slip, loose horn screw, linkage play), **or the left sole sits toe-down or rocks when the right does not:** a mechanical fault on the left leg is the likely cause. A toe that catches during the left swing, or poor left-foot contact, would both reduce the leftward return measured in §2. It would also explain the extreme unpowered ID 5 readings: a slipped horn changes the reading at a given foot angle, and the servo's own tracking cannot see it. Fix it before any further floor trial. Re-seating a horn would need the ankle neutral re-checked; that is your decision, and I have not changed calibration.
- **Both ankles are tight and alike, and both soles sit flat:** the left ankle is unlikely. The remaining explanation is right-foot traction or the floor: the right stance foot slipping during the left swing. Next, compare soles and floor (clean both soles, use the Dec 4–6 surface if it differs) and film from behind at foot height on the next run.
- **Right sole worn or dirty, left clean:** supports the right-foot slip explanation directly.

## 7. What to try first (hold physical execution for the operator)

**Preset: `v13_cl_str_4000k` (V13 Straight 4000k, actor sha ec94bb05…).**

**Why this one:**
- It has two completed unassisted 15 s floor runs (Dec 4 02:53 and Dec 5 15:49).
- Its latest rehearsal for this exact walker and hash passed today (`ppo_rehearsal_v13_cl_str_4000k_20261208_172909.json`: 2.78 reads/tick, 0 overruns, 96 ms). The floor gate reads it as eligible.
- Its Dec 8 run was the only one today with balanced yaw per half-step (net −0.1°/cycle). That run was assisted, though, so it cannot be credited.
- By contrast, the V19 session presets went 0 for 10 today: t17p50 0/6 and wp1000k 0/2 heading or stale stops, plus a tilt stop and a stale-IMU stop. w4000k and w6000k have no passing rehearsal today.

**Prerequisites:**
- **Met:** the rehearsal gate.
- **Not yet met:** the servo battery is charging, and the §6 check has not been done.
- **Recommended:** I changed the launcher's reporting and FIFO code after today's rehearsal. The floor gate does not require a new rehearsal, but run the 5 s motion-disabled rehearsal first to confirm timing with the updated launcher on real hardware. Also clear the swap or reboot first (§4).

**Commands, for when the battery is charged and the §6 check passes.** The trial is 10 seconds of walking.

```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v13_cl_str_4000k --seconds 5 --command 0.025
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_cl_str_4000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76 --floor-seconds 10
```

- If the rehearsal prints `POWERED-PPO GATE: FAIL`, the floor command will refuse; do not work around it.
- If §6 finds a left-ankle fault, fix that first. The yaw asymmetry is common to every preset, so changing preset will not fix it.
