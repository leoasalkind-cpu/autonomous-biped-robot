# 2026-12-08: shared floor tilt rule + automatic floor stop plot

- **Floor tilt stop (every walker; one function: `bluebot_deploy/tilt_rule.py`).** The stop fires when total tilt exceeds a
  direction-dependent boundary: 15.5° for pure forward pitch, 15.0° for pure roll and any backward lean, and for a diagonal
  forward lean 15.0 + 0.5 × forward share, where forward share = g_x² / (g_x² + g_y²). At 45° the boundary is 15.25°. The
  total is capped at 15.5°, a hard constant. `floor_limits.json` gains `max_forward_tilt_deg` 15.5 (`max_tilt_deg` stays
  15.0); limits outside 15.0 ≤ forward ≤ 15.5 refuse to start. The active rule is printed at launch (`FLOOR TILT RULE
  (active)`). Each floor tick logs `tilt_deg` and `tilt_boundary_deg`. Also used by `imu_controller_check.py` and
  `tests/sim_floor_trial.py`.
- **Unchanged:**
  - the standing / start / static tilt checks (10°);
  - SafetyMonitor's own tilt limit;
  - rotation 3 rad/s, heading 20°, stall, IMU / servo freshness;
  - watchdogs, torque-off with read-back, the floor gate.
- **Stop plot.** After every powered floor walk, early stops included, `logs/<log>.svg` is written beside the JSON, after
  shutdown and outside the 50 Hz loop. It shows a full-run view and a zoom around the stop, with forward pitch, total tilt,
  the boundary used on each tick, and the forward pitch rate (gyro y in the robot frame, + = forward). It marks the watchdog
  decision, torque-off sent and torque-off confirmed on the monotonic clock, labels the stop reason, gives a before/after
  release verdict ("order unresolved" within the uncertainty), and carries an assistance note. To regenerate it or add what
  happened, run `plot_floor_run.py LOG.json --assist "..."`.
- **New logging, nothing commanded:**
  - `unload_all` returns `timing` (frames, order and read-back unchanged);
  - `fault_tick.decision_monotonic` and `ppo_end_monotonic`;
  - `imu_window_monotonic` and `watchdog_trip`;
  - `imu_post_stop`: after torque-off, the existing IMU thread keeps sampling for about 1 s; Ctrl+C ends the wait early.
- Tests: `tests/test_tilt_rule.py`, `tests/test_floor_plot.py`. Backup: `backup_20261208_201957_pre_tilt_rule_plot/`.

# walk_v2_goal2_imu_bus_stage (bus-fix verification package)

Copy of `walk_v2_goal2_imu_split_stage` for verifying the BNO055 on software I²C (`I2C_SOFTWARE_SETUP.md`).
Pi target: a NEW folder, `~/bluebot_walk_v2_goal2_imu_bus/`.
- Split freshness is DISABLED by default (`imu_freshness.json.disabled`), so bus quality is judged under the original 50 ms
  rule. The bit-error rejection stays in the filter, but every hit is counted and fails the bus check.
- New: `imu_bus_check.py` (read-only, IMU only, PASS/FAIL against zero corruption) and `tests/check_bus_tool_detects.py`.
  `analyze_imu_trace.py` prints BUS QUALITY; rehearsal logs record the I²C driver (`i2c_bus`) and the IMU freshness mode.
- `bluebot_deploy/i2c_bus.py` (2026-11-21): the IMU bus is resolved, not assumed: `imu_i2c.json`, then the `i2c-gpio` adapter on
  GPIO 2/3, then bus 1 (the original `board.I2C()`). Pi scripts: `pi_i2c_inspect.sh` (read-only), `pi_i2c_apply.sh`
  (dry run by default, never reboots), `pi_i2c_rollback.sh`. Test: `tests/test_i2c_bus.py`.
- Unchanged: the 15° floor tilt limit, the 50 ms IMU limit, joint limits, the watchdog, torque-off and calibration.

# walk_v2_goal2_imu_split_stage (CANDIDATE, not approved for powered use)

Copy of `walk_v2_goal2_imu_fix_stage` (the source of the Pi's `~/bluebot_walk_v2_goal2_imu_fix/`) with SPLIT IMU freshness.
Pi target, if approved: a NEW folder, `~/bluebot_walk_v2_goal2_imu_split/`.

## Split IMU freshness (2026-11-21)
- `imu_freshness.json` (opt-in; delete it to return to the single 50 ms rule): the controller's orientation is the last
  TRUSTED gravity propagated with every new valid gyro reading. Stop if the gyro is > 50 ms old, OR the trusted gravity is
  > 150 ms old, OR the rotation since it is > 20 deg. Measurement stamps are never refreshed; values above these limits
  are refused at start-up.
- `sensors.ImuFilter`: `estimate()`; bit-identical repeats are caught before they can refresh the gyro, so a frozen sensor
  still stops; re-anchoring only for steps <= 12 deg with candidates agreeing within 1.5 deg (persistent large offsets
  without gyro motion are never adopted).
- `safety.SafetyMonitor`: the split rule when `imu_split` is configured; otherwise unchanged.
- `hardware_pi`: in split mode the IMU thread publishes the estimate (yaw from the last processed sample).
- Tests: `tests/compare_imu_freshness.py` (50 / 75 / 100 ms vs split), `tests/test_imu_split.py` (11 checks).
  Tool: `analyze_imu_event.py`.

# walk_v2_goal2_imu_fix_stage

Staging copy of `walk_v2_goal2_recovery_stage` (2026-11-21) with a temporary BNO055 reliability fix. On the Pi it goes in a
NEW folder, `~/bluebot_walk_v2_goal2_imu_fix/`; every existing Pi folder stays as it is.

## IMU reliability fix (2026-11-21)
- `bluebot_deploy/sensors.py`: `ImuFilter` v2 (the original is kept as `ImuFilterV1`):
  - every reading is checked against the last trustworthy gravity direction propagated with the gyro of every attempt;
    genuine rotation is accepted at once, and an isolated glitch is rejected without disturbing the reference;
  - a new level (BNO055 fusion step) is adopted after 3 consistent readings spanning >= 15 ms (~30 ms), not 5 (~50 ms);
  - bit-identical repeats are rejected as "no new data", so a frozen sensor ends in the stale stop (V1 re-stamped it as fresh).
- `bluebot_deploy/hardware_pi.py`: retry 1 ms after an I2C read error (not the next 10 ms slot); the BNO055 heading is read
  every 10th sample (yaw comes from the gyro), i.e. 2 instead of 3 I2C transactions per sample.
- `bluebot_deploy/fakes.py`: the fake IMU varies by a few LSB like a real sensor.
- Tests: `tests/test_imu_glitch.py` (V1 vs v2 on identical simulated streams, 13 checks) and
  `tests/replay_floor_log_imu.py` (real floor logs).
- Unchanged: `imu_max_age_s` 0.05 s, the tilt / rotation / heading floor rules, servo, joint-limit and temperature checks,
  the watchdog and torque-off behaviour.



Staging copy of `walk_v2_goal2_homing_stage` (2026-11-21): IMU diagnostics + joint recovery. On the Pi it goes in a NEW folder, `~/bluebot_walk_v2_goal2_recovery/`; the homing stage and its Pi folder are unchanged.

## Recovery (2026-11-21)
- `bluebot_deploy/recovery.py`, `recovery_limits.json` (ID 1 entry NOT validated), `RECOVERY_VALIDATION.md`, `ppo_suspended_test.py --home-only --recover`, `tests/test_recovery.py` (18 checks).
- The walking windows / MotionGuard are unchanged; recovery windows exist only inside `execute_recovery` (restored on any exit).

## Inherited from walk_v2_goal2_homing_stage

A staging copy of `deploy/walk_v2_goal2_pi`: same Goal V2 policy, artifacts, calibration, servo map, limits and safety thresholds. It adds safe automatic homing and a single shared experiment workflow. On the Pi it goes in a NEW folder, `~/bluebot_walk_v2_goal2_homing/`. `walk_v2_goal2_pi` itself is unchanged.

## Workflow (suspended, floor and home-only)
Read-only checks and homing plan → explicit arming → safe homing → pose verification → (monitored hold) → PPO at 50 Hz → return to the crouch → torque off with read-back.

## Changes from `walk_v2_goal2_pi`
- `bluebot_deploy/homing.py` (new), shared by `ppo_suspended_test.py` (suspended, floor, `--home-only`) and `motor_test.py --home`.
  - `plan_home` is read-only: it reads all 8 servos, temperatures and voltages, prints the correction per joint, and refuses before arming when a joint is outside its measured mechanical range, outside its safe window (mechanical inspection; never forced) or more than 45° from home.
  - `execute_home` moves at ≤ 15°/s, velocity-limited from the measured start. Each cycle it checks read-back, stall (6° for 0.6 s), communication, temperature (ID 1 stricter), IMU freshness, body rotation, tilt and an overall timeout. It then settles and verifies every joint within 2.4° (10 counts).
  - `hold` keeps the crouch with the same monitoring. `hold_until_enter` (floor, `--hold-for-lowering`) holds the verified crouch while you lower the robot.
- `motor_test.Run.stream` takes an optional per-cycle check hook and a measured start pose (no initial jump).
- `ppo_suspended_test.py`:
  - the old silent clip-and-jump homing is replaced by the shared module;
  - new `--home-only` and `--hold-for-lowering` options;
  - logs record the homing plan and result and the policy identity.
- `single_bus.py`: the bus time breakdown counted the batched-write wire time twice (once as write, again inside the next read), so idle came out negative. Shares are now disjoint; wire occupancy and saturation are reported separately.
- `summarize_experiment.py` (new) prints a per-experiment report and writes `logs/summary_<log>.json`.
- `tests/test_homing.py` (new): 20 simulated-bus scenarios. Six were added on 2026-11-20 (second pass): a servo
  dropping off the bus mid-homing, frozen position feedback, ID 1 overheating mid-move, supply sag, servo power cut
  (emergency stop) and Ctrl+C.
- `motor_test.Run.stream` (second pass): the supply voltage read each cycle is now CHECKED (outside 9.5..12.7 V means
  abort). It used to be logged only during homing; the PPO loop already checked it.

Unchanged: 50 Hz loop, feedback freshness, temperature thresholds, tilt/heading/rotation limits, tracking stall rule, watchdog, torque-off latch and read-back, arming, the floor checklist (fall-arrest tether, power switch) and the gates (rehearsal PASS before powered PPO; clean suspended run before floor).

## 2026-11-21: IMU diagnostics after the floor stop (`ppo_floor_20261121_144606`, stale IMU 54 ms)
- `sensors.ImuFilter`: the gravity-jump allowance uses only the gyro component perpendicular to gravity (yaw cannot tilt gravity). The old full-|w| rule accepted a 6.5° gravity step at tick 19 that contradicted the gyro. This is stricter; it relaxes nothing.
- `hardware_pi`: every IMU read attempt is traced (start, end, outcome: `ok`, `read_error:<Exception>` or the reject reason, plus raw norm/heading of rejects). Diagnostics only.
- `ppo_suspended_test.py`: the log now has `fault_tick` (the stopping tick was never logged) and `imu_attempts` / `imu_attempt_summary` (1 s before PPO to the end). They are written after torque off, so stop latency is unchanged.
- `analyze_imu_trace.py` (new, read-only) and `tests/test_imu_dropout.py` (new, 10 checks), plus the scenario `imu_dropout_walk` in `tests/_homing_scenario.py`.
- Unchanged: `imu_max_age_s` 0.05 s, the watchdog, tilt/heading/rotation limits, torque-off behaviour, calibration, policy.

## 2026-12-05: command-line authorization for --floor and --home-only
- `--floor` and `--home-only` are authorized by the operator's own command line: `--enable-motion` AND
  `BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK` (bluebot_deploy/motor.py `command_line_authorized`). No yes/no checklist, no random
  code; the plan is printed and the run proceeds while the automatic checks pass. The authorization is recorded in the log.
- `--hold-for-lowering` keeps one operator action after homing: "Lower robot onto floor, then press Enter to start the static
  check." (90 s timeout -> abort + torque off; keys typed before the prompt are discarded; closed input / EOF aborts).
- Floor plan text with --hold-for-lowering: home suspended -> lower -> static check -> walk.
- Unchanged: rehearsal gate, homing read-back, 10 deg standing-tilt static check, walking limits, watchdogs, torque off; the
  suspended PPO test (neither flag) still asks the checklist + code.
- Tests (no hardware): tests/test_cmdline_auth.py (16 checks incl. 12.1 deg static-check refusal); tests/test_homing.py updated.
- Pre-edit files: ../launcher_backup_20261205_pre_cmdauth/ (SHA256_pre.txt).

## 2026-12-05 (later): powered floor trial = pick up after IMU calibration, exactly two Enter pauses
`--floor --hold-for-lowering --enable-motion` now runs `run_floor_pickup` (ppo_suspended_test.py, bluebot_deploy/pickup.py):
1. Launch, Blue Bot resting still on a stable surface, nothing powered: the existing IMU start-up calibration runs when the
   reader is created, the one IMU thread starts and keeps sampling to the end -> "IMU calibrated — you can pick up Blue Bot now."
2. Enter 1 (suspended, feet clear): fresh joint readings (plan_home with its refusals), fresh IMU sample (<= 50 ms), rehearsal
   gate, command-line authorization -> homing (existing protections) -> hold the crouch. 300 s timeout; Ctrl+C / EOF cancel.
3. Enter 2 (the existing --hold-for-lowering pause, on the start line): 2 s static check -> walk only if it passes.
IMU continuity (same reader object, same gyro bias, same IMU thread, no gap > 250 ms between successful reads since
calibration) is checked during both pauses and between stages; a loss / restart, or any IMU-related stop, aborts with
"set Blue Bot down ... fresh IMU calibration". Rehearsal, --home-only and the suspended test are unchanged.
Tests: tests/test_pickup_flow.py (26, fake hardware, pauses driven via --fake-stdin), tests/pi_imu_continuity_check.py (real IMU,
no servo bus). Pre-change files: ~/bluebot_walk_v13_ism330/backup_20261205_pre_pickup/.
