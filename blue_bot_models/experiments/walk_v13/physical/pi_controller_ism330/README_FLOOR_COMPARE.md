# walk_floor_compare_stage: matched straight-walk comparison, Goal V2 vs V05-A 450K (2026-11-29)

This is a copy of `walk_v2_goal2_imu_bus_stage`, the package that ran the 27 Nov floor trials. On the Pi it goes in a NEW folder, `~/bluebot_walk_floor_compare/`, and every existing Pi folder stays as it is. BOTH stays frozen and is not used here.

## What changed (`ppo_suspended_test.py`; everything else is the bus stage's code)
- **`--walker goal_v2 | v05a_450k` is required.**
  - Each walker's files are in `artifacts/walkers/<walker>/`.
  - `goal_v2` is a byte copy of the deployed `artifacts/actor.npz`. Its config is the deployed one plus three labels.
  - `v05a_450k` is exported from `runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip`.
  - Every setting that affects the policy's inputs or outputs is identical between the two (25 compared). The launcher refuses to start if they differ.
- **Floor gate (changed 2026-12-04, operator decision):** a floor trial needs this walker's latest motion-disabled rehearsal to have
  passed its gate. A prior powered suspended run is no longer required; it stays available and its latest result is reported
  and logged (`floor_prerequisites` in the floor log). See `floor_prerequisites()` and `tests/test_floor_gate.py`.
- **Gates are per walker.** The rehearsal and suspended-run gates only accept logs with this walker's name and actor sha256, so passing with one walker never opens the floor for the other.
- **Floor runs need a trial record:** `--cover "<actual cover configuration>"` and `--mass-kg <measured mass>`. `--trial-note` is optional.
- **Logging additions:**
  - `enter_pressed` and `first_walking_tick` (monotonic and wall-clock time, plus the delay between them);
  - per tick: `cmd_dist_m` (**commanded distance** = integral of the commanded speed; it is not measured), `pitch_deg` (+ = leaning forward / nose down) and `roll_deg`;
  - `trial`, `stop_reason`, and `policy.actor_sha256`;
  - the log file name includes the walker: `logs/ppo_floor_<walker>_<time>.json`.
  - Already logged every tick: `cmd_mps`, `q_cmd` (all 8 targets sent), `q_meas` (all 8 measured), `q_ref`, gravity, gyro, heading error, faults and warnings. Already logged per run: `fault_tick`.
- **Unchanged:**
  - floor speeds (0.025 / 0.05) and the 5 s floor limit;
  - homing at ≤ 15°/s with read-back, the hold while lowering, and the static check;
  - tilt 15°, rotation 3 rad/s and heading 20°;
  - IMU freshness of 50 ms, servo freshness, the stall rule, temperature and voltage limits;
  - watchdogs (0.3 s tick, 0.6 s heartbeat), torque off with read-back, and the operator checklist with typed code.

## Mac verification (done 2026-11-29)
`tests/mac_walkers.py verify` → `artifacts/walkers/verification.json`: **all 7 checks PASS**.
- The two walkers' configs are identical apart from identity fields.
- Both actors reproduce their SB3 checkpoints (max action difference 1e-7).
- Closed loop at 0.025 m/s: the Pi's controller drives the training simulator, and its observation, action and targets equal the simulator's (observation and target error 0.0).

The simulated-bus suites (`test_homing`, `test_recovery`, `test_imu_dropout`) give the same results as the original package. The 3 `test_imu_dropout` IMU-filter checks fail identically in the original.

## Pi: once
```bash
# Mac
rsync -av --exclude logs --exclude __pycache__ ~/BlueBot-turning-20261127/BlueBot_models_20261123/repo/deploy/walk_floor_compare_stage/ leo@leos-pi.local:~/bluebot_walk_floor_compare/
# Pi: calibrated files from the folder that ran the 27 Nov trials
cd ~/bluebot_walk_floor_compare && for f in hardware_config.json imu_calibration.json imu_i2c.json; do [ -f ~/bluebot_walk_v2_goal2_imu_bus/$f ] && cp -n ~/bluebot_walk_v2_goal2_imu_bus/$f .; done; mkdir -p logs; sha256sum -c --quiet SHA256SUMS && echo PACKAGE OK
```

## Pi: gates, once per walker (robot HANGING, feet clear)
```bash
source ~/autonomous-biped-robot/.venv/bin/activate && cd ~/bluebot_walk_floor_compare
python3 ppo_suspended_test.py --walker goal_v2 --seconds 10                       # rehearsal: nothing moves; needs POWERED-PPO GATE: PASS
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker goal_v2 --enable-motion --command 0.025 --seconds 5
```
Then the same two commands with `--walker v05a_450k`.

## Pi: floor trial (V2 first)
```bash
source ~/autonomous-biped-robot/.venv/bin/activate && cd ~/bluebot_walk_floor_compare
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker goal_v2 --enable-motion --floor --hold-for-lowering \
  --floor-speed 0.025 --floor-seconds 5 --cover "<actual cover configuration>" --mass-kg <measured kg>
```
The same command with `--walker v05a_450k`.

**Sequence:** checklist and typed code → homing while suspended → hold the crouch → lower onto the floor → press Enter → 2 s static check → 5 s of walking (command ramps at 0.01 m/s² to 0.025 m/s by 2.5 s) → return to the crouch → torque off.

## Video
- **Framing:** side view, square-on, with the torso marker, both feet and the ruler in frame.
- **Sync:** say "go" as you press Enter, and keep the keyboard in frame if you can.
- **How alignment works:** the log records `first_walking_tick.since_enter_s` (2.27 s in the simulated-bus runs, after the 2 s static check). That puts the first walking tick in the video to within a frame or two.
