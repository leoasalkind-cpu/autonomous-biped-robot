# Can the Pi run BOTH's walker? (2026-11-29, code inspection only)

BOTH is frozen in `both_frozen.json`, with SHA-256 hashes for all 10 files. It walks with:
- **Walker:** the V06-B3-A 300K composite, `portable/v06b3a_300k`.
- **Speed:** the command ramps 0 → 0.070 m/s at 0.014 m/s², so cruise is reached at 5.0 s.
- **Gait timing:** 50 Hz, with a 1 s reference ramp-in.

**Verdict: NO.** The Pi package (`repo/deploy/walk_v2_goal2_imu_bus_stage`) cannot run this combination as it stands.

| # | Blocker | Where |
|---|---|---|
| 1 | The Pi runs single-network policies only, through `NumpyActor` and `WalkController`. The three-network composite (base, startup and cruise, with the 1.5–2.5 s window) has never been ported. `artifacts/actor.npz` is Goal V2 (`walk_v2_goal2_5m`, sha f8218cc5…), not V06-B3-A. | `ppo_suspended_test.py:31-32`; README.md:48-49; v06 README:210 |
| 2 | Speed is capped at 0.05 m/s. `WalkController.set_command` clips to `command_range_mps` [0, 0.05], and the floor mode accepts only `FLOOR_SPEEDS = (0.025, 0.05)`. BOTH needs 0.070. | `controller.py:62`; `ppo_suspended_test.py:35`; artifacts/deploy_config.json |
| 3 | The ramp is wrong for BOTH. The Pi uses `command_accel_mps2` 0.01 (Goal V2); BOTH uses 0.014. | artifacts/deploy_config.json |
| 4 | The floor trial is limited to 5 s (`floor_limits.json` max_seconds). BOTH needs 5 s just to reach cruise and starts braking at about 9 s. This is a physical safety limit and was left unchanged. | floor_limits.json |
| 5 | The two-command flow doesn't exist yet. Every exit, including `--home-only`, ends with torque off, so a homed crouch can't be carried into a second process. `--floor` always runs `execute_home` again. Holding the crouch between homing and walking is only possible inside one process, with `--hold-for-lowering`. | `ppo_suspended_test.py:455-489`; homing.py |
| 6 | No log records the raw odometry: there is no integral of the command, and the robot has no distance estimate of its own. | `ppo_suspended_test.py` log |

Gates already in the code that must pass, and which stay as they are:
- IMU frame verified (`hardware_config.json`);
- latest rehearsal gate PASS;
- latest suspended run PASS;
- the floor checklist (fall-arrest, power switch, tape and side video).

Not modelled:
- The turn simulations assume no observation or action delay (`hardware_profiles/baseline_existing.json`).
- V06 itself was trained with a 30–70 ms bus delay.
- The README reports a 40–48 ms single-bus cycle for Goal V2 and hard landings in simulation.

## Minimal port (not done; needs approval)
A new staging folder; every existing Pi folder stays unchanged.
- **Composite actor:** a copy of `portable/bluebot_portable.Controller`, checked against `portable/v06b3a_300k/test_vectors.npz` on the Mac.
- **Speed and ramp:** a 0.070 m/s option at 0.014 m/s², allowed for this policy only. Goal V2's 0.05 limit is unchanged.
- **Logging:** per tick, elapsed time, commanded speed, raw odometry (∫ v_cmd dt, gain 1.0) and the stop reason. The simulation's odo_gain of 1.19 and its calibration are not applied.
- **Optional "verify the pose, don't re-home" start:** refuses unless every joint is within 2.4° of home, the tilt is within limits and the IMU is fresh. Torque comes on at the measured pose, so the robot doesn't jump.
- **Unchanged:** every protective limit, the watchdogs (300 ms PPO tick, 600 ms heartbeat), the stall rule, the temperature and voltage checks, and the 5 s floor cap.
