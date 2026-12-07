# Blue Bot Walking v2: Pi deployment, milestone 1 (DRY-RUN ONLY)

This package computes and logs the 8 proposed servo targets at 50 Hz. It **never sends position, movement,
torque or configuration commands**:
- No servo writer exists in the package.
- The live serial bus is wrapped in `TransmitGuard`, which only passes the 24 verified read frames
  (`55 55 ID 03 CMD CHK`, ID 1–8, CMD 28 position / 27 voltage / 26 temperature).
- `MOTION_SUPPORTED = False` is asserted at startup.

## Contents
| file | purpose |
|---|---|
| `artifacts/actor.npz`, `artifacts/deploy_config.json` | exported from `runs_v2/walk_v2_speed_control/final_model.zip`: actor weights, observation normalisation, mirror maps, reference gait (ref_amp 0.7325), trained home pose, TRAINING limits, verified servo calibration, safety thresholds |
| `bluebot_deploy/actor.py` | numpy actor, identical to SB3 deterministic predict (max error 9e-8) |
| `bluebot_deploy/controller.py` | observation pipeline, scripted reference and residual, reproducing `env_v2.py` exactly (error 0.0 in the closed-loop test) |
| `bluebot_deploy/servo_map.py` | physical order ↔ servo IDs 8, 7, 6, 5, 4, 3, 2, 1; rad ↔ counts; clamping to training limits, then a 14° combined inward hip-roll cap (feet and shins collide from 16.4°), then permitted counts |
| `bluebot_deploy/safety.py` | checks for stale IMU, missing or stale servo replies, mapping (counts outside the measured range), temperature (ID 1 right ankle stricter: 55 °C warn, 63 °C fault), low supply voltage, NaN/Inf output, target jumps, tilt |
| `bluebot_deploy/hardware_pi.py` | read-only reuse of `biped_servo_monitor.py` (same frame and reply validation) and `imu_test.py` (BNO055 at I2C 0x28) |
| `bluebot_deploy/motion_gate.py` | design for the later motion enable, watchdog and torque-release safe stop: **hard-disabled** |
| `hardware_config.json` | serial port and IMU mounting. **The IMU frame is not verified yet** |
| `dry_run.py` | the 50 Hz dry-run loop: `--mock` / `--live`, `--imu-check`, `--joint-check` |
| `tests/test_against_sim.py` | Mac-only verification against the simulator and SB3 |

## On the Pi
```bash
# from the Mac: copy the package (does not touch anything existing on the Pi)
rsync -av --exclude logs ~/Downloads/blue_bot_rl_mac/deploy/walk_v2_pi/ leo@leos-pi.local:~/bluebot_walk_v2_deploy/

# on the Pi (close the servo dashboard / monitor first: /dev/ttyUSB0 must be free)
cd ~/bluebot_walk_v2_deploy
python3 dry_run.py --mock --seconds 10                  # Pi CPU timing, no hardware
python3 dry_run.py --live --joint-check                 # move each joint by hand; check names (hip roll IDs 4/8)
python3 tests/test_imu.py                               # IMU filter unit tests (no hardware)
python3 imu_calibrate.py --calibrate --save             # IMU mounting calibration (3 held poses), IMU only
python3 imu_calibrate.py --verify                       # corrected gravity/gyro: upright, forward, left, rotation
python3 imu_calibrate.py --stream --seconds 20          # 50 Hz IMU reliability (age, rejects, timing)
python3 tests/test_acquisition.py                       # simulated-bus acquisition tests (no hardware)
python3 bus_benchmark.py                                # READ-ONLY bus latency (flush on/off) + USB driver info
python3 dry_run.py --live --seconds 20 --command 0.0    # live dry-run, asynchronous acquisition (default)
python3 dry_run.py --live --sync-sensors --seconds 20   # the old sequential acquisition, for comparison
```
Needs `numpy`, `pyserial` and `adafruit-circuitpython-bno055`, which the existing Pi scripts already use. No torch or MuJoCo.
Results go to `logs/dry_run_<time>.jsonl` (every tick) and `logs/dry_run_<time>_summary.json` (timing, faults).
`--command 0.0` means **step in place**. It is not a stop.

## Milestone 2: supported (suspended) motor tests (`motor_test.py`)
**Powered motion is separate from the dry run.** `dry_run.py` never imports the motor layer and still cannot send anything.

**Move and torque-off commands are not yet verified on Blue Bot.** They follow Hiwonder's published protocol (cmd 1 move, cmd 31 unload), using the same frame and checksum as the verified reads. The first single-joint test verifies them.

**What can be sent.** `MotionGuard` passes only three kinds of frame:
- the 24 read frames;
- move frames for IDs 1–8, with the target inside that servo's motion window and a move time of 20–3000 ms;
- torque-off (unload) frames.

Nothing else can reach the bus, including ID, offset, limit and mode writes, torque-on, and broadcast IDs.

**Motion windows.** These are the verified permitted counts, intersected with the training limits, minus 2°. Both ankles are also kept at −19.8° or above. ID 1 overheated at its −22.8° limit; the 3° margin was validated in MuJoCo.

**Per-run authorization.** All of the following are required on every run:
- the `--enable-motion` flag;
- `BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK` set in the shell;
- a confirmed checklist: robot suspended, physical power switch tested and within reach, legs clear;
- the printed code, typed back.

**Stops.** The run is stopped for any of these:
- the watchdog (600 ms without a heartbeat);
- a joint more than 10° from its command for 3 cycles, which means it is blocked or colliding;
- a servo silent twice in a row;
- temperature at its limit (ID 1 stricter);
- Ctrl+C, an error, or the normal end of the run.

Every stop ends with **torque off on all 8 servos**, sent twice. The physical servo-power switch remains the real emergency stop.

```bash
python3 tests/test_motor.py                                  # simulated-bus safety tests
python3 motor_test.py --joint 4 --deg 3                      # PLAN ONLY (reads, prints, moves nothing)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 motor_test.py --joint 4 --deg 3 --enable-motion
```
**Order of tests:**
1. Single-joint direction tests on all 8 servos; ID 4 and ID 8 first, to settle the hip-roll names.
2. `--home`: a slow transition to the home crouch at no more than 15°/s, held for 3 s.
3. `--alternate`: alternating leg flexes of at most 8°, with a period of at least 2 s.

**PPO on motors is not offered.** In MuJoCo, single-bus timing (a 40–48 ms read-and-write cycle) makes the trained policy land hard. 25–75% of 20 s episodes end in an impact stop, depending on the setting (`tests/sim_bus_validation.py`).
