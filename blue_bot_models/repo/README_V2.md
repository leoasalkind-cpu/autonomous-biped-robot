# Blue Bot Walking v2: reference-guided residual PPO

**SIMULATION ONLY.** Nothing in v2 opens a serial port or talks to the Raspberry Pi or servos. The v1 code,
the MJCF, the calibration and every v1 run (including `runs/walk_20m`) are used read-only. `scripts/v2_validate.py`
re-hashes 184 of those files against `results/v2/protected_files_before_v2.sha256`.

## Why v1 did not learn to walk (Phase 1 diagnosis: `results/v2/diagnosis.json`)
1. **Every real footstep triggered a "hardware stop".** v1 stops the episode when the *raw 1 ms* foot-force peak
   exceeds 3× body weight. Landings in this contact model spike to 4–7 BW for 1 ms, even when the 5 ms
   average is about 2.5 BW. The settling drop after reset alone reaches 2.2 BW. Any policy that stepped was terminated: this is the 81% "hw stops" at 20M.
2. **Blue Bot cannot stand on one foot statically.** It has no ankle roll, and its hip-roll inward limit is 13.4°.
   With the stance sole flat, the CoM gets no closer than 50 mm to the sole centre, while the sole half-width is 32.5 mm.
   Steps must be dynamic: a sideways rock of about 3° with a fast swing of about 0.2 s. v1's 0.8 s clock and per-term rewards
   asked for a quasi-static gait that this robot cannot perform.
3. **The gait metrics were wrong.**
   - The settling drop counted as 2 touchdowns plus 1 "alternating step".
   - Slip was the sampled speed of one box corner. Edge rocking read as slip (2.6× too high), and sliding within a 20 ms step was missed.
   - v2's `GaitTracker` corrects these. A real step needs lift-off, at least 60 ms in the air, at least 5 mm sole clearance and a reloaded foot. Slip is the displacement of the material contact point, within 7% of the true value in a rigid-slide test.
4. Standing still was a safe local optimum: alive × exp(−29 penalties) with std-0.10 exploration.

## The stepping reference (`models/v2/stepping_reference.json`)
- **Parametric joint-space gait** (`blue_bot_rl/v2/reference.py`):
  - a common hip-roll sway;
  - swing-leg lift via 2-link IK on Blue Bot's own thigh (80.75 mm) and shin (98.25 mm);
  - the sole kept parallel to the torso;
  - a stride for forward walking.
- **Limits:** clipped to the symmetric training limits, which are never wider than the verified limits. Knees stay ≥ 0.
- **Symmetry:** mirror-consistent, i.e. ref(φ+½) = M·ref(φ).
- **Parameters found by dynamic search** (`scripts/v2_reference_search.py`): gravity, contact and the full v1 servo model,
  1,680 candidates, run open loop.
- **Result:** period 0.51 s, 3.3° sway, 8.6 mm ankle lift.

Validation (20 seeds × 20 s, stepping in place, zero residual):

| survival | falls / stops | alt steps/s | alt share | step clearance | max tilt | impact (5 ms / raw) | slip | leg contact |
|---|---|---|---|---|---|---|---|---|
| 100% | 0 / 0 | 3.59 (min 3.55) | 1.00 | 13.6 mm (min 5.7) | 8.6° | 2.51 / 2.72 BW | 0.008 m/s | none |

- **At 0.05 m/s (open loop):** 0.053 m/s forward, 100% survival.
- **Robustness:** still steps with two-step action delay, 19 ms latency, kp ×0.7 or ×1.3, armature 1e-3, and stall torque ×0.85.

## v2 training design
- **Servo target:** `home + ref_amp·(ref(φ) − home) + 0.25 rad · lowpass(action)`. This is residual control in `blue_bot_rl/v2/env_v2.py`.
- **Actor observation** (physical-robot compatible): v1's 3-frame BNO055 gravity and gyro, the 8 servo angles and speeds, past actions,
  the command, the gait clock and the IMU heading, plus the reference offsets and amplitude (computed from the clock). Privileged state goes to the critic only.
- **Network:** Juan's / v1's asymmetric, mirror-symmetric actor-critic, randomly initialised.
- **Rewards** (`blue_bot_rl/v2/rewards_v2.py`): multiplicative.
  - Task terms: imitation, contact schedule, swing clearance, a bonus per real alternating touchdown, cycle-averaged speed tracking (0 when in place), upright.
  - Penalties: slip, lateral offset and velocity, yaw, tilt, leg collision, joint-limit proximity, servo load and overload, back-drive, impact, residual rate and size.
- **Curricula:** the command goes from in place to 0.05 m/s (in 0.1 steps of the target speed), then reliance is reduced.
  Imitation weight goes 1 → 0.2 and reference amplitude 1 → 0.5. Each decision is made after 20 episodes per worker at ≥ 80% success; falling back below 40% success undoes it.
- **Hardware stop:** the same 3 BW threshold as v1, applied to the 5 ms moving-average foot force.

## Commands
```bash
.venv/bin/python  scripts/v2_diagnose.py                 # Phase-1 diagnosis       -> results/v2/diagnosis.json
.venv/bin/python  scripts/v2_reference_search.py         # quick re-search + validate (~4 min); thorough: --random 400 --generations 16 (~11 min)
.venv/bin/python  scripts/v2_reference_search.py --validate-only
.venv/bin/mjpython scripts/v2_view_reference.py          # WATCH the scripted stepping (add --speed 0.05, --slow 0.25)
.venv/bin/python  scripts/v2_validate.py                 # 8 checks, must print ALL CHECKS PASSED
.venv/bin/python  scripts/v2_train.py --run-name smoke_v2_50k --timesteps 50000 --rollout 10240 --batch-size 2048 --check-finite
.venv/bin/python  scripts/v2_evaluate.py runs_v2/smoke_v2_50k     # policy vs reference, 0 and 0.05 m/s
.venv/bin/mjpython scripts/v2_play_policy.py runs_v2/smoke_v2_50k # WATCH the trained policy
.venv/bin/tensorboard --logdir runs_v2
```
Viewer keys: SPACE pause, R restart, S slow motion, F follow camera. The viewers need `mjpython` on macOS.

## Smoke test (50,000 steps, `runs_v2/smoke_v2_50k`)
- **Run health:** 17 s wall time (about 3,000 steps/s, 10 workers), no NaN/Inf, checkpoints at 25k and 50k.
- **Training episodes:** these run with stochastic exploration noise. Survival rose from 17% over the whole run to 42% in the last 20%; alternating steps were about 2.8/s.
- **Held-out evaluation:** deterministic, 20 × 20 s per command. The policy equals the reference so far (|residual| ≈ 0.003 rad):
  - 100% survival at both commands;
  - 71 alternating steps per episode;
  - 12–13 mm clearance;
  - 0.049 m/s at the 0.05 command;
  - no collisions.
- **What it shows:** the pipeline works. It is far too short to learn feedback, so the curricula have not advanced yet.

## Next step (recommended, not started)
- **Run:** `scripts/v2_train.py --run-name walk_v2_5m --timesteps 5000000`, about 30–40 min at the measured throughput.
- **Ready to continue when:**
  - training-episode survival is ≥ 90% under exploration noise;
  - `curriculum/speed_level` reaches 1.0;
  - `curriculum/ref_amp` has started to decrease;
  - the held-out evaluation at 0.05 m/s shows 0 falls, ≥ 3 alternating steps/s and ≥ 8 mm clearance.
- **If yes:** continue with `--resume` for another 5–10M steps while reliance decreases.
- **After that:** add a randomized-physics stage for the sim-to-real gap.
