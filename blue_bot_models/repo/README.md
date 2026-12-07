# Blue Bot RL: learning to walk from scratch (MuJoCo + PPO)

**SIMULATION ONLY.** Nothing in this project opens `/dev/ttyUSB0`, talks to the servo dashboard or
sends anything to hardware. The policy is trained from **random weights**; no Juan weights are used.

The architecture and methodology are adapted from
[Juan learns to walk](https://github.com/Iva5858/juan_learns_to_walk) (Apache-2.0, see `NOTICE`):
asymmetric actor-critic PPO (Stable-Baselines3), actor 256-128-64 and critic 512-256-128 (ELU), a 50 Hz
policy with 8 joint-position actions (filtered offsets from a home crouch), 3 frames of IMU and servo
history for the actor and privileged state for the critic only. Other parts carried over:
- an actor that is mirror-symmetric by construction, with symmetric observation normalization;
- a hobby-servo model: PD control, a linear torque-speed curve, delay, gear slack and zero error;
- a multiplicative reward;
- separate curriculum stages.

## Layout

| Path | What |
|---|---|
| `blue_bot_rl/robot.py` | Robot description: physical joint order, verified servo-ID/MJCF mapping (checked against the calibration file), symmetric training limits, home pose, frames, servo constants |
| `blue_bot_rl/env.py` | Gymnasium environment (servo model, sensors, commands, randomization, curricula) |
| `blue_bot_rl/rewards.py` | Reward terms |
| `blue_bot_rl/config.py` | Every tunable number (saved per run as `config.json`) |
| `blue_bot_rl/policy.py`, `symmetry.py`, `training.py`, `callbacks.py` | PPO policy, mirror maps, PPO settings + stages, logging |
| `scripts/build_model.py` | Generates `models/blue_bot_rl.xml` from the bundled `models/source/blue_bot_juan_physical_limits.xml` (adds inter-leg collision groups + `home` keyframe; nothing else changes). `--refresh-from-pi` first re-copies the source model and calibration from their Pi originals |
| `scripts/package_mac.py`, `run_mac.sh`, `README_MAC.md` | Portable Mac package (`blue_bot_rl_mac.zip`) and its launcher |
| `scripts/validate_model.py` | Pre-training checks → `results/validation_report.json` |
| `scripts/smoke_test.py` | Small PPO run for the Pi → `runs/smoke_walk_*`, `results/smoke_report.json` |
| `scripts/train.py` | Full training, one stage per run (Mac / cloud) |
| `scripts/evaluate.py` | Walking metrics for a trained run |
| `models/` | Training MJCF, its source MJCF, the verified calibration and their SHA-256s (`build_info.json`). Every path is relative to this folder |

## Blue Bot specifics
- **Frames:** in the model, forward is −Y and up is +Z, so the robot's left is +X. All IMU and velocity quantities are converted to a robot frame (x forward, y left, z up).
- **Left/right names:** the MJCF `left_*` chain is the **physical right** leg. The names are kept. The policy uses physical order (L roll, L pitch, L knee, L ankle, R …), mapped onto the MJCF joints.
- **Training limits:**
  - Commands are clipped to the overlap of each joint's verified permitted range (3° margins included) with its mirror partner's. The verified ranges are asymmetric between the legs by up to 19°.
  - Knees are never commanded below 0°, so no hyperextension.
  - These limits are only ever narrower than the verified ranges. The MJCF joint ranges stay at the verified values.
- **Home crouch:** hip pitch −12°, knee +24°, ankle −12°, hip roll 0°.
  - Feet are flat to 0.0001°, and the weight splits 49.7% / 50.3% between them.
  - The centre of mass is 51.7 mm inside the support area, and the crouch holds for 2 s under the servo model.
  - The ankle is 10.8° inside its tightest safe limit. Juan's −22.9° ankle would sit past Blue's right-ankle limit.
- **Inter-leg collision:** the source model only had contact between the robot and the floor. The two legs now collide with each other, and with the floor, but not with themselves or the torso.
  - The reported **hip-to-hip collision** is the thigh covers touching (`left_thigh_cover_envelope` × `right_thigh_cover_envelope`). It needs at least 26.9° of combined inward hip roll.
  - Feet and shins collide earlier, from 16.4° combined.
  - Leg contact is penalised. An overlap deeper than 4 mm ends the episode as "broke".
- **Reward:** `(alive + tracking × step_gate × task) × exp(−penalties)`.
  - Tracking uses the speed error relative to the command.
  - The step gate pays in full only for real, alternating footsteps.
  - Validated: standing still at 0.05 m/s earns 1.1% of the walking reference. Being dragged forward at exactly the commanded speed earns 10.4% while it stays up, then it falls.
- **Servo model:** Hiwonder HTD-35H, 3.43 Nm stall and 5.8 rad/s no-load (published figures).
  - The gains (kp 15, kd 0.2) and delay ranges are Juan's values for the same servo model. They have **not been measured on Blue Bot**.
  - Even the first stage runs with a 30 ms command delay (10 ms latency plus one 20 ms step) and the 0.5 action smoothing.

## Validated on the Pi (2026-11-19)
- `scripts/validate_model.py`: **7/7 PASS**.
  - The models load.
  - All 8 joints are checked by geometry and by perturbation: servo ID, side, axis, direction, limits, and the action → actuator → joint mapping.
  - The home pose holds and both feet carry load.
  - Self-collision and knee settings are correct.
  - The actor sees no privileged data: its sensor readings and observation don't change when only privileged state is edited, and the policy ignores the privileged inputs.
  - Mirror symmetry is within 0.81 mm.
  - Standing still and sliding both score low.
- `scripts/smoke_test.py`: **PASS**. It runs 2 environments × 256 steps × 4 updates (batch 128, 2 epochs).
  - Observations, actions, rewards and losses stay finite, and the weights change.
  - A reloaded checkpoint gives the same action.
  - Two environments with the same seed produce identical results.
  - Speed is about 60 steps/s on the Pi.
- **Finding from the smoke test:** with Juan's initial exploration noise (log-std −1, std 0.37), Blue's box feet hit the 3× body-weight impact limit within 0.1 s. That ended 372 of 373 episodes, averaging 5.4 steps. The initial log-std is now **−2.3 (std 0.10)**: episodes average 184 steps, up to 667.

## Full training (Mac or cloud)
```bash
# copy the repo's simulation/ folder (or the whole repo) to the training machine, then:
cd simulation/blue_bot_rl
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # requirements-lock.txt = Pi versions
.venv/bin/python scripts/validate_model.py                            # must print ALL CHECKS PASSED
.venv/bin/python scripts/train.py --run-name walk_v1 --stage walk --timesteps 10000000
.venv/bin/python scripts/evaluate.py runs/walk_v1 --episodes 100 --speed 0.05 --seconds 10
```
`--n-envs` defaults to the core count. The other defaults follow Juan: 36,864 samples per update and batch 4096.
`tensorboard --logdir runs` shows the `blue_bot/*` charts: tracking, step gate, falls/broke, leg contacts, clipping and torque.

**Move to the next stage only when `walk` really walks.** That means:
- 0 falls and 0 hardware stops over 100 episodes;
- mean alternating touchdowns ≥ 0.9;
- forward distance close to 0.05 m/s × time;
- no leg contacts;
- minimum knee angle ≥ 0.

```bash
.venv/bin/python scripts/train.py --run-name speed_v1    --stage speed    --resume runs/walk_v1    --timesteps 20000000
.venv/bin/python scripts/train.py --run-name commands_v1 --stage commands --resume runs/speed_v1   --timesteps 20000000
.venv/bin/python scripts/train.py --run-name physics_v1  --stage physics  --resume runs/commands_v1 --timesteps 30000000
.venv/bin/python scripts/train.py --run-name pushes_v1   --stage pushes   --resume runs/physics_v1 --timesteps 30000000 --lr 1e-4
```

## Open inputs (not invented: confirm or measure)
1. **Servo armature (reflected rotor inertia).** The model has 5e-5 kg·m², and Juan uses 0.001 for the same servo; neither is measured. It strongly affects impacts: with 0.001, random-action episodes last about 5× longer. Override it with `--robot armature=0.001` if you decide to.
2. **Real mass and centre of mass of the built robot.** The model is 1.686 kg; randomisation spans roughly ±15%.
3. **Servo gains and delay on Blue Bot.** Fit them from logs, as Juan did with `replay.py`.
4. **BNO055 mounting on the torso.** The simulated IMU frame is the torso frame; `~/imu_axis_check.py` can confirm it.
5. **Floor friction and sole material.** Randomised 0.5–1.2.
