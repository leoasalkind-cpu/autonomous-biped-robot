# Blue Bot RL: Mac training package

**Simulation only.** Nothing here opens a serial port or talks to the robot or its dashboard.
The policy starts from **random weights**; this package contains no pretrained weights, Juan's or any other.

## What's inside
| Path | What |
|---|---|
| `models/blue_bot_rl.xml` | MuJoCo training model (Blue Bot geometry, verified joint ranges, inter-leg collision groups, `home` crouch) |
| `models/blue_bot_mujoco_calibration_model_verified.json` | Verified servo calibration (servo ID ↔ joint, signs, permitted ranges with 3° margins) |
| `models/source/blue_bot_juan_physical_limits.xml` | Source model the training model was built from |
| `models/build_info.json` | SHA-256 of all three; `validate_model.py` checks them |
| `blue_bot_rl/`, `scripts/` | Environment, rewards, PPO setup, validation, training, evaluation |
| `blue_bot_rl/config.py` | Every setting (each run saves its own `config.json`) |
| `requirements-mac.txt` | Python dependencies |
| `results/pi_*.json` | Validation and smoke reports from the Pi, for comparison |

All paths are relative to this folder, so unzip it anywhere.

**Armature** stays at the model's **5×10⁻⁵ kg·m²** on all 8 joints: `config.robot.armature = 0` means "use the model's value", and validation check 8 enforces it. To test Juan's 0.001 later, run a separate experiment with `--robot armature=0.001` added to a `train.py` command, under a different `--run-name`.

## Steps
```bash
unzip blue_bot_rl_mac.zip && cd blue_bot_rl_mac
bash run_mac.sh setup          # Python 3.10-3.13 venv in .venv (~1 GB with torch)
bash run_mac.sh validate       # must end with: ALL CHECKS PASSED (8 checks)
bash run_mac.sh smoke          # 10,000 PPO steps, checks every value is finite (~1-3 min)
bash run_mac.sh train          # 250,000 PPO steps (roughly 10-40 min depending on the Mac)
bash run_mac.sh evaluate walk_250k
bash run_mac.sh tensorboard    # then open http://localhost:6006
```
The exact Python commands behind `smoke` and `train`:
```bash
.venv/bin/python scripts/train.py --run-name smoke_10k --stage walk --timesteps 10000 --n-envs 8 \
  --rollout 2048 --batch-size 512 --checkpoint-every 5000 --eval-every 5000 --eval-episodes 2 --check-finite
.venv/bin/python scripts/train.py --run-name walk_250k --stage walk --timesteps 250000 --n-envs 8 \
  --rollout 8192 --batch-size 2048 --checkpoint-every 25000 --eval-every 25000 --eval-episodes 5
```
`N_ENVS=<n> bash run_mac.sh train` sets the number of parallel simulations (default: CPU cores, at most 10).

## What each run writes (`runs/<name>/`)
- **Checkpoints:** `checkpoints/blue_bot_<steps>_steps.zip` and `checkpoints/blue_bot_vecnormalize_<steps>_steps.pkl`, every `--checkpoint-every` steps.
- **TensorBoard logs:** `PPO_1/events.*`. Two groups of charts:
  - `episodes/*`: survival rate, fall and hardware-stop rates, forward distance and speed, alternating steps, slip, leg collisions, clipping, minimum knee angle.
  - `blue_bot/*`: per-step tracking, step gate, torques and other averages, plus `train/*` losses.
- **Models:** `final_model.zip` and `vecnormalize.pkl`; `best_model.zip` and `evaluations.npz` from periodic deterministic evaluation.
- **Training statistics:** `training_summary.json` covers the whole run and its last 20% of episodes; `episodes.jsonl` has one line per training episode.
- **Run records:** `config.json`, `run_info.json` and `command.json`, enough to reproduce the run:
  - `run_info.json` holds the seed, the hash of the initial (random) weights, the armature actually used and the package versions.
- **Evaluation:** `evaluation_0.05mps.json`, written by `evaluate.py`.

**How to read the statistics:**
- **Survival:** the share of episodes that end at the time limit, not by falling or by a hardware limit (impact above 3× body weight, a joint forced past servo speed, or legs overlapping more than 4 mm).
- **Alternating steps:** touchdowns whose foot differs from the previous touchdown's. Shuffling one foot, or both feet landing together, doesn't count.
- **Forward distance:** measured along the start heading.
- **Foot slip:** horizontal travel of each foot while it's loaded, and per metre walked.
- **Collisions:** episodes with leg-to-leg contact, the share of steps in contact, and the deepest overlap.

## What to expect
250,000 steps is short for learning to walk from scratch (Juan's stages run for tens of millions of steps). Use it to check that learning is moving the right way: survival, episode length and alternating steps should rise, with no NaNs. For the real stage-1 run, follow `README.md` (for example `--timesteps 10000000` with the default 36,864-sample updates). Move to the `speed` stage only after evaluation shows 0 falls, at least 90% alternating touchdowns and no leg contacts.

## Not measured on Blue Bot yet
Servo armature, real mass and centre of mass, servo gains and delay, BNO055 mounting and floor friction. See `README.md`.
