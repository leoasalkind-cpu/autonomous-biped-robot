# Speedsters: V80 and V100 (12-13 night run, simulation only)

Goal for next week: 10 cm/s on the real robot. V60.2 walks about 5 cm/s today. Two lineages train side by side for 12 hours, both starting from exactly V60.2 g1_2162k (sha256 c813b117d5f9). Each lineage is reviewed every 3 hours.

| lineage | what it learns | reward |
|---|---|---|
| **V80** precise fast walker | 1. Forward pitch exactly 10°, 9–11° at all times.<br>2. Foot lift never below V60.2's, no upper limit.<br>3. Speed target +20% every 3 h. | V60.2's own reward (V66 env) plus three extreme terms:<br>• Pitch cost: zero at 10°, 2λ at 9 or 11°, 52λ at 8 or 12°, 202λ at 7 or 13°, per tick from 3 s on.<br>• Lift floor per foot against V60.2's mean lift and apex on the same surface.<br>• Speed target V60.2 × 1.2^stage, with stages 0–3. |
| **V100** runner | Run as fast as possible without falling. | Pays forward speed (uncapped) and staying up.<br>Penalizes falling, plus a speed target that keeps rising. |

λ = 0.578 is V60.2's typical walking reward per tick.

Both lineages keep the same physics, the measured Pi servo bus, surface randomization (rug and friction), and the Pi floor tilt rule as the stop condition. The Pi safety limits are not weakened. Policy inputs and outputs are unchanged, so the bundles use the V60.2 / V66 session format with walk_v_cmd 0.025.

## Files

| file | purpose |
|---|---|
| `speed.py` | Shared environment and reward for both lineages. Reward settings live in `runs/<arm>/reward_cfg.json` and are reloaded at every episode, so a review can change them without stopping training. |
| `measure_speed.py` | V60.2 in both environments: speed per surface and the size of every reward term. Writes `results/baseline_speed.json`. |
| `train_speed.py` | PPO trainer for one lineage. |
| `orchestrate_speed.py` | Runs the night: both trainers, a 3-hourly evaluation in the Pi harness, V80 speed stages, V100 target raises every 30 min, crash restarts, `control.json` commands, and the final evaluation. Ends by calling `prep_speed.py`. |
| `prep_speed.py` | Builds a Pi bundle for every evaluated checkpoint and runs a stop/restart check on the simulated rug. Writes `COMMANDS_SPEED.md` and the Desktop zip. |
| `wait_review.sh` | Review hook: waits for `results/window_<k>.done` or for the controller to exit. |

Outputs:
- `REPORT_SPEED.md`
- `results/window_<k>.json` and `results/final.json`
- `orchestrator.log`
- `logs/<arm>_g<gen>.log`, with training statistics every 50k steps

## Manual control during the run

To restart a lineage, add a command to `control.json`. Each `id` runs once.

```json
{"cmds": [{"id": 1, "arm": "v80", "action": "restart", "from": "latest", "ppo": {"lr": 5e-5}, "why": "review 1"}]}
```

To change a reward weight, edit `runs/<arm>/reward_cfg.json` with `speed.write_cfg`. This keeps a history inside the file.
