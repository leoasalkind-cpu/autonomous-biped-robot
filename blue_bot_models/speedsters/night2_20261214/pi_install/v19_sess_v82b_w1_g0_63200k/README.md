# v19_sess_v82b_w1_g0_63200k: v82b (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82b. Bundle sha256 677303f00420828a755a3b8c659d88939103517e1b63df60c58598661d2baffb. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82b_w1_g0_63200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82b_w1_g0_63200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

