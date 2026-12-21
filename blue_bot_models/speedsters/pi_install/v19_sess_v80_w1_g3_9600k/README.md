# v19_sess_v80_w1_g3_9600k: v80 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v80. Bundle sha256 8e3a58f528734bc3afb7f95e32675a7847a1893f73a95d01b4c0ccd3cb741d21. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v80_w1_g3_9600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v80_w1_g3_9600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

