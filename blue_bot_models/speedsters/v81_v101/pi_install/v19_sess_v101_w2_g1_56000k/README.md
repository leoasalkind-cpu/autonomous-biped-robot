# v19_sess_v101_w2_g1_56000k: v101 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v101. Bundle sha256 045e7bfb1fa09c502d24f06de4c7419042689632d4e8e7eea80f8bcd55a74270. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v101_w2_g1_56000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v101_w2_g1_56000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

