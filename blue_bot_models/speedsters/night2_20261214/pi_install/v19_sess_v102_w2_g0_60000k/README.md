# v19_sess_v102_w2_g0_60000k: v102 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v102. Bundle sha256 0330bfc71e6b1c48ee5e2c6072cc2cf7db3d932e0077f56474b3736438c8b054. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v102_w2_g0_60000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v102_w2_g0_60000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

