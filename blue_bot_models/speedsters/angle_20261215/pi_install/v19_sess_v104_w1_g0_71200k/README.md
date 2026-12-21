# v19_sess_v104_w1_g0_71200k: v104 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v104. Bundle sha256 6d3d6f30a267e8861943f827daec82d001e17c0b7852f952a31aa0b47257f3f0. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v104_w1_g0_71200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v104_w1_g0_71200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

