# v19_sess_v80_w2_g3_20400k: v80 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v80. Bundle sha256 4a2d0b0f98382448469c0b29b6f2bb9cfa7ab3e624ee23deccf4e76c877071c0. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v80_w2_g3_20400k ...`).
3. Agent: `"walker_bundle": "v19_sess_v80_w2_g3_20400k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

