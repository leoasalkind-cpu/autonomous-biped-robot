# v19_sess_v112_final_g0_95479k: v112 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v112. Bundle sha256 875b6577b39ddc5c1d74f4bcce3024f86ae34e148246265d70853e723e974470. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v112_final_g0_95479k ...`).
3. Agent: `"walker_bundle": "v19_sess_v112_final_g0_95479k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

