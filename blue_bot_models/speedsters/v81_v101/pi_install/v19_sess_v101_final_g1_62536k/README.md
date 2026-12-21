# v19_sess_v101_final_g1_62536k: v101 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v101. Bundle sha256 e8f81f0c6c22b0edeb5e3373cb59a39c20322cab1826462e4d2fe64e43972909. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.4e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v101_final_g1_62536k ...`).
3. Agent: `"walker_bundle": "v19_sess_v101_final_g1_62536k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

