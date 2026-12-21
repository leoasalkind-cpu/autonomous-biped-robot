# v19_sess_v82a_final_g0_76034k: v82a (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82a. Bundle sha256 318506870232a9cf9f9e1c1b86cecf47998fff65d60816b06bfe1a8a94c11415. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82a_final_g0_76034k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82a_final_g0_76034k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

