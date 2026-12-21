# v19_sess_v80_final_g4_42905k: v80 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v80. Bundle sha256 6492b51cb4cd322620c1debbb704a01c15d11d740f74f5effac4f0ccb7fa8ede. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v80_final_g4_42905k ...`).
3. Agent: `"walker_bundle": "v19_sess_v80_final_g4_42905k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

