# v19_sess_v81_w1_g0_50800k: v81 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v81. Bundle sha256 e1043ec8d1a61d5e672b2fcd8d4fafb692404ff4c4bbd2ad9abd1506ff4d92db. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v81_w1_g0_50800k ...`).
3. Agent: `"walker_bundle": "v19_sess_v81_w1_g0_50800k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

