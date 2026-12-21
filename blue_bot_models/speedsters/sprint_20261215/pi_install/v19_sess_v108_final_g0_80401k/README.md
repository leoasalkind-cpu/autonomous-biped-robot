# v19_sess_v108_final_g0_80401k: v108 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v108. Bundle sha256 6a8be8729eeac716fc2e2d6c94c7c18ea8f387b2a4ce4dfd44f18cde54cc08c9. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v108_final_g0_80401k ...`).
3. Agent: `"walker_bundle": "v19_sess_v108_final_g0_80401k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

