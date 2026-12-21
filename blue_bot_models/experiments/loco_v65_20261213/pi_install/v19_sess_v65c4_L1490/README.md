# v19_sess_v65c4_L1490: v19_sess_v65c4_L1490 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c4_L1490. Bundle sha256 f9907f362daa73c543a2b6c77c6ae4b81e1bb2dc4a7d0abf7c822ed913f3d121. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c4_L1490 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c4_L1490"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

