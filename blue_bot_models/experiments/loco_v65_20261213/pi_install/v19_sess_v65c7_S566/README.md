# v19_sess_v65c7_S566: v19_sess_v65c7_S566 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c7_S566. Bundle sha256 ff1d7f537361aadb256db3d6e91e34312ef3b8f7171b28c138f3a2ec288e4c47. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c7_S566 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c7_S566"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

