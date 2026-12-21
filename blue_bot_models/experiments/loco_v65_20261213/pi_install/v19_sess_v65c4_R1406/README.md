# v19_sess_v65c4_R1406: v19_sess_v65c4_R1406 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c4_R1406. Bundle sha256 651e65a2a4043dc517ad41539bbb6f8f737795db61513aa3f9a02c0f8f3e63b2. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c4_R1406 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c4_R1406"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

