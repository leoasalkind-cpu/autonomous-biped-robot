# v19_sess_v65c2_R365: v19_sess_v65c2_R365 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c2_R365. Bundle sha256 57f49113514d8daca269b4cd6823b1965c6fab4ce261a565a85dd23467defc69. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c2_R365 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c2_R365"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

