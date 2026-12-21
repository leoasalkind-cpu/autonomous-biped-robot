# v19_sess_v67_2b_T887: v19_sess_v67_2b_T887 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v67_2b_T887. Bundle sha256 3c938f31b8d30eaa7b003143fa9d646092c40595c9b625a6d5c5ec8b31f005a4. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v67_2b_T887 ...`).
3. Agent: `"walker_bundle": "v19_sess_v67_2b_T887"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

