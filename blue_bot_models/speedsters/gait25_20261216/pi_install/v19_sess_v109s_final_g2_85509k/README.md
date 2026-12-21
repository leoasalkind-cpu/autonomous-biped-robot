# v19_sess_v109s_final_g2_85509k: v109s (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v109s. Bundle sha256 fef98fbe2dc8ca1f8b62e0207e65720239688b31a9c480725d8587d77094424f. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v109s_final_g2_85509k ...`).
3. Agent: `"walker_bundle": "v19_sess_v109s_final_g2_85509k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

