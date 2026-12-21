# v19_sess_v109s_w1_g0_75200k: v109s (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v109s. Bundle sha256 2f8905d8981aa5c3886f559bd3de2b6057e7f02bb7b5196c84e0c15a5284506c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v109s_w1_g0_75200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v109s_w1_g0_75200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

