# v19_sess_v65q_v602_v3_slowturn: v19_sess_v65q_v602_v3_slowturn (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65q_v602_v3_slowturn. Bundle sha256 aff0f0af4ad03a38ad2acaf44783a78a53534a1c425e369befb029bf0a81fb38. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn ...`).
3. Agent: `"walker_bundle": "v19_sess_v65q_v602_v3_slowturn"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

