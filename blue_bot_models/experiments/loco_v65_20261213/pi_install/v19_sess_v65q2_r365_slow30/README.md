# v19_sess_v65q2_r365_slow30: v19_sess_v65q2_r365_slow30 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65q2_r365_slow30. Bundle sha256 426f095d5842db4890c4147ee5a87f4ac930260fed1d93af23ba59a0f92a4c51. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65q2_r365_slow30"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

