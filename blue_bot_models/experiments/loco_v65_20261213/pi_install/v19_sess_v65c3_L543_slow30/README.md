# v19_sess_v65c3_L543_slow30: v19_sess_v65c3_L543_slow30 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c3_L543_slow30. Bundle sha256 f350b2de30dac5036538226f4ff9cda8f5eb02e5f7f345fda3f8fdce59bb6302. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c3_L543_slow30 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c3_L543_slow30"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

