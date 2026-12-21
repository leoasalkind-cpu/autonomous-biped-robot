# v19_sess_v65c3_R232_slow30: v19_sess_v65c3_R232_slow30 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c3_R232_slow30. Bundle sha256 4dd6fcf55e627ca3cbc01340709de868eff540cebb08a32e87ad9918d81d9a0c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c3_R232_slow30 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c3_R232_slow30"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

