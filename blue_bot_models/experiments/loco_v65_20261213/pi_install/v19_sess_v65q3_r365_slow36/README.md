# v19_sess_v65q3_r365_slow36: v19_sess_v65q3_r365_slow36 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65q3_r365_slow36. Bundle sha256 dbf424633590538a2f163d2f34676261e3fe1d5516a8065218ab120c3ba0884c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65q3_r365_slow36"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

