# v19_sess_v65c8_R1454: v19_sess_v65c8_R1454 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c8_R1454. Bundle sha256 0c01da8ccb0fa544ecc209f0a7070f635bfe746533679b2cdbf1ce4f22502c2c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c8_R1454 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c8_R1454"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

