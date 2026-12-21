# v19_sess_v100_w2_g4_19600k: v100 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v100. Bundle sha256 d0dde8f1a039c11e110a1aaf04fc1303f11d2034f7bfe93fa24a0008d50a7b4b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v100_w2_g4_19600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v100_w2_g4_19600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

