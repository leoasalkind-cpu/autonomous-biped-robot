# v19_sess_v113_w2_g1_86800k: v113 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v113. Bundle sha256 9b68321ea7f0f5c99b7a4e03bf5fe3f13cee68e5e26e0afc8899e0af171c4bac. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v113_w2_g1_86800k ...`).
3. Agent: `"walker_bundle": "v19_sess_v113_w2_g1_86800k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

