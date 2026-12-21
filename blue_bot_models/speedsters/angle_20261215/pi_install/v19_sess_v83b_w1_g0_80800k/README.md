# v19_sess_v83b_w1_g0_80800k: v83b (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v83b. Bundle sha256 a3a7a73636c5a202c72ca57a25ceb2b05643b0f57a092bc6209bc58be4f6fb60. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v83b_w1_g0_80800k ...`).
3. Agent: `"walker_bundle": "v19_sess_v83b_w1_g0_80800k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

