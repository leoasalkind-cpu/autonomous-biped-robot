# v19_sess_v82b_w2_g0_69200k: v82b (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82b. Bundle sha256 771201c557c10db0d56d97a83d3866bcc7ede51f798d0e2def818b46dad6e82b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82b_w2_g0_69200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82b_w2_g0_69200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

