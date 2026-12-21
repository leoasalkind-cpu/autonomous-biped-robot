# v19_sess_v82a_w1_g0_63600k: v82a (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82a. Bundle sha256 227ffa5d4b3f1da1da3b64801bf990c65d7d2cbbc8d95a21ad88efd6180e6d02. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82a_w1_g0_63600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82a_w1_g0_63600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

