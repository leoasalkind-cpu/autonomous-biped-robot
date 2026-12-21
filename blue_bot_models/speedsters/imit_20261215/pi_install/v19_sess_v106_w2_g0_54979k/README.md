# v19_sess_v106_w2_g0_54979k: v106 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v106. Bundle sha256 20d3398caaae515949793227cb39b6bdacc5b3f2aba48a51c6f29d8152b4c0a7. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v106_w2_g0_54979k ...`).
3. Agent: `"walker_bundle": "v19_sess_v106_w2_g0_54979k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

