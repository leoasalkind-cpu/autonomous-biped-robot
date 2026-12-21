# v19_sess_v113_w1_g0_81200k: v113 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v113. Bundle sha256 b9ce220eb1107093e262d0c746e704664d9afcfa8f8dce1ef0c0f64a9c8baaab. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v113_w1_g0_81200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v113_w1_g0_81200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

