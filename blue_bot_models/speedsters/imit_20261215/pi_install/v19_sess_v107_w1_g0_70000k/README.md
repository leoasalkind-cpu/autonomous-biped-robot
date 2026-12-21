# v19_sess_v107_w1_g0_70000k: v107 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v107. Bundle sha256 ae88bda8395214cc041b8c3b368d48ff59281994f5f4a7cbfa054cf2f9e528e6. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v107_w1_g0_70000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v107_w1_g0_70000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

