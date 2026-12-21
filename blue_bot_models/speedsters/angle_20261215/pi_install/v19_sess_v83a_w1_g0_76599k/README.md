# v19_sess_v83a_w1_g0_76599k: v83a (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v83a. Bundle sha256 b67627eeb7a3f160847b7bce14e374cbf9cdbd6a37f8135fba6c2a974783a819. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v83a_w1_g0_76599k ...`).
3. Agent: `"walker_bundle": "v19_sess_v83a_w1_g0_76599k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

