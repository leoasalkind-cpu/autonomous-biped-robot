# v19_sess_v65c1_S643: v19_sess_v65c1_S643 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c1_S643. Bundle sha256 d4abacad4568fa5fe2121b269b0a56f2bafe9f0c58351a8ebd7be594e1d2d704. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c1_S643 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c1_S643"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

