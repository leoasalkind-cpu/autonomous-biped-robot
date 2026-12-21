# v19_sess_v81_final_g1_64414k: v81 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v81. Bundle sha256 1adac0c287e051afb9e1dcd6dd6cbea91a9ad4330f2da6f13ae2f2c430d19768. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v81_final_g1_64414k ...`).
3. Agent: `"walker_bundle": "v19_sess_v81_final_g1_64414k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

