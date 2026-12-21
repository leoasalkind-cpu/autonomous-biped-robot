# v19_sess_v81_w2_g1_58000k: v81 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v81. Bundle sha256 5f9835bd03bb60d5bf68fe0e25f8f4b91a3b8adb9b1673026cb93ba9f00d352b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.4e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v81_w2_g1_58000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v81_w2_g1_58000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

