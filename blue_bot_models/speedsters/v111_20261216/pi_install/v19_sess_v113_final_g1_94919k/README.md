# v19_sess_v113_final_g1_94919k: v113 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v113. Bundle sha256 62d4539b6205284109f928bb56312a747e9053e3ee6d16dfd649de53c492709b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v113_final_g1_94919k ...`).
3. Agent: `"walker_bundle": "v19_sess_v113_final_g1_94919k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

