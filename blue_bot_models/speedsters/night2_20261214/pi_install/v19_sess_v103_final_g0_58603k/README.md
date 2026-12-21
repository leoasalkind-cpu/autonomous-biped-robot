# v19_sess_v103_final_g0_58603k: v103 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v103. Bundle sha256 551e0b61a381f4a08576758be83f5c7f8523077efe5ac44e180fd58695b85199. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v103_final_g0_58603k ...`).
3. Agent: `"walker_bundle": "v19_sess_v103_final_g0_58603k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

