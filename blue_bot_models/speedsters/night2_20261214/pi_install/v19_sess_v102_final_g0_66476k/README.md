# v19_sess_v102_final_g0_66476k: v102 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v102. Bundle sha256 e95e630c04177e53e100d731724b86b46158d7866ec2f4071cc2a17fdb22c2ff. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v102_final_g0_66476k ...`).
3. Agent: `"walker_bundle": "v19_sess_v102_final_g0_66476k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

