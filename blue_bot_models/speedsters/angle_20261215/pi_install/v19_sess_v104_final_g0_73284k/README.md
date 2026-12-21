# v19_sess_v104_final_g0_73284k: v104 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v104. Bundle sha256 f954a80179f5f0c325236f3f42189a42d4ad57c1087f7de3abb3683a0a6e2899. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v104_final_g0_73284k ...`).
3. Agent: `"walker_bundle": "v19_sess_v104_final_g0_73284k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

