# v19_sess_v82b_final_g0_75949k: v82b (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82b. Bundle sha256 4fc42d0d77591a63cb8e44492be06265724d0dff080be4b04a91fcccadc0e63e. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82b_final_g0_75949k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82b_final_g0_75949k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

