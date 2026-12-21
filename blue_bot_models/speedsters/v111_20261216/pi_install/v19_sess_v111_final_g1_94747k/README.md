# v19_sess_v111_final_g1_94747k: v111 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v111. Bundle sha256 239a67bf21f698fb3438b4e838f647891647bad43e88c0173dd68498324cd22d. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v111_final_g1_94747k ...`).
3. Agent: `"walker_bundle": "v19_sess_v111_final_g1_94747k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

