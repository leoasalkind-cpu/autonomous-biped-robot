# v19_sess_v50_8_friction_steangth_7200k: v50_8_friction_steangth (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v50_8_friction_steangth. Bundle sha256 e67d9838a2eefec4ba1f7b803ee07c8de7668992decb7d547e8864f9ed07542c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v50_8_friction_steangth_7200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v50_8_friction_steangth_7200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

