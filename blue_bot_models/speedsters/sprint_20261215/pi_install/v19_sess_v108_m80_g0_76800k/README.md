# v19_sess_v108_m80_g0_76800k: v108 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v108. Bundle sha256 0de9136966e3dcd16a95b50cd5df897a4374bc936edd7dd48e5772f641daa24c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v108_m80_g0_76800k ...`).
3. Agent: `"walker_bundle": "v19_sess_v108_m80_g0_76800k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

