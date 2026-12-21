# v19_sess_v67_2c_T1475: v19_sess_v67_2c_T1475 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v67_2c_T1475. Bundle sha256 46983deda88fd57a265ddad15c4122598f05fdf105f9805a06cc22539c323698. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 ...`).
3. Agent: `"walker_bundle": "v19_sess_v67_2c_T1475"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

