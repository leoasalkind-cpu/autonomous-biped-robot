# v19_sess_v61_1_pitch_6_13_1000k: v61_1_pitch_6_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of v19_sess_w6000k (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the TURN network replaced by (walk = w6000k checkpoint_6000k) v61_1_pitch_6_13. Bundle sha256 8dfe5a7730a8b02c3380966d2d9db1ab4cd6dd19095af7ee59a15382fb8e36f5. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v61_1_pitch_6_13_1000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v61_1_pitch_6_13_1000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

