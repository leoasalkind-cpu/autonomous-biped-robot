# v19_sess_v61_2_pitch_8_13_1600k: v61_2_pitch_8_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of v19_sess_w6000k (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the TURN network replaced by (walk = w6000k checkpoint_6000k) v61_2_pitch_8_13. Bundle sha256 d9dd3c21dbf3a4ecf017c3e76e2e53924f3102e9dfb1aec482017fa2d2ecc8c3. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v61_2_pitch_8_13_1600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v61_2_pitch_8_13_1600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

