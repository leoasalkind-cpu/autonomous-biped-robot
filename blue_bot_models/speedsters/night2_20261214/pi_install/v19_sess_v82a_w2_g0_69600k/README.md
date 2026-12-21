# v19_sess_v82a_w2_g0_69600k: v82a (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v82a. Bundle sha256 301870c27fc4790944e0c8e40d61bf7000a1dc354e3dc1f28593d8f6dfa2ef99. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v82a_w2_g0_69600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v82a_w2_g0_69600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

