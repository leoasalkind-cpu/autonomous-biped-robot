# v19_sess_v109r_w2_g2_79600k: v109r (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v109r. Bundle sha256 a78b2b66cef793f0c904fbf73672edf5b2a1abd44fa7e48ce201c135488f8ee3. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v109r_w2_g2_79600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v109r_w2_g2_79600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

