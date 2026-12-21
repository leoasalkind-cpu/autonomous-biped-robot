# v19_sess_v110s_w1_g0_77600k: v110s (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v110s. Bundle sha256 9bcd42ed5f031eb58a90ba92bcc9e3a44366d209c792d1d0cfcb18c95b3c00d6. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v110s_w1_g0_77600k ...`).
3. Agent: `"walker_bundle": "v19_sess_v110s_w1_g0_77600k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

