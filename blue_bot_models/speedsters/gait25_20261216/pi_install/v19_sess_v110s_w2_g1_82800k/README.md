# v19_sess_v110s_w2_g1_82800k: v110s (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v110s. Bundle sha256 bc07841791c3c60c327999fbb283d49954bb7ac91d5c987fa3f783898e012fd8. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v110s_w2_g1_82800k ...`).
3. Agent: `"walker_bundle": "v19_sess_v110s_w2_g1_82800k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

