# v19_sess_v110s_final_g2_82715k: v110s (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v110s. Bundle sha256 29b9219abc8a77b8f62bf5d315e71dab1737737f69e704309a2351346b670a5a. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v110s_final_g2_82715k ...`).
3. Agent: `"walker_bundle": "v19_sess_v110s_final_g2_82715k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

