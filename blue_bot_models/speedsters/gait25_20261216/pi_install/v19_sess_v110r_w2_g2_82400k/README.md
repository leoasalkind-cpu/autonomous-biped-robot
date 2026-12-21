# v19_sess_v110r_w2_g2_82400k: v110r (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v110r. Bundle sha256 61fa01227e6c837a57b2e743ccc046cfc43ab702475dba47b0c19fd176c7a1f0. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v110r_w2_g2_82400k ...`).
3. Agent: `"walker_bundle": "v19_sess_v110r_w2_g2_82400k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

