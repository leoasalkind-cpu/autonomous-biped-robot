# v19_sess_v67_3S_441: v19_sess_v67_3S_441 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v67_3S_441. Bundle sha256 7fbb02e2dc0156818983694f7c1919b0f2165bf78225b9471d31f6e312cd3496. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v67_3S_441 ...`).
3. Agent: `"walker_bundle": "v19_sess_v67_3S_441"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

## Stop hold authority k_post 0.6 (differs from deployed bundles)

This bundle's controller.json sets handoff.k_post = 0.6 (deployed bundles: 0.15). After a stop, the stop network keeps 60 % authority during the standing hold instead of 15 %, so it can actively correct the standing lean. Same Pi code (bluebot_deploy/stop.py reads the value from the bundle); all safety stops and watchdogs are unchanged. Test it after the k_post 0.15 bundles.
