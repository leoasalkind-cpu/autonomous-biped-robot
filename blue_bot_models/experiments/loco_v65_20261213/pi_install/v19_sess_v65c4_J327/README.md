# v19_sess_v65c4_J327: v19_sess_v65c4_J327 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c4_J327. Bundle sha256 9eec7b78b362d74a6a031c3f03ac8412cf3ac758e3e22efafd24bfd79273d634. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c4_J327 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c4_J327"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

