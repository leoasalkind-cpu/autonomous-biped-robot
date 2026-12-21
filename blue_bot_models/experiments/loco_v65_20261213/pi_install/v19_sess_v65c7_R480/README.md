# v19_sess_v65c7_R480: v19_sess_v65c7_R480 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c7_R480. Bundle sha256 690ca759ee08ab037d73cd6a659b80be73cadbce22d2253ca628697a139217a0. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c7_R480 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c7_R480"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

