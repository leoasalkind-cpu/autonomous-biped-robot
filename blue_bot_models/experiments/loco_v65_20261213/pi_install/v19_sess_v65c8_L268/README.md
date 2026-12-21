# v19_sess_v65c8_L268: v19_sess_v65c8_L268 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c8_L268. Bundle sha256 2e1d2c98f9f287017b1c2f8dbdf1bce971e6ed7f563dee20b210e563b2390109. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c8_L268 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c8_L268"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

