# v19_sess_v65c1_L804: v19_sess_v65c1_L804 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c1_L804. Bundle sha256 8c8c9bf1c95e47fca459c4ca229d31caf9ff45333ff72fd2282d6143afa3de57. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.5e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c1_L804 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c1_L804"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

