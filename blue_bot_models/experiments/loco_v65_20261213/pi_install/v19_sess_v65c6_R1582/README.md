# v19_sess_v65c6_R1582: v19_sess_v65c6_R1582 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c6_R1582. Bundle sha256 209ff650e032d82c0915d7ea5e3b0778bde6d003ffa2f4d1200d422ad3931c33. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c6_R1582 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c6_R1582"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

