# v19_sess_v65c5_R700_slow36: v19_sess_v65c5_R700_slow36 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v65c5_R700_slow36. Bundle sha256 3ee48fc32e41217687d0af22867bf010fb84b138fd5b6e5c79011dec894db86b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.3e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v65c5_R700_slow36 ...`).
3. Agent: `"walker_bundle": "v19_sess_v65c5_R700_slow36"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

