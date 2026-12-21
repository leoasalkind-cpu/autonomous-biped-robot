# v19_sess_v67_2a_T1391: v19_sess_v67_2a_T1391 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v19_sess_v67_2a_T1391. Bundle sha256 6ede3aef3e65069ca20168067440c4ac5f2dd221902f844ce65d1dd5e3b77c4e. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 ...`).
3. Agent: `"walker_bundle": "v19_sess_v67_2a_T1391"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

