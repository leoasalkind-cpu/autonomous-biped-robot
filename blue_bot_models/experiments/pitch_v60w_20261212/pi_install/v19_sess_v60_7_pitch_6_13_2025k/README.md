# v19_sess_v60_7_pitch_6_13_2025k: v60_7_pitch_6_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_7_pitch_6_13. Bundle sha256 4333a83dfeef9f3692c60eea7e2c89a94b03864a582a8bcd081edfdbd453201c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_7_pitch_6_13_2025k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_7_pitch_6_13_2025k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_7_pitch_6_13 (g0_2025k) | nominal | 25/32 | 24 | 24 | 24 | **24/32** |
| v60_7_pitch_6_13 (g0_2025k) | weakR | 26/32 | 24 | 24 | 23 | **23/32** |
| parent w6000k checkpoint_6000k | nominal | 27/32 | 26 | 26 | 26 | **26/32** |
| parent w6000k checkpoint_6000k | weakR | 26/32 | 24 | 24 | 23 | **23/32** |
