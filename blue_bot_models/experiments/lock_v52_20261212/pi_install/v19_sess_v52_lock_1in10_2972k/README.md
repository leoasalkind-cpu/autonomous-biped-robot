# v19_sess_v52_lock_1in10_2972k: v52_lock_1in10 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v52_lock_1in10. Bundle sha256 0d3067ed04d0401a269dce3c266c254d33c35718834d9c29113290b3a2ffe30b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.7e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v52_lock_1in10_2972k ...`).
3. Agent: `"walker_bundle": "v19_sess_v52_lock_1in10_2972k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v52_lock_1in10 (g1_2972k) | nominal | 30/32 | 29 | 28 | 28 | **27/32** |
| v52_lock_1in10 (g1_2972k) | weakR | 29/32 | 28 | 27 | 27 | **27/32** |
| parent v50_6 g1_19200k (V51 start) | nominal | 30/32 | 30 | 28 | 28 | **28/32** |
| parent v50_6 g1_19200k (V51 start) | weakR | 29/32 | 28 | 28 | 28 | **28/32** |
