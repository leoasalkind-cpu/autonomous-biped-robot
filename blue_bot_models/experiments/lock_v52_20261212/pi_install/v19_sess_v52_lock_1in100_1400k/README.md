# v19_sess_v52_lock_1in100_1400k: v52_lock_1in100 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v52_lock_1in100. Bundle sha256 f1df048a373923817a52e476b70a1babcede8cf37a2143c2033fdc71e61f3e63. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v52_lock_1in100_1400k ...`).
3. Agent: `"walker_bundle": "v19_sess_v52_lock_1in100_1400k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v52_lock_1in100 (g0_1400k) | nominal | 28/32 | 28 | 28 | 28 | **28/32** |
| v52_lock_1in100 (g0_1400k) | weakR | 28/32 | 27 | 27 | 27 | **27/32** |
| parent v50_6 g1_19200k (V51 start) | nominal | 30/32 | 30 | 28 | 28 | **28/32** |
| parent v50_6 g1_19200k (V51 start) | weakR | 29/32 | 28 | 28 | 28 | **28/32** |
