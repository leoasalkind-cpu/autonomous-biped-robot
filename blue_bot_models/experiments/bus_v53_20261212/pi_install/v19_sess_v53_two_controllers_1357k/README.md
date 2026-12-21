# v19_sess_v53_two_controllers_1357k: v53_two_controllers (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v53_two_controllers. Bundle sha256 fc9486d7aee7523a7612aefc7f51515082d8f392c0d6ca8f5e8133a610e49cc0. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v53_two_controllers_1357k ...`).
3. Agent: `"walker_bundle": "v19_sess_v53_two_controllers_1357k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v53_two_controllers (g2_1357k) | nominal | 28/32 | 28 | 28 | 28 | **28/32** |
| v53_two_controllers (g2_1357k) | weakR | 28/32 | 26 | 26 | 26 | **26/32** |
| parent v52_lock_off g2_2187k | nominal | 30/32 | 29 | 29 | 29 | **29/32** |
| parent v52_lock_off g2_2187k | weakR | 28/32 | 28 | 28 | 27 | **27/32** |
