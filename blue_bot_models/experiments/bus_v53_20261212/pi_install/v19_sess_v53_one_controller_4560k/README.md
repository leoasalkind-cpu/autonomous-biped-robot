# v19_sess_v53_one_controller_4560k: v53_one_controller (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v53_one_controller. Bundle sha256 38cabe9e1346e5d41dfbcc9f7ce657eb7f08ab7c5b2c61141e4dfdd20c6f3919. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v53_one_controller_4560k ...`).
3. Agent: `"walker_bundle": "v19_sess_v53_one_controller_4560k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v53_one_controller (g1_4560k) | nominal | 25/32 | 23 | 23 | 22 | **22/32** |
| v53_one_controller (g1_4560k) | weakR | 25/32 | 21 | 21 | 18 | **18/32** |
| parent v52_lock_off g2_2187k | nominal | 30/32 | 29 | 29 | 29 | **29/32** |
| parent v52_lock_off g2_2187k | weakR | 28/32 | 28 | 28 | 27 | **27/32** |
