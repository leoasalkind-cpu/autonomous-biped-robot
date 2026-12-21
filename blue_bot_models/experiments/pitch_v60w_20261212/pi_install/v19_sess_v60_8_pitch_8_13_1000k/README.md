# v19_sess_v60_8_pitch_8_13_1000k: v60_8_pitch_8_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_8_pitch_8_13. Bundle sha256 9e5c2b1d70dbcc2e47ea88263922fb1112722bfcfc04e91720cf6e816f2a32a9. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_8_pitch_8_13_1000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_8_pitch_8_13_1000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_8_pitch_8_13 (g0_1000k) | nominal | 27/32 | 26 | 26 | 26 | **26/32** |
| v60_8_pitch_8_13 (g0_1000k) | weakR | 26/32 | 24 | 24 | 24 | **24/32** |
| parent w6000k checkpoint_6000k | nominal | 27/32 | 26 | 26 | 26 | **26/32** |
| parent w6000k checkpoint_6000k | weakR | 26/32 | 24 | 24 | 23 | **23/32** |
