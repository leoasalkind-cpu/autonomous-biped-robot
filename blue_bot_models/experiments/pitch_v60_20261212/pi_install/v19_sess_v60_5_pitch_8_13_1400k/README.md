# v19_sess_v60_5_pitch_8_13_1400k: v60_5_pitch_8_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_5_pitch_8_13. Bundle sha256 c1e8ec6384e34e7dea82d7b966d83bff59bfd08e6665bc9c3c65369bb5bd14c3. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.1e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_5_pitch_8_13_1400k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_5_pitch_8_13 (g0_1400k) | nominal | 29/32 | 26 | 26 | 23 | **23/32** |
| v60_5_pitch_8_13 (g0_1400k) | weakR | 29/32 | 27 | 27 | 24 | **24/32** |
| parent v41.2 ln_40800k | nominal | 28/32 | 27 | 27 | 24 | **24/32** |
| parent v41.2 ln_40800k | weakR | 27/32 | 26 | 26 | 25 | **25/32** |
