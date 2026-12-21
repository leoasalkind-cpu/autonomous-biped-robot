# v19_sess_v60_3_pitch_10_13_3104k: v60_3_pitch_10_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_3_pitch_10_13. Bundle sha256 3af4be56bf66f605ef5c0d337020fc42fbb08f8ba0bd59ebfc6d7654ea29aca4. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_3_pitch_10_13_3104k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_3_pitch_10_13 (g0_3104k) | nominal | 30/32 | 29 | 28 | 28 | **28/32** |
| v60_3_pitch_10_13 (g0_3104k) | weakR | 29/32 | 28 | 28 | 28 | **28/32** |
| parent v50_8 g0_7200k | nominal | 31/32 | 30 | 28 | 28 | **27/32** |
| parent v50_8 g0_7200k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
