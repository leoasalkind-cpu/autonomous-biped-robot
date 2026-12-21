# v19_sess_v62_1_pitch_13_6858k: v62_1_pitch_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v62_1_pitch_13. Bundle sha256 0799ebd7140d53f7f32226d002cd5aa3a7416142f725cb55c77c23ac17c2cd81. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k ...`).
3. Agent: `"walker_bundle": "v19_sess_v62_1_pitch_13_6858k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v62_1_pitch_13 (g0_6858k) | nominal | 31/32 | 30 | 29 | 29 | **29/32** |
| v62_1_pitch_13 (g0_6858k) | weakR | 27/32 | 26 | 26 | 26 | **26/32** |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
