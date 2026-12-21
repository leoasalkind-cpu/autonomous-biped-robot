# v19_sess_v63_1_pitch_10_5200k: v63_1_pitch_10 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v63_1_pitch_10. Bundle sha256 80d7845ab4032d8deb2d31f2ea570cb01791a7bccb195247550c9792b947d28d. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v63_1_pitch_10_5200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v63_1_pitch_10_5200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| V63.1 (g0_5200k) | nominal | 30/32 | 29 | 27 | 27 | **26/32** |
| V63.1 (g0_5200k) | weakR | 28/32 | 27 | 27 | 26 | **25/32** |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
