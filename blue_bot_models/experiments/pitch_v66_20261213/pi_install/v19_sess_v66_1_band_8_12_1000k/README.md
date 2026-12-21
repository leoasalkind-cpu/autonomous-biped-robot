# v19_sess_v66_1_band_8_12_1000k: v66_1_band_8_12 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v66_1_band_8_12. Bundle sha256 e9aae6bebdb4a7dbe607d8c9734158614eb308e5e7aaec7d283fc7acf8e65948. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k ...`).
3. Agent: `"walker_bundle": "v19_sess_v66_1_band_8_12_1000k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| V66.1 (g0_1000k) | nominal | 29/32 | 29 | 27 | 27 | **27/32** |
| V66.1 (g0_1000k) | weakR | 27/32 | 27 | 27 | 26 | **26/32** |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
