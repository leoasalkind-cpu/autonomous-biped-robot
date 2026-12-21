# v19_sess_v60_2_pitch_8_13_2162k: v60_2_pitch_8_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_2_pitch_8_13. Bundle sha256 e4fa0854a11451133df59db94f171375a743a3079b8d6f37d8b8019a6968130c. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_2_pitch_8_13_2162k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_2_pitch_8_13 (g1_2162k) | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| v60_2_pitch_8_13 (g1_2162k) | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
| parent v50_8 g0_7200k | nominal | 31/32 | 30 | 28 | 28 | **27/32** |
| parent v50_8 g0_7200k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
