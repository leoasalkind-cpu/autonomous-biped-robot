# v19_sess_v63_2_pitch_11_5427k: v63_2_pitch_11 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v63_2_pitch_11. Bundle sha256 75936f9406e24ec58e2423dd3396d3f44353e948965cb2fb522f8b8f69c4c82b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.2e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v63_2_pitch_11_5427k ...`).
3. Agent: `"walker_bundle": "v19_sess_v63_2_pitch_11_5427k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| V63.2 (g0_5427k) | nominal | 29/32 | 27 | 26 | 26 | **26/32** |
| V63.2 (g0_5427k) | weakR | 29/32 | 28 | 28 | 27 | **27/32** |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
