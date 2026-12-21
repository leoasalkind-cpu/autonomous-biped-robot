# v19_sess_v63_2_pitch_11_147k: v63_2_pitch_11 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v63_2_pitch_11. Bundle sha256 39543b09abdc7a4a7bfcc8ced0a52e6e00dc4fd970575496a585498846b06de2. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 3.0e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v63_2_pitch_11_147k ...`).
3. Agent: `"walker_bundle": "v19_sess_v63_2_pitch_11_147k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| V63.2 (g0_147k) | nominal | 1/2 | 1 | 1 | 1 | **1/2** |
| V63.2 (g0_147k) | weakR | 1/2 | 1 | 1 | 1 | **1/2** |
| V60.2 parent g1_2162k | nominal | 2/2 | 2 | 1 | 1 | **0/2** |
| V60.2 parent g1_2162k | weakR | 1/2 | 1 | 1 | 1 | **1/2** |
