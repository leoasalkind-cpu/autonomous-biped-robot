# v19_sess_v62_2_pitch_14_5036k: v62_2_pitch_14 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v62_2_pitch_14. Bundle sha256 ba006292d9971e3438d56f7ccf961e2f48f6835ac394383a3cdb7479aee3333e. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.9e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k ...`).
3. Agent: `"walker_bundle": "v19_sess_v62_2_pitch_14_5036k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v62_2_pitch_14 (g1_5036k) | nominal | 29/32 | 29 | 28 | 28 | **27/32** |
| v62_2_pitch_14 (g1_5036k) | weakR | 29/32 | 29 | 29 | 28 | **27/32** |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 28 | 28 | **27/32** |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 27 | 26 | **26/32** |
