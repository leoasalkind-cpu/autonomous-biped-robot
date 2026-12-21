# v19_sess_v60_9_pitch_10_13_1454k: v60_9_pitch_10_13 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v60_9_pitch_10_13. Bundle sha256 0c2d5e6a86aa80518db6c842bdf17b74c4673f1bef1b17064c0bf4480cd2e4fa. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v60_9_pitch_10_13_1454k ...`).
3. Agent: `"walker_bundle": "v19_sess_v60_9_pitch_10_13_1454k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v60_9_pitch_10_13 (g1_1454k) | nominal | 25/32 | 24 | 23 | 23 | **23/32** |
| v60_9_pitch_10_13 (g1_1454k) | weakR | 27/32 | 25 | 25 | 25 | **25/32** |
| parent w6000k checkpoint_6000k | nominal | 27/32 | 26 | 26 | 26 | **26/32** |
| parent w6000k checkpoint_6000k | weakR | 26/32 | 24 | 24 | 23 | **23/32** |
