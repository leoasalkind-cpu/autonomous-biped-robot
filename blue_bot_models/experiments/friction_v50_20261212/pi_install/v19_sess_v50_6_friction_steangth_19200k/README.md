# v19_sess_v50_6_friction_steangth_19200k: v50_6_friction_steangth (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v50_6_friction_steangth. Bundle sha256 1f2befb023aab18a2215607c9963f2789bb70e17090277da82f1eea407c793ac. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 2.8e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v50_6_friction_steangth_19200k ...`).
3. Agent: `"walker_bundle": "v19_sess_v50_6_friction_steangth_19200k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |
|---|---|---|---|---|---|---|
| v50_6_friction_steangth (g1_19200k) | nominal | 30/32 | 30 | 28 | 28 | **28/32** |
| v50_6_friction_steangth (g1_19200k) | weakR | 29/32 | 28 | 28 | 28 | **28/32** |
| parent v13_CL_clearance_3500k (= v19_sess_v3late walk) | nominal | 30/32 | 30 | 29 | 29 | **29/32** |
| parent v13_CL_clearance_3500k (= v19_sess_v3late walk) | weakR | 27/32 | 27 | 27 | 26 | **26/32** |
| v19_sess_w6000k walk (agent today) | nominal | 27/32 | 26 | 26 | 26 | **26/32** |
| v19_sess_w6000k walk (agent today) | weakR | 26/32 | 24 | 24 | 23 | **23/32** |
