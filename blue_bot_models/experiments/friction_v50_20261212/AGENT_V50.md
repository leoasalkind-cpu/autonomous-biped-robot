# V50 agent preparation (12-12, simulation + export only)

Winners (natural selection at 5 h): v50_10_friction_steangth, v50_6_friction_steangth

## Bundles (all four final models; add-only Pi install folders in pi_install/)

| model | bundle | sha256 | export parity |
|---|---|---|---|
| v50_4_friction_steangth | v19_sess_v50_4_friction_steangth_5400k | 79d3e1a28b31 | 3.1e-07 |
| v50_6_friction_steangth (WINNER) | v19_sess_v50_6_friction_steangth_19200k | 1f2befb023aa | 2.8e-07 |
| v50_8_friction_steangth | v19_sess_v50_8_friction_steangth_7200k | e67d9838a2ee | 3.1e-07 |
| v50_10_friction_steangth (WINNER) | v19_sess_v50_10_friction_steangth_5400k | b9b83d9b2ae6 | 2.8e-07 |

## Launch check: does Stop_and_Stand hurt the next launch? (session simulator, parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | restart reached | restart ok | restart ok of reached | whole sequence | stop ruins launch? |
|---|---|---|---|---|---|---|---|
| v50_10_friction_steangth (g0_5400k) | nominal | 31/32 | 30 | 29 | 29/30 | 29/32 | no |
| v50_10_friction_steangth (g0_5400k) | weakR | 29/32 | 28 | 28 | 28/28 | 28/32 | no |
| v50_6_friction_steangth (g1_19200k) | nominal | 30/32 | 29 | 28 | 28/29 | 28/32 | no |
| v50_6_friction_steangth (g1_19200k) | weakR | 29/32 | 28 | 28 | 28/28 | 28/32 | no |
| parent v13_CL_clearance_3500k (= v19_sess_v3late walk) | nominal | 30/32 | 30 | 29 | 29/30 | 29/32 | no |
| parent v13_CL_clearance_3500k (= v19_sess_v3late walk) | weakR | 27/32 | 27 | 26 | 26/27 | 26/32 | no |
| v19_sess_w6000k walk (agent today) | nominal | 27/32 | 26 | 26 | 26/26 | 26/32 | no |
| v19_sess_w6000k walk (agent today) | weakR | 26/32 | 24 | 23 | 23/24 | 23/32 | no |

No winner loses launch success after Stop_and_Stand (restart success within 10 points of the first launch).
