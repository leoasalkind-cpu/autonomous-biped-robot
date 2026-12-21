# V52 preparation for the physical test (12-12, simulation + export only)

Every arm is exported (user 12-12: test every finished model on the robot, whatever the simulation says).

| model | bundle | which checkpoint | sha256 | export parity |
|---|---|---|---|---|
| v52_lock_1in10 | v19_sess_v52_lock_1in10_2972k | best in selection | 0d3067ed04d0 | 2.7e-07 |
| v52_lock_1in30 | v19_sess_v52_lock_1in30_800k | best in selection | 686133a5acd2 | 2.8e-07 |
| v52_lock_1in100 | v19_sess_v52_lock_1in100_1400k | best in selection | f1df048a3739 | 2.6e-07 |
| v52_lock_off | v19_sess_v52_lock_off_2187k | best in selection | 2da6001750a0 | 2.8e-07 |

## Stopping capabilities: session launch check (parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| v52_lock_1in10 (g1_2972k) | nominal | 30/32 | 28 | 28/29 | 27/32 |
| v52_lock_1in10 (g1_2972k) | weakR | 29/32 | 27 | 27/27 | 27/32 |
| v52_lock_1in30 (g0_800k) | nominal | 31/32 | 28 | 28/29 | 27/32 |
| v52_lock_1in30 (g0_800k) | weakR | 29/32 | 28 | 27/28 | 27/32 |
| v52_lock_1in100 (g0_1400k) | nominal | 28/32 | 28 | 28/28 | 28/32 |
| v52_lock_1in100 (g0_1400k) | weakR | 28/32 | 27 | 27/27 | 27/32 |
| v52_lock_off (g2_2187k) | nominal | 30/32 | 29 | 29/29 | 29/32 |
| v52_lock_off (g2_2187k) | weakR | 28/32 | 28 | 27/28 | 27/32 |
| parent v50_6 g1_19200k (V51 start) | nominal | 30/32 | 28 | 28/29 | 28/32 |
| parent v50_6 g1_19200k (V51 start) | weakR | 29/32 | 28 | 28/28 | 28/32 |
