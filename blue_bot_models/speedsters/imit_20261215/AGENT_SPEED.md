# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V106 w1 g0_52400k | v19_sess_v106_w1_g0_52400k | 72.8 | 6eb2e735e2a9 | 2.4e-07 |
| V106 w2 g0_54979k | v19_sess_v106_w2_g0_54979k | 71.9 | 20d3398caaae | 2.6e-07 |
| V107 w1 g0_70000k | v19_sess_v107_w1_g0_70000k | 60.2 | ae88bda83952 | 2.0e-07 |
| V107 w2 g0_72696k | v19_sess_v107_w2_g0_72696k | 57.7 | 4383f5c8dff9 | 2.6e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V106 w1 g0_52400k | 8/16 | 6 | 5/6 | 5/16 |
| V106 w2 g0_54979k | 11/16 | 9 | 8/9 | 7/16 |
| V107 w1 g0_70000k | 9/16 | 8 | 8/8 | 8/16 |
| V107 w2 g0_72696k | 10/16 | 8 | 8/8 | 8/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
