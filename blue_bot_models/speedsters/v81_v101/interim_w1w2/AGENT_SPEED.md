# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V81 w1 g0_50800k | v19_sess_v81_w1_g0_50800k | 164.4 | e1043ec8d1a6 | 2.2e-07 |
| V81 w2 g1_58000k | v19_sess_v81_w2_g1_58000k | 136.3 | 5f9835bd03bb | 2.4e-07 |
| V101 w1 g0_48800k | v19_sess_v101_w1_g0_48800k | 87.8 | 33c71217d334 | 2.1e-07 |
| V101 w2 g1_56000k | v19_sess_v101_w2_g1_56000k | 89.9 | 045e7bfb1fa0 | 1.9e-07 |

## Stop_and_Stand and walking restart on the simulated rug (4 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V81 w1 g0_50800k | 3/4 | 3 | 3/3 | 3/4 |
| V81 w2 g1_58000k | 3/4 | 3 | 3/3 | 3/4 |
| V101 w1 g0_48800k | 2/4 | 2 | 2/2 | 2/4 |
| V101 w2 g1_56000k | 2/4 | 2 | 2/2 | 2/4 |
| V60.2 parent g1_2162k | 4/4 | 4 | 3/4 | 3/4 |
