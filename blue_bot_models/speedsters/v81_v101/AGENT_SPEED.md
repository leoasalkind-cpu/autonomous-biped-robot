# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V81 w1 g0_50800k | v19_sess_v81_w1_g0_50800k | 147.7 | e1043ec8d1a6 | 2.2e-07 |
| V81 w2 g1_58000k | v19_sess_v81_w2_g1_58000k | 136.9 | 5f9835bd03bb | 2.4e-07 |
| V81 final g1_64414k | v19_sess_v81_final_g1_64414k | 146.0 | 1adac0c287e0 | 2.2e-07 |
| V101 w1 g0_48800k | v19_sess_v101_w1_g0_48800k | 72.5 | 33c71217d334 | 2.1e-07 |
| V101 w2 g1_56000k | v19_sess_v101_w2_g1_56000k | 76.8 | 045e7bfb1fa0 | 1.9e-07 |
| V101 final g1_62536k | v19_sess_v101_final_g1_62536k | 77.6 | e8f81f0c6c22 | 3.4e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V81 w1 g0_50800k | 13/16 | 13 | 13/13 | 13/16 |
| V81 w2 g1_58000k | 13/16 | 13 | 13/13 | 12/16 |
| V81 final g1_64414k | 12/16 | 12 | 12/12 | 12/16 |
| V101 w1 g0_48800k | 8/16 | 6 | 6/6 | 6/16 |
| V101 w2 g1_56000k | 6/16 | 5 | 5/5 | 5/16 |
| V101 final g1_62536k | 7/16 | 5 | 4/5 | 4/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
