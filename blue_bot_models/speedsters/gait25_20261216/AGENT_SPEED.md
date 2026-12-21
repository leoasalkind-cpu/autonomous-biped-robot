# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V109S w1 g0_75200k | v19_sess_v109s_w1_g0_75200k | 62.5 | 2f8905d8981a | 2.6e-07 |
| V109S w2 g1_80000k | v19_sess_v109s_w2_g1_80000k | 69.2 | 645f14674dec | 2.1e-07 |
| V109S final g2_85509k | v19_sess_v109s_final_g2_85509k | 56.1 | fef98fbe2dc8 | 2.7e-07 |
| V109R w1 g1_74800k | v19_sess_v109r_w1_g1_74800k | 74.1 | 6ae46f629ef7 | 2.2e-07 |
| V109R w2 g2_79600k | v19_sess_v109r_w2_g2_79600k | 71.2 | a78b2b66cef7 | 2.0e-07 |
| V109R final g3_79904k | v19_sess_v109r_final_g3_79904k | 59.9 | 16e3d6ea10ed | 2.0e-07 |
| V110S w1 g0_77600k | v19_sess_v110s_w1_g0_77600k | 67.0 | 9bcd42ed5f03 | 2.1e-07 |
| V110S w2 g1_82800k | v19_sess_v110s_w2_g1_82800k | 64.2 | bc07841791c3 | 3.0e-07 |
| V110S final g2_82715k | v19_sess_v110s_final_g2_82715k | 38.5 | 29b9219abc8a | 3.5e-07 |
| V110R w1 g1_77600k | v19_sess_v110r_w1_g1_77600k | 57.7 | 46b0f446fdf6 | 2.6e-07 |
| V110R w2 g2_82400k | v19_sess_v110r_w2_g2_82400k | 61.4 | 61fa01227e6c | 2.8e-07 |
| V110R final g3_82712k | v19_sess_v110r_final_g3_82712k | 56.2 | 3bc299662f6a | 2.8e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V109S w1 g0_75200k | 6/16 | 5 | 4/5 | 4/16 |
| V109S w2 g1_80000k | 8/16 | 7 | 6/7 | 6/16 |
| V109S final g2_85509k | 8/16 | 7 | 6/7 | 6/16 |
| V109R w1 g1_74800k | 8/16 | 8 | 7/8 | 7/16 |
| V109R w2 g2_79600k | 5/16 | 5 | 5/5 | 5/16 |
| V109R final g3_79904k | 6/16 | 6 | 5/6 | 5/16 |
| V110S w1 g0_77600k | 8/16 | 7 | 7/7 | 7/16 |
| V110S w2 g1_82800k | 6/16 | 6 | 5/6 | 5/16 |
| V110S final g2_82715k | 5/16 | 5 | 3/5 | 3/16 |
| V110R w1 g1_77600k | 7/16 | 7 | 4/7 | 4/16 |
| V110R w2 g2_82400k | 5/16 | 5 | 3/5 | 3/16 |
| V110R final g3_82712k | 3/16 | 3 | 3/3 | 3/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
