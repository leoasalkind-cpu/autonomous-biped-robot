# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V83A w1 g0_76599k | v19_sess_v83a_w1_g0_76599k | 52.7 | b67627eeb7a3 | 1.7e-07 |
| V83B w1 g0_80800k | v19_sess_v83b_w1_g0_80800k | 93.5 | a3a7a73636c5 | 2.1e-07 |
| V83B final g0_82926k | v19_sess_v83b_final_g0_82926k | 85.1 | 9d4cf5be4504 | 2.8e-07 |
| V104 w1 g0_71200k | v19_sess_v104_w1_g0_71200k | 84.8 | 6d3d6f30a267 | 2.6e-07 |
| V104 final g0_73284k | v19_sess_v104_final_g0_73284k | 82.2 | f954a80179f5 | 1.5e-07 |
| V105 w1 g0_59155k | v19_sess_v105_w1_g0_59155k | 74.7 | c0fb15ac3629 | 3.2e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V83A w1 g0_76599k | 12/16 | 12 | 12/12 | 12/16 |
| V83B w1 g0_80800k | 13/16 | 12 | 12/12 | 12/16 |
| V83B final g0_82926k | 13/16 | 13 | 13/13 | 13/16 |
| V104 w1 g0_71200k | 7/16 | 5 | 5/5 | 5/16 |
| V104 final g0_73284k | 7/16 | 4 | 4/4 | 4/16 |
| V105 w1 g0_59155k | 5/16 | 3 | 2/3 | 2/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
