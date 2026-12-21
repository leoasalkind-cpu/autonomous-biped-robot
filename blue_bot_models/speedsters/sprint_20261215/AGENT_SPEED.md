# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V108 m40 g0_73200k | v19_sess_v108_m40_g0_73200k | 69.7 | da0673a03b3c | 2.2e-07 |
| V108 m80 g0_76800k | v19_sess_v108_m80_g0_76800k | 80.5 | 0de9136966e3 | 3.1e-07 |
| V108 final g0_80401k | v19_sess_v108_final_g0_80401k | 87.8 | 6a8be8729eea | 2.3e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V108 m40 g0_73200k | 10/16 | 9 | 10/10 | 9/16 |
| V108 m80 g0_76800k | 9/16 | 8 | 7/9 | 7/16 |
| V108 final g0_80401k | 8/16 | 8 | 7/8 | 7/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
