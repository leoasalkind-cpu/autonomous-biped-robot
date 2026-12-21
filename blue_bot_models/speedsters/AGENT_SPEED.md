# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V80 w1 g3_9600k | v19_sess_v80_w1_g3_9600k | 152.9 | 8e3a58f52873 | 2.9e-07 |
| V80 w2 g3_20400k | v19_sess_v80_w2_g3_20400k | 147.4 | 4a2d0b0f9838 | 2.9e-07 |
| V80 w3 g4_31600k | v19_sess_v80_w3_g4_31600k | 152.3 | 715bd5faea02 | 2.9e-07 |
| V80 final g4_42905k | v19_sess_v80_final_g4_42905k | 148.9 | 6492b51cb4cd | 2.6e-07 |
| V100 w1 g2_9200k | v19_sess_v100_w1_g2_9200k | 22.5 | d5e4c3fe7ae7 | 2.6e-07 |
| V100 w2 g4_19600k | v19_sess_v100_w2_g4_19600k | 21.2 | d0dde8f1a039 | 2.7e-07 |
| V100 w3 g6_30000k | v19_sess_v100_w3_g6_30000k | 17.3 | 12609fe506ee | 2.3e-07 |
| V100 final g6_40972k | v19_sess_v100_final_g6_40972k | 31.0 | d253ab3086d5 | 2.5e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V80 w1 g3_9600k | 14/16 | 13 | 13/13 | 13/16 |
| V80 w2 g3_20400k | 14/16 | 14 | 14/14 | 14/16 |
| V80 w3 g4_31600k | 12/16 | 12 | 12/12 | 12/16 |
| V80 final g4_42905k | 13/16 | 13 | 13/13 | 13/16 |
| V100 w1 g2_9200k | 6/16 | 4 | 4/4 | 4/16 |
| V100 w2 g4_19600k | 5/16 | 4 | 3/4 | 3/16 |
| V100 w3 g6_30000k | 7/16 | 5 | 5/5 | 5/16 |
| V100 final g6_40972k | 7/16 | 4 | 4/4 | 4/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
