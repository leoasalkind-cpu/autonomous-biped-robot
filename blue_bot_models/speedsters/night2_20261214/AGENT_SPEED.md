# SPEEDSTERS preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule).

| model | bundle | final score | sha256 | export parity |
|---|---|---|---|---|
| V82A w1 g0_63600k | v19_sess_v82a_w1_g0_63600k | 148.9 | 227ffa5d4b3f | 2.9e-07 |
| V82A w2 g0_69600k | v19_sess_v82a_w2_g0_69600k | 158.6 | 301870c27fc4 | 1.7e-07 |
| V82A final g0_76034k | v19_sess_v82a_final_g0_76034k | 158.0 | 318506870232 | 1.6e-07 |
| V82B w1 g0_63200k | v19_sess_v82b_w1_g0_63200k | 121.6 | 677303f00420 | 2.7e-07 |
| V82B w2 g0_69200k | v19_sess_v82b_w2_g0_69200k | 140.3 | 771201c557c1 | 2.9e-07 |
| V82B final g0_75949k | v19_sess_v82b_final_g0_75949k | 152.8 | 4fc42d0d7759 | 3.2e-07 |
| V102 w1 g0_54000k | v19_sess_v102_w1_g0_54000k | 73.5 | 9cfb10a34c09 | 2.5e-07 |
| V102 w2 g0_60000k | v19_sess_v102_w2_g0_60000k | 76.2 | 0330bfc71e6b | 2.1e-07 |
| V102 final g0_66476k | v19_sess_v102_final_g0_66476k | 86.4 | e95e630c0417 | 2.0e-07 |
| V103 w1 g0_46400k | v19_sess_v103_w1_g0_46400k | 71.8 | e65b69214fdb | 1.6e-07 |
| V103 w2 g0_52000k | v19_sess_v103_w2_g0_52000k | 71.8 | 847935d2bb28 | 1.8e-07 |
| V103 final g0_58603k | v19_sess_v103_final_g0_58603k | 76.8 | 551e0b61a381 | 1.7e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)

| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|
| V82A w1 g0_63600k | 13/16 | 13 | 13/13 | 13/16 |
| V82A w2 g0_69600k | 13/16 | 13 | 12/13 | 12/16 |
| V82A final g0_76034k | 13/16 | 13 | 12/13 | 12/16 |
| V82B w1 g0_63200k | 14/16 | 14 | 13/14 | 13/16 |
| V82B w2 g0_69200k | 14/16 | 14 | 14/14 | 14/16 |
| V82B final g0_75949k | 13/16 | 13 | 13/13 | 13/16 |
| V102 w1 g0_54000k | 7/16 | 7 | 7/7 | 7/16 |
| V102 w2 g0_60000k | 7/16 | 3 | 3/3 | 3/16 |
| V102 final g0_66476k | 9/16 | 6 | 6/7 | 6/16 |
| V103 w1 g0_46400k | 6/16 | 3 | 3/3 | 2/16 |
| V103 w2 g0_52000k | 6/16 | 3 | 2/3 | 2/16 |
| V103 final g0_58603k | 6/16 | 4 | 4/4 | 4/16 |
| V60.2 parent g1_2162k | 14/16 | 14 | 13/14 | 13/16 |
