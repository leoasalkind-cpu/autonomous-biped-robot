# V111-V113 preparation for the physical test (simulation + export only)

Every evaluated checkpoint is exported regardless of its simulation score (standing rule). Walk command = the one each checkpoint was trained with (bundle controller.json walk_v_cmd; the Pi session walks at it, ramped at 0.01 m/s^2; Pi config unchanged).

| model | bundle | walk command m/s | final score | sha256 | export parity |
|---|---|---|---|---|---|
| V111 w1 g0_81200k | v19_sess_v111_w1_g0_81200k | 0.025 | 82.3 | 6ed9ddbddba7 | 2.2e-07 |
| V111 w2 g1_86800k | v19_sess_v111_w2_g1_86800k | 0.025 | 81.7 | 7f8111b524ca | 2.5e-07 |
| V111 final g1_94747k | v19_sess_v111_final_g1_94747k | 0.025 | 75.4 | 239a67bf21f6 | 2.2e-07 |
| V112 w1 g0_81200k | v19_sess_v112_w1_g0_81200k | 0.05 | 93.0 | 5f0a9899cab0 | 1.9e-07 |
| V112 w2 g0_87200k | v19_sess_v112_w2_g0_87200k | 0.05 | 91.3 | 0511e76a74f9 | 2.0e-07 |
| V112 final g0_95479k | v19_sess_v112_final_g0_95479k | 0.05 | 82.1 | 875b6577b39d | 2.8e-07 |
| V113 w1 g0_81200k | v19_sess_v113_w1_g0_81200k | 0.04 | 101.5 | b9ce220eb110 | 2.1e-07 |
| V113 w2 g1_86800k | v19_sess_v113_w2_g1_86800k | 0.045 | 92.9 | 9b68321ea7f0 | 2.1e-07 |
| V113 final g1_94919k | v19_sess_v113_final_g1_94919k | 0.045 | 94.6 | 62d4539b6205 | 2.3e-07 |

## Stop_and_Stand and walking restart on the simulated rug (16 starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s; each walker at its own walk command)

| walker | command | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V111 w1 g0_81200k | 0.025 | 6/16 | 5 | 4/5 | 4/16 |
| V111 w2 g1_86800k | 0.025 | 6/16 | 5 | 4/5 | 4/16 |
| V111 final g1_94747k | 0.025 | 3/16 | 3 | 3/3 | 3/16 |
| V112 w1 g0_81200k | 0.05 | 5/16 | 5 | 5/5 | 5/16 |
| V112 w2 g0_87200k | 0.05 | 8/16 | 7 | 7/7 | 7/16 |
| V112 final g0_95479k | 0.05 | 7/16 | 6 | 6/7 | 5/16 |
| V113 w1 g0_81200k | 0.04 | 5/16 | 5 | 4/5 | 4/16 |
| V113 w2 g1_86800k | 0.045 | 5/16 | 5 | 4/5 | 4/16 |
| V113 final g1_94919k | 0.045 | 4/16 | 3 | 3/4 | 3/16 |
| V109R w1 parent g1_74800k | 0.025 | 8/16 | 8 | 7/8 | 7/16 |

V112 / V113 rows: rerun 12-16 21:2x (rug_recheck_v111.py, same seeds; the first pass errored on every walker with a command other than 0.025 because of a prep script bug, fixed). results/launch_check_v111_rug_recheck.json.
