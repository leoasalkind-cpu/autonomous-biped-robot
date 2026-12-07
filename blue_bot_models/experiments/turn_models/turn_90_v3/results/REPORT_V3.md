# turn_90_v3 held-out results

Built 2026-12-05 22:54:13. FINAL block 24700000 (16 seeds x 2 grips x 2 placements x both directions per candidate); every attempt counted; success = heading within +-5 deg for the whole hold AND the strict quiet hold.

| candidate | left | right | weaker (95% CI) | protective / falls | incomplete | heading miss | hold fail | settle p50 s | slide p95 mm |
|---|---|---|---|---|---|---|---|---|---|
| V17_original_P100 | 0/64 | 3/64 | 0.00 (0.00-0.06) | 123 | 0 | 2 | 0 | 10.899999999999768 | 3.9913590431361996 |
| V17_frozen_P50 | 15/64 | 18/64 | 0.23 (0.15-0.35) | 50 | 0 | 15 | 30 | 14.879999999999683 | 8.691108277444885 |
| child_best_ckpt_15418k | 23/64 | 19/64 | 0.30 (0.20-0.42) | 18 | 0 | 11 | 57 | 14.55999999999969 | 8.865088188452992 |
| child_final_ckpt_18616k | 20/64 | 22/64 | 0.31 (0.21-0.43) | 17 | 0 | 11 | 58 | 14.699999999999687 | 9.254486594278532 |

Choice: **V17_frozen_P50** (weaker-direction strict success; child only if better on its weaker direction by one-sided exact McNemar p < 0.05, else frozen; {"child_weaker_dir": "right", "child_only": 9, "frozen_only": 8, "p_one_sided": 0.5})

## Restart (walk -> turn -> stand -> walk again, one continuous simulation)

| candidate | dir | turn+hold success | restart attempted | restart success | advance p50 m | |lateral| p50 / p95 m |
|---|---|---|---|---|---|---|
| V17_original_P100 | left | 0/32 | 0 | 0 | None | None / None |
| V17_original_P100 | right | 0/32 | 0 | 0 | None | None / None |
| V17_frozen_P50 | left | 13/32 | 20 | 7 | 0.14808067557791307 | 0.03713324884914417 / 0.12138185572120037 |
| V17_frozen_P50 | right | 19/32 | 27 | 18 | 0.19880534682738915 | 0.06552390241491031 / 0.1603917112875046 |
| child_best_ckpt_15418k | left | 13/32 | 24 | 14 | 0.30928251328206124 | 0.07112103869057164 / 0.15251669777898788 |
| child_best_ckpt_15418k | right | 10/32 | 28 | 16 | 0.2585032584197319 | 0.03940918477169411 / 0.14247689392269458 |
| child_final_ckpt_18616k | left | 14/32 | 25 | 10 | 0.08385208722775589 | 0.0158138045400989 / 0.10948929067892496 |
| child_final_ckpt_18616k | right | 10/32 | 22 | 10 | 0.1300797336950188 | 0.022213827246985864 / 0.12664711422842595 |

Clips: `V17_original_P100.mp4`, `V17_frozen_P50.mp4`, `child_best_ckpt_15418k.mp4`, `child_final_ckpt_18616k.mp4`
