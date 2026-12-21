# SPEEDSTERS SPRINT: the best + fastest model of 12-15 trained alone for speed (goal 25 cm/s on the robot), simulation only

User 12-15 15:38: "in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life".

Today's runs were stopped at 2026-12-15 18:58:54 and evaluated by their own FINAL (REPORT_ANGLE.md, REPORT_IMIT.md). Pick rule: fastest steady v* = 21.69 cm/s; eligible: v >= 0.92 v* and good >= 0.5; pick = best common score (100 good - 60 falls + 2 x steady cm/s - drift, minus the same for V102 final g0_66476k in that run's FINAL; refs {'angle': 92.97406125010673, 'imit': 85.80878270708872}).

## Today's models (each run's FINAL, 68 held-out walks; steady = speed after the launch)

| model | run | steady cm/s | rug steady | ~robot cm/s (rug x 0.75) | good | falls | harness pitch | run score | common score |
|---|---|---|---|---|---|---|---|---|---|
| V105 w1 g0_59155k | angle | 21.69 | 21.37 | 16.0 | 0.62 | 0.22 | 7.9 | 74.7 | -7.2 |
| V103 final g0_58603k (ref) | angle | 21.42 | 21.42 | 16.1 | 0.63 | 0.26 | 7.9 | 71.4 | -9.3 |
| V101 w1 g0_48800k (ref) | imit | 21.24 | 20.56 | 15.4 | 0.60 | 0.28 | 9.6 | 39.1 | -9.1 |
| V104 w1 g0_71200k | angle | 20.75 | 20.26 | 15.2 | 0.65 | 0.22 | 8.4 | 84.8 | -9.3 |
| V104 final g0_73284k | angle | 20.68 | 20.29 | 15.2 | 0.68 | 0.22 | 8.7 | 82.2 | -7.1 |
| V102 final g0_66476k (ref) | imit | 20.58 | 20.01 | 15.0 | 0.69 | 0.22 | 8.8 | 33.5 | 0.0 |
| V106 w1 g0_52400k | imit | 20.41 | 19.75 | 14.8 | 0.65 | 0.24 | 10.2 | 72.8 | -4.6 |
| V107 w1 g0_70000k **PICK** | imit | 20.29 | 19.68 | 14.8 | 0.72 | 0.19 | 9.5 | 60.2 | 4.2 |
| V107 w2 g0_72696k | imit | 20.07 | 19.44 | 14.6 | 0.65 | 0.25 | 9.8 | 57.7 | -6.1 |
| V102 final g0_66476k (ref) | angle | 19.90 | 19.57 | 14.7 | 0.72 | 0.19 | 9.0 | 90.8 | 0.0 |
| V106 w2 g0_54979k | imit | 19.65 | 18.51 | 13.9 | 0.60 | 0.28 | 10.9 | 71.9 | -12.7 |
| V83A w1 g0_76599k | angle | 10.80 | 11.00 | 8.3 | 0.93 | 0.01 | 11.5 | 52.7 | 14.2 |
| V82A final g0_76034k (ref) | angle | 10.78 | 10.97 | 8.2 | 0.94 | 0.03 | 11.5 | 56.5 | 15.1 |
| V83B final g0_82926k | angle | 10.48 | 10.46 | 7.8 | 0.87 | 0.03 | 12.7 | 85.1 | 6.9 |
| V83B w1 g0_80800k | angle | 10.35 | 10.42 | 7.8 | 0.93 | 0.01 | 12.8 | 93.5 | 13.9 |
| V82B final g0_75949k (ref) | angle | 10.29 | 10.49 | 7.9 | 0.96 | 0.03 | 12.4 | 81.3 | 14.3 |
| V60.2 (parent) | angle | 7.69 | 7.27 | 5.5 | 0.97 | 0.01 | 10.8 | 114.4 | 8.7 |
| V60.2 (parent) | imit | 7.64 | 6.87 | 5.2 | 0.87 | 0.04 | 10.6 | 87.7 | 0.3 |

**V108 training** (2 h alone, 10 envs, from V107 w1 g0_70000k): cfg = its live cfg with {'W_V': 0.5, 'K_T': 1.0, 'v_tgt': {'rug': 0.06, 'hard': 0.06}, 'JUMP_STOP': True} -> W_V 1.5, K_T 2, speed target ramped every 20 min to 1.06 x the training speed toward rug 0.33 / hard 0.36 m/s; removed ['IM_REF', 'IM_SC', 'IM_SP', 'IM_SQ', 'T_LEAD', 'T_goal', 'T_step', 'V_CAP', 'W_IC', 'W_IP', 'W_IQ']; angle cost at T_R 11.0, Pi target-step stop, margins and every protective stop kept.

Speed target changes:

- 19:30 speed target v_tgt {'rug': 0.2004, 'hard': 0.2266} -> {'rug': 0.205, 'hard': 0.2313} (1.06 x the training median per class, goal {'rug': 0.33, 'hard': 0.36}; completion 0.54)
- 20:50 speed target v_tgt {'rug': 0.205, 'hard': 0.2313} -> {'rug': 0.2073, 'hard': 0.2313} (1.06 x the training median per class, goal {'rug': 0.33, 'hard': 0.36}; completion 0.47)

## FINAL (seeds 84900000+: rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)

| model | steady cm/s | rug steady | ~robot cm/s | good | falls | harness pitch | steps/s | step mm | score |
|---|---|---|---|---|---|---|---|---|---|
| V60.2 (parent) | 7.65 | 7.19 | 5.4 | 0.90 | 0.01 | 10.2 | 4.55 | 11.9 | 106.6 |
| V107 w1 g0_70000k (ref) | 19.88 | 19.54 | 14.7 | 0.78 | 0.13 | 9.2 | 4.06 | 36.4 | 74.7 |
| V108 m40 g0_73200k | 19.29 | 18.95 | 14.2 | 0.65 | 0.15 | 9.7 | 4.00 | 34.9 | 69.7 |
| V108 m80 g0_76800k | 19.31 | 18.79 | 14.1 | 0.68 | 0.16 | 10.1 | 4.12 | 32.7 | 80.5 |
| V108 final g0_80401k | 20.57 | 20.21 | 15.2 | 0.63 | 0.16 | 10.2 | 4.13 | 35.9 | 87.8 |

"~robot cm/s" uses the only measured real/sim speed ratio (V60.2: about 5 cm/s on the robot vs 6.6 cm/s sim steady on the rug). It has not been checked for the runners, so treat it as a rough guide until the next rug log.

