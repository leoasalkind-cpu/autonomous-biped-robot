# V111-V113 rug test order (12-16): best FINAL score first (68 held-out walks, noise about +-8 points)

Install the bundles first (COMMANDS_SPEED.md steps 1-3). Each session walker walks at its own trained command (bundle walk_v_cmd:
V111 0.025, V112 0.05, V113 w1 0.04, V113 w2 / final 0.045 m/s, ramped at 0.01 m/s^2); the 0.025 in the lines below is ignored by
session walkers. All Pi safety stops are unchanged.

Pi terminal: paste once per session.
```bash
cd ~/bluebot_walk_v13_ism330
rug() { python3 ppo_suspended_test.py --walker "$1" --seconds 5 --command 0.025 --script 3:Stop_and_Stand && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker "$1" --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s, v111-order #$2"; }
```

```
rug v19_sess_v109r_w1_g1_74800k 0
rug v19_sess_v113_w1_g0_81200k 1
rug v19_sess_v113_final_g1_94919k 2
rug v19_sess_v112_w1_g0_81200k 3
rug v19_sess_v113_w2_g1_86800k 4
rug v19_sess_v112_w2_g0_87200k 5
rug v19_sess_v111_w1_g0_81200k 6
rug v19_sess_v112_final_g0_95479k 7
rug v19_sess_v111_w2_g1_86800k 8
rug v19_sess_v111_final_g1_94747k 9
```

| # | walker | command m/s | final score | rug good / steady cm/s | falls | drift cm/m | back push recovered | rug stop + restart sequence |
|---|---|---|---|---|---|---|---|---|
| 0 | V109R w1 (parent, installed with GAIT25; same-day baseline) | 0.025 | 96.3 | 0.83 / 20.2 | 0.16 | 9.2 | 0.92 | 7/16 |
| 1 | V113 w1 g0_81200k | 0.04 | 101.5 | 0.88 / 21.7 | 0.13 | 8.8 | 0.75 | 4/16 |
| 2 | V113 final g1_94919k | 0.045 | 94.6 | 0.83 / 21.7 | 0.19 | 7.0 | 0.67 | 3/16 |
| 3 | V112 w1 g0_81200k | 0.05 | 93.0 | 0.83 / 21.5 | 0.18 | 9.7 | 0.67 | 5/16 |
| 4 | V113 w2 g1_86800k | 0.045 | 92.9 | 0.75 / 21.8 | 0.19 | 8.0 | 0.67 | 4/16 |
| 5 | V112 w2 g0_87200k | 0.05 | 91.3 | 0.79 / 21.5 | 0.19 | 7.5 | 0.58 | 7/16 |
| 6 | V111 w1 g0_81200k | 0.025 | 82.3 | 0.67 / 20.7 | 0.21 | 9.4 | 0.75 | 4/16 |
| 7 | V112 final g0_95479k | 0.05 | 82.1 | 0.67 / 22.5 | 0.22 | 9.0 | 0.67 | 5/16 |
| 8 | V111 w2 g1_86800k | 0.025 | 81.7 | 0.75 / 20.3 | 0.22 | 8.6 | 0.75 | 4/16 |
| 9 | V111 final g1_94747k | 0.025 | 75.4 | 0.71 / 21.9 | 0.31 | 6.5 | 0.75 | 3/16 |
