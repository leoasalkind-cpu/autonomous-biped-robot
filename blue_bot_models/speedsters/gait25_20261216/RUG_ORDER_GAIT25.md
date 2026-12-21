# GAIT25 rug test order (12-16): most reliable first (FINAL score, 68 held-out walks)

Pi terminal: paste once per session.
```bash
cd ~/bluebot_walk_v13_ism330
rug() { python3 ppo_suspended_test.py --walker "$1" --seconds 5 --command 0.025 --script 3:Stop_and_Stand && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker "$1" --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s, gait25-order #$2"; }
```

```
rug v19_sess_v109r_w1_g1_74800k 1
rug v19_sess_v109r_w2_g2_79600k 2
rug v19_sess_v109s_w2_g1_80000k 3
rug v19_sess_v110s_w1_g0_77600k 4
rug v19_sess_v110s_w2_g1_82800k 5
rug v19_sess_v109s_w1_g0_75200k 6
rug v19_sess_v110r_w2_g2_82400k 7
rug v19_sess_v109r_final_g3_79904k 8
rug v19_sess_v110r_w1_g1_77600k 9
rug v19_sess_v110r_final_g3_82712k 10
rug v19_sess_v109s_final_g2_85509k 11
rug v19_sess_v110s_final_g2_82715k 12
```
