# V67 physical test commands (12-13): stop / stand / turn-start / combined transitions

Written for: whoever runs the BlueBot rug tests. Simulation and export only were done on the Mac; nothing was sent to the Pi.

Every bundle = V60.2 walking + a stop network + a turn network, LATE_SLOW4 turn profile (30 s, ~1.6 m arc forward per 90 deg) at 0.025 m/s. All Pi safety stops are unchanged (floor tilt rule, heading watchdog, gyro / joint / stale-servo watchdogs, session limits).

**k_post** = how much of the stop network stays active during the standing hold (bundle controller.json handoff.k_post). Deployed bundles use 0.15. Bundles marked k_post 0.6 keep 60 % of the stop network in the hold so it can correct the standing lean: same Pi code, but a different runtime behaviour - test them after the 0.15 ones, with a spotter.

Ranked: deployment-identical (k_post 0.15) first, by the final shared-seed comparison (REPORT_V67.md), then the rest.

| rank | bundle | experiment | stop | turn | k_post | how | final sim (FULL / SL / SR, rug) | sha256 |
|---|---|---|---|---|---|---|---|---|
| 1 | v19_sess_v67_2a_T1391 | V67.2 T2a | S_hybrid_res/checkpoint_3500k | v67_2_turn_strong/ckpt_1391k | 0.15 | selected: score 0.354 vs parent 0.318 | 0.8 / 0.8 / 0.8 | 6ede3aef3e65 |
| 2 | v19_sess_v67_2b_T887 | V67.2 T2b | S_hybrid_res/checkpoint_3500k | v67_2_turn_moderate/ckpt_887k | 0.15 | selected: score 0.340 vs parent 0.318 | selection only | 3c938f31b8d3 |
| 3 | v19_sess_v67_2c_T1475 | V67.2 T2c | S_hybrid_res/checkpoint_3500k | v67_2_turn_strong_disturbed/ckpt_1475k | 0.15 | selected: score 0.352 vs parent 0.318 | selection only | 46983deda88f |
| 4 | v19_sess_v67_1a_S288 | V67.1 S1a | v67_1_stop_kpost015_strong/ckpt_288k | c4_L_noshape_slow30/ckpt_1490k | 0.15 | selected: score 0.741 vs parent 0.723 | selection only | 8110102b82a8 |
| 5 | v19_sess_v67_1c_S329 | V67.1 S1c | v67_1_stop_kpost015_moderate/ckpt_329k | c4_L_noshape_slow30/ckpt_1490k | 0.15 | selected: score 0.741 vs parent 0.723 | selection only | cf8106262b4e |
| 6 | v19_sess_v67_1b_S344 | V67.1 S1b | v67_1_stop_kpost060_strong/ckpt_344k | c4_L_noshape_slow30/ckpt_1490k | 0.6 | selected: score 0.793 vs parent 0.764 | 0.8 / 0.9 / 0.7 | 4b73d9645267 |
| 7 | v19_sess_v67_3_pair_S441_T2012 | V67.3 pair | v67_3_stop_combined/ckpt_441k | v67_3_turn_combined/ckpt_2012k | 0.6 | S3 ckpt_441k + T3 ckpt_2012k | 0.7 / 0.7 / 0.7 | 218444512bed |
| 8 | v19_sess_v67_3S_441 | V67.3 S3 | v67_3_stop_combined/ckpt_441k | v67_2_turn_strong/ckpt_1391k | 0.6 | newest checkpoint (no checkpoint beat the parent in selection: parent 0.510); exported per the test-every-model rule | selection only | 7fbb02e2dc01 |
| 9 | v19_sess_v67_3T_2012 | V67.3 T3 | v67_1_stop_kpost060_strong/ckpt_344k | v67_3_turn_combined/ckpt_2012k | 0.6 | selected: score 0.532 vs parent 0.510 | selection only | b433ec969b93 |

## Mac: copy to the Pi
```
cd ~/Desktop && scp -i ~/.ssh/id_ed25519_bluebot BlueBot_v67_transitions_20261213.zip BlueBot_v67_transitions_20261213.zip.sha256 leo@192.168.1.21:~/
```

## Pi: checksum, unpack, install (add-only, sha256 checked, refuses to overwrite)
```
cd ~ && sha256sum -c BlueBot_v67_transitions_20261213.zip.sha256 && python3 -m zipfile -e BlueBot_v67_transitions_20261213.zip ~/v67_bundles
cd ~/v67_bundles/pi_install/v19_sess_v67_2a_T1391 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_2b_T887 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_2c_T1475 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_1a_S288 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_1c_S329 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_1b_S344 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_3_pair_S441_T2012 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_3S_441 && bash install_on_pi.sh
cd ~/v67_bundles/pi_install/v19_sess_v67_3T_2012 && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep v67_
```

## Pi: per bundle (in rank order): read-only rehearsal, then MANUAL floor runs (you press s / w / l / r), then timed scripts

Manual runs: the launcher arms the keys for session bundles: s = Stop_and_Stand (after 3 s of walking), w = Walk_Forward, l = Turn_Left(90), r = Turn_Right(90) (w / l / r only from the standing hold), no Enter needed. 150 s session limit.

### v19_sess_v67_2a_T1391
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2a_T1391 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_2b_T887
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2b_T887 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_2c_T1475
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_2c_T1475 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_1a_S288
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1a_S288 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_1c_S329
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1c_S329 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_1b_S344
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_1b_S344 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_3_pair_S441_T2012
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3_pair_S441_T2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_3S_441
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3S_441 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

### v19_sess_v67_3T_2012
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves)
python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# manual: walk, press s, wait for standing, press l (or r / w) yourself
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 120 --trial-note "rug, manual s/w/l/r"
# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v67_3T_2012 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"
```

Afterwards copy the ppo_floor_*.json logs to the Mac: the pitch at S, during the hold and in the first seconds after l / r refit the simulator-to-robot pitch map (pmap_v67.py) that every V67 pitch target depends on.
