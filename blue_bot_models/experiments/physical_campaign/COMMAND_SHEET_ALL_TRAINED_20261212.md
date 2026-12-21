# Every model trained on 12-12: physical test commands

You asked (12-12): test every finished model on the robot, whatever the simulation says. 16 models are ready, newest first.
v52 (4 models, ~22:15) and v53 (2 models, ~00:30) are still training; they get their own command sheets when they finish.

**Before anything:** the last suspended check stopped because servo 8 read 4.04 V. Run `python3 ~/v13_imu/joint_check.py` first; every servo should read about 11-12 V.

| # | walker | type | what it is | simulation | on the robot |
|---|---|---|---|---|---|
| 1 | `v19_sess_v62_1_pitch_13_6858k` | walk | V60.2 trained to hold exactly 13 deg forward pitch | pitch 11.0 deg, 8.3 cm/s, good walks 0.94 (V60.2: 9.3 deg, 7.9, 0.97) | not tested |
| 2 | `v19_sess_v62_2_pitch_14_5036k` | walk | V60.2 trained to hold exactly 14 deg forward pitch | pitch 11.3 deg, 7.6 cm/s, good walks 0.88, more forward falls | not tested |
| 3 | `v19_sess_v61_1_pitch_6_13_1000k` | turn | w6000k walk + left turn trained with pitch minimum 6 deg | left turns ok 11 % (parent 11 %), rug 0 % | not tested |
| 4 | `v19_sess_v61_2_pitch_8_13_1600k` | turn | w6000k walk + left turn, pitch minimum 8 deg | left turns ok 11 %, rug 0 % | not tested |
| 5 | `v19_sess_v61_3_pitch_10_13_1000k` | turn | w6000k walk + left turn, pitch minimum 10 deg | left turns ok 12 %, rug 0 % | not tested |
| 6 | `v19_sess_v60_7_pitch_6_13_2025k` | walk | w6000k walk, pitch 6-13 deg | good 0.55 (parent 0.49), rug 7.3 cm/s, rug pitch 5.4 deg | not tested |
| 7 | `v19_sess_v60_8_pitch_8_13_1000k` | walk | w6000k walk, pitch 8-13 deg | good 0.55, rug 7.5 cm/s, rug pitch 5.0 deg | not tested |
| 8 | `v19_sess_v60_9_pitch_10_13_1454k` | walk | w6000k walk, pitch 10-13 deg | good 0.50, rug 7.2 cm/s, rug pitch 5.9 deg | not tested |
| 9 | `v19_sess_v60_2_pitch_8_13_2162k` | walk | v50_8 friction walker, pitch 8-13 deg | good 0.59 (parent 0.50) | TESTED: two ~1 m rug walks (you, 12-12); later suspended check stopped on servo 8 at 4.04 V |
| 10 | `v19_sess_v60_3_pitch_10_13_3104k` | walk | v50_8 friction walker, pitch 10-13 deg | good 0.55 | no log on the Mac |
| 11 | `v19_sess_v60_5_pitch_8_13_1400k` | walk | v41.2 straight walker, pitch 8-13 deg | good 0.41 (parent 0.38) | no log on the Mac |
| 12 | `v19_sess_v60_6_pitch_10_13_2200k` | walk | v41.2 straight walker, pitch 10-13 deg | good 0.38 | no log on the Mac |
| 13 | `v19_sess_v50_10_friction_steangth_5400k` | walk | v13 clearance walker, rug/friction training, lock 10 | about equal to parent | no log on the Mac |
| 14 | `v19_sess_v50_6_friction_steangth_19200k` | walk | v13 clearance walker, rug/friction training, lock 6 | about equal to parent | no log on the Mac |
| 15 | `v19_sess_v50_8_friction_steangth_7200k` | walk | v13 clearance walker, rug/friction training, lock 8 | about equal to parent | no log on the Mac |
| 16 | `v19_sess_v50_4_friction_steangth_5400k` | walk | v13 clearance walker, rug/friction training, lock 4 | about equal to parent | no log on the Mac |

## 1. Mac: copy everything to the Pi (one zip)
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_all_models_20261212.zip ~/Desktop/BlueBot_all_models_20261212.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: check, unpack, install (add-only; walkers already on the Pi print "exists - nothing changed")
```
cd ~ && sha256sum -c BlueBot_all_models_20261212.zip.sha256
python3 -m zipfile -e BlueBot_all_models_20261212.zip ~/bluebot_all_20261212
for d in ~/bluebot_all_20261212/pi_install/*/; do (cd "$d" && bash install_on_pi.sh); done
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v50_|v60_|v61_|v62_"
```
Expect 16 names in the list.

## 3. Pi: test each one

Walkers: suspended check (robot hanging), 30 s rug walk, then a rug stop test (walk 10 s, Stop_and_Stand).
Turn models (v61): walk 4 s, stop, stand, turn left at 8 s. Turns are only accepted from the standing hold.
A floor trial needs the latest suspended check of that walker to pass its gate.

### 1. v19_sess_v62_1_pitch_13_6858k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 2. v19_sess_v62_2_pitch_14_5036k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 3. v19_sess_v61_1_pitch_6_13_1000k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v61_1_pitch_6_13_1000k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_1_pitch_6_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### 4. v19_sess_v61_2_pitch_8_13_1600k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v61_2_pitch_8_13_1600k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_2_pitch_8_13_1600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### 5. v19_sess_v61_3_pitch_10_13_1000k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v61_3_pitch_10_13_1000k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_3_pitch_10_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### 6. v19_sess_v60_7_pitch_6_13_2025k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_7_pitch_6_13_2025k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_7_pitch_6_13_2025k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_7_pitch_6_13_2025k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 7. v19_sess_v60_8_pitch_8_13_1000k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_8_pitch_8_13_1000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_8_pitch_8_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_8_pitch_8_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 8. v19_sess_v60_9_pitch_10_13_1454k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_9_pitch_10_13_1454k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_9_pitch_10_13_1454k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_9_pitch_10_13_1454k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 9. v19_sess_v60_2_pitch_8_13_2162k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 10. v19_sess_v60_3_pitch_10_13_3104k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 11. v19_sess_v60_5_pitch_8_13_1400k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 12. v19_sess_v60_6_pitch_10_13_2200k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_6_pitch_10_13_2200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_6_pitch_10_13_2200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_6_pitch_10_13_2200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 13. v19_sess_v50_10_friction_steangth_5400k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v50_10_friction_steangth_5400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_10_friction_steangth_5400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_10_friction_steangth_5400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 14. v19_sess_v50_6_friction_steangth_19200k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v50_6_friction_steangth_19200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_6_friction_steangth_19200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_6_friction_steangth_19200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 15. v19_sess_v50_8_friction_steangth_7200k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v50_8_friction_steangth_7200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_8_friction_steangth_7200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_8_friction_steangth_7200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### 16. v19_sess_v50_4_friction_steangth_5400k
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v50_4_friction_steangth_5400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_4_friction_steangth_5400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v50_4_friction_steangth_5400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

