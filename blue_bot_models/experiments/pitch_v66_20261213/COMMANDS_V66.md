# V66 physical test commands (12-13): forward pitch band 8-12 deg (centre 10) with foot-clearance preservation, from V60.2

Walkers: v19_sess_v66_1_band_8_12_1000k, v19_sess_v66_2_band_8_12_strong_1000k

Checked against the Pi launcher (ppo_suspended_test.py, deployed 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only stop when `--script` (or you: key s) asks, so the continuous walks below have NO automatic stop. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged.

**First:** `python3 ~/v13_imu/joint_check.py` - every servo should read about 11-12 V (the last suspended check stopped on servo 8 at 4.04 V).

## 1. Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_v66_pitch_band_20261213.zip ~/Desktop/BlueBot_v66_pitch_band_20261213.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: verify the checksum and unpack
```
cd ~ && sha256sum -c BlueBot_v66_pitch_band_20261213.zip.sha256
python3 -m zipfile -e BlueBot_v66_pitch_band_20261213.zip ~/bluebot_v66_20261213
```

## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)
```
cd ~/bluebot_v66_20261213/pi_install/v19_sess_v66_1_band_8_12_1000k && bash install_on_pi.sh
cd ~/bluebot_v66_20261213/pi_install/v19_sess_v66_2_band_8_12_strong_1000k && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep v66_
```
Expect `sha256 check: OK` twice and both names listed.

## 4-8. Pi: test each walker, in this order (recommended order: see REPORT_V66.md)

### v19_sess_v66_1_band_8_12_1000k
```
cd ~/bluebot_walk_v13_ism330
# 4. read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# 5. continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# 6. continuous 60 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 60 --trial-note "rug, continuous 60 s"
# 7. Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
# 8. walking restart: walk 10 s, stop, restart at 18 s (accepted once standing), stop again at 30 s, stand (40 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_1_band_8_12_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, restart test"
```

### v19_sess_v66_2_band_8_12_strong_1000k
```
cd ~/bluebot_walk_v13_ism330
# 4. read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v66_2_band_8_12_strong_1000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# 5. continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_2_band_8_12_strong_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# 6. continuous 60 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_2_band_8_12_strong_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 60 --trial-note "rug, continuous 60 s"
# 7. Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_2_band_8_12_strong_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
# 8. walking restart: walk 10 s, stop, restart at 18 s (accepted once standing), stop again at 30 s, stand (40 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v66_2_band_8_12_strong_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, restart test"
```

Afterwards copy the new `ppo_floor_*.json` logs to the Mac (they feed the hardware analysis and the next calibration of the pitch offset).
