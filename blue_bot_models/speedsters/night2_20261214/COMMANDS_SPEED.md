# SPEEDSTERS physical test commands: V102 / V103 / V82A / V82B

Every finished model has a bundle (standing rule). Suggested order: see REPORT_NIGHT2.md.

Checked against the Pi launcher (ppo_suspended_test.py, 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only stop when `--script` (or you: key s) asks. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged. The command speed stays 0.025 m/s (the bundles were trained with it; the extra speed comes from the policy).

**V100 / V101 are runners trained without gait constraints: keep a hand ready for the first runs, start on the rug.**

## 1. Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_speedsters_night2_20261215.zip ~/Desktop/BlueBot_speedsters_night2_20261215.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: verify the checksum and unpack
```
cd ~ && sha256sum -c BlueBot_speedsters_night2_20261215.zip.sha256
python3 -m zipfile -e BlueBot_speedsters_night2_20261215.zip ~/bluebot_speedsters_night2_20261215
```

## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)
```
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82a_w1_g0_63600k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82a_w2_g0_69600k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82a_final_g0_76034k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82b_w1_g0_63200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82b_w2_g0_69200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v82b_final_g0_75949k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v102_w1_g0_54000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v102_w2_g0_60000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v102_final_g0_66476k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v103_w1_g0_46400k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v103_w2_g0_52000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_night2_20261215/pi_install/v19_sess_v103_final_g0_58603k && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v102_|v103_|v82a_|v82b_"
```

## 4. Pi: test each walker

### v19_sess_v82a_w1_g0_63600k (V82A w1 g0_63600k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82a_w1_g0_63600k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_w1_g0_63600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_w1_g0_63600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v82a_w2_g0_69600k (V82A w2 g0_69600k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82a_w2_g0_69600k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_w2_g0_69600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_w2_g0_69600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v82a_final_g0_76034k (V82A final g0_76034k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82a_final_g0_76034k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_final_g0_76034k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82a_final_g0_76034k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v82b_w1_g0_63200k (V82B w1 g0_63200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82b_w1_g0_63200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_w1_g0_63200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_w1_g0_63200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v82b_w2_g0_69200k (V82B w2 g0_69200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82b_w2_g0_69200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_w2_g0_69200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_w2_g0_69200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v82b_final_g0_75949k (V82B final g0_75949k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v82b_final_g0_75949k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_final_g0_75949k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v82b_final_g0_75949k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v102_w1_g0_54000k (V102 w1 g0_54000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v102_w1_g0_54000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_w1_g0_54000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_w1_g0_54000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v102_w2_g0_60000k (V102 w2 g0_60000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v102_w2_g0_60000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_w2_g0_60000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_w2_g0_60000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v102_final_g0_66476k (V102 final g0_66476k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v102_final_g0_66476k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_final_g0_66476k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v102_final_g0_66476k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v103_w1_g0_46400k (V103 w1 g0_46400k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v103_w1_g0_46400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_w1_g0_46400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_w1_g0_46400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v103_w2_g0_52000k (V103 w2 g0_52000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v103_w2_g0_52000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_w2_g0_52000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_w2_g0_52000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v103_final_g0_58603k (V103 final g0_58603k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v103_final_g0_58603k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_final_g0_58603k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v103_final_g0_58603k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

Afterwards copy the new `ppo_floor_*.json` logs to the Mac (speed, pitch and lift are measured from them; they also feed hw_analysis.py).
