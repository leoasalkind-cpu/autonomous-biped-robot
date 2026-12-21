# SPEEDSTERS physical test commands: V109R / V109S / V110R / V110S

Every finished model has a bundle (standing rule). Suggested order: see REPORT_GAIT25.md.

Checked against the Pi launcher (ppo_suspended_test.py, 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only stop when `--script` (or you: key s) asks. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged. The command speed stays 0.025 m/s (the bundles were trained with it; the extra speed comes from the policy).

**V100 / V101 are runners trained without gait constraints: keep a hand ready for the first runs, start on the rug.**

## 1. Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_speedsters_gait25_20261216.zip ~/Desktop/BlueBot_speedsters_gait25_20261216.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: verify the checksum and unpack
```
cd ~ && sha256sum -c BlueBot_speedsters_gait25_20261216.zip.sha256
python3 -m zipfile -e BlueBot_speedsters_gait25_20261216.zip ~/bluebot_speedsters_gait25_20261216
```

## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)
```
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109s_w1_g0_75200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109s_w2_g1_80000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109s_final_g2_85509k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109r_w1_g1_74800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109r_w2_g2_79600k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v109r_final_g3_79904k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110s_w1_g0_77600k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110s_w2_g1_82800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110s_final_g2_82715k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110r_w1_g1_77600k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110r_w2_g2_82400k && bash install_on_pi.sh
cd ~/bluebot_speedsters_gait25_20261216/pi_install/v19_sess_v110r_final_g3_82712k && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v109r_|v109s_|v110r_|v110s_"
```

## 4. Pi: test each walker

### v19_sess_v109s_w1_g0_75200k (V109S w1 g0_75200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109s_w1_g0_75200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_w1_g0_75200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_w1_g0_75200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v109s_w2_g1_80000k (V109S w2 g1_80000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109s_w2_g1_80000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_w2_g1_80000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_w2_g1_80000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v109s_final_g2_85509k (V109S final g2_85509k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109s_final_g2_85509k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_final_g2_85509k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109s_final_g2_85509k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v109r_w1_g1_74800k (V109R w1 g1_74800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109r_w1_g1_74800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_w1_g1_74800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_w1_g1_74800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v109r_w2_g2_79600k (V109R w2 g2_79600k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109r_w2_g2_79600k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_w2_g2_79600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_w2_g2_79600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v109r_final_g3_79904k (V109R final g3_79904k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v109r_final_g3_79904k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_final_g3_79904k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v109r_final_g3_79904k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110s_w1_g0_77600k (V110S w1 g0_77600k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110s_w1_g0_77600k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_w1_g0_77600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_w1_g0_77600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110s_w2_g1_82800k (V110S w2 g1_82800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110s_w2_g1_82800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_w2_g1_82800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_w2_g1_82800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110s_final_g2_82715k (V110S final g2_82715k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110s_final_g2_82715k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_final_g2_82715k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110s_final_g2_82715k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110r_w1_g1_77600k (V110R w1 g1_77600k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110r_w1_g1_77600k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_w1_g1_77600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_w1_g1_77600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110r_w2_g2_82400k (V110R w2 g2_82400k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110r_w2_g2_82400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_w2_g2_82400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_w2_g2_82400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v110r_final_g3_82712k (V110R final g3_82712k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v110r_final_g3_82712k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_final_g3_82712k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v110r_final_g3_82712k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

Afterwards copy the new `ppo_floor_*.json` logs to the Mac (speed, pitch and lift are measured from them; they also feed hw_analysis.py).
