# SPEEDSTERS physical test commands: V111 / V112 / V113

Every finished model has a bundle (standing rule). Suggested order: RUG_ORDER_V111.md (results in REPORT_V111.md).

Checked against the Pi launcher (ppo_suspended_test.py, 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only stop when `--script` (or you: key s) asks. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged. V19 session walkers walk at their bundle's own walk_v_cmd (V111 0.025; V112 / V113 up to 0.05 m/s, as trained), whatever --floor-speed says; the Pi command range [0, 0.05] and every Pi safety stop are unchanged.



## 1. Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_speedsters_v111_20261216_r2.zip ~/Desktop/BlueBot_speedsters_v111_20261216_r2.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: verify the checksum and unpack
```
cd ~ && sha256sum -c BlueBot_speedsters_v111_20261216_r2.zip.sha256
python3 -m zipfile -e BlueBot_speedsters_v111_20261216_r2.zip ~/bluebot_speedsters_v111_20261216_r2
```

## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)
```
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v111_w1_g0_81200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v111_w2_g1_86800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v111_final_g1_94747k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v112_w1_g0_81200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v112_w2_g0_87200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v112_final_g0_95479k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v113_w1_g0_81200k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v113_w2_g1_86800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v111_20261216_r2/pi_install/v19_sess_v113_final_g1_94919k && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v111_|v112_|v113_"
```

## 4. Pi: test each walker

### v19_sess_v111_w1_g0_81200k (V111 w1 g0_81200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v111_w1_g0_81200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v111_w2_g1_86800k (V111 w2 g1_86800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v111_w2_g1_86800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_w2_g1_86800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_w2_g1_86800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v111_final_g1_94747k (V111 final g1_94747k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v111_final_g1_94747k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_final_g1_94747k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v111_final_g1_94747k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v112_w1_g0_81200k (V112 w1 g0_81200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v112_w1_g0_81200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v112_w2_g0_87200k (V112 w2 g0_87200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v112_w2_g0_87200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_w2_g0_87200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_w2_g0_87200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v112_final_g0_95479k (V112 final g0_95479k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v112_final_g0_95479k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_final_g0_95479k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v112_final_g0_95479k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v113_w1_g0_81200k (V113 w1 g0_81200k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v113_w1_g0_81200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_w1_g0_81200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v113_w2_g1_86800k (V113 w2 g1_86800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v113_w2_g1_86800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_w2_g1_86800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_w2_g1_86800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v113_final_g1_94919k (V113 final g1_94919k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v113_final_g1_94919k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_final_g1_94919k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v113_final_g1_94919k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

Afterwards copy the new `ppo_floor_*.json` logs to the Mac (speed, pitch and lift are measured from them; they also feed hw_analysis.py).
