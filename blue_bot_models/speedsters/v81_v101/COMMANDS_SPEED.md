# SPEEDSTERS physical test commands: V81 / V101

Every finished model has a bundle (standing rule). Suggested order: see REPORT_V81_V101.md.

Checked against the Pi launcher (ppo_suspended_test.py, 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only stop when `--script` (or you: key s) asks. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged. The command speed stays 0.025 m/s (the bundles were trained with it; the extra speed comes from the policy).

**V100 / V101 are runners trained without gait constraints: keep a hand ready for the first runs, start on the rug.**

## 1. Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_speedsters_v81_v101_20261214.zip ~/Desktop/BlueBot_speedsters_v81_v101_20261214.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: verify the checksum and unpack
```
cd ~ && sha256sum -c BlueBot_speedsters_v81_v101_20261214.zip.sha256
python3 -m zipfile -e BlueBot_speedsters_v81_v101_20261214.zip ~/bluebot_speedsters_v81_v101_20261214
```

## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)
```
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v81_w1_g0_50800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v81_w2_g1_58000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v81_final_g1_64414k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v101_w1_g0_48800k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v101_w2_g1_56000k && bash install_on_pi.sh
cd ~/bluebot_speedsters_v81_v101_20261214/pi_install/v19_sess_v101_final_g1_62536k && bash install_on_pi.sh
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v81_|v101_"
```

## 4. Pi: test each walker

### v19_sess_v81_w1_g0_50800k (V81 w1 g0_50800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v81_w1_g0_50800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_w1_g0_50800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_w1_g0_50800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v81_w2_g1_58000k (V81 w2 g1_58000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v81_w2_g1_58000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_w2_g1_58000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_w2_g1_58000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v81_final_g1_64414k (V81 final g1_64414k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v81_final_g1_64414k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_final_g1_64414k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v81_final_g1_64414k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v101_w1_g0_48800k (V101 w1 g0_48800k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v101_w1_g0_48800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_w1_g0_48800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_w1_g0_48800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v101_w2_g1_56000k (V101 w2 g1_56000k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v101_w2_g1_56000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_w2_g1_56000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_w2_g1_56000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

### v19_sess_v101_final_g1_62536k (V101 final g1_62536k)
```
cd ~/bluebot_walk_v13_ism330
# read-only rehearsal (nothing moves; opens the floor gate for this walker)
python3 ppo_suspended_test.py --walker v19_sess_v101_final_g1_62536k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
# continuous 30 s rug walk (no automatic stop)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_final_g1_62536k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"
# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v101_final_g1_62536k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"
```

Afterwards copy the new `ppo_floor_*.json` logs to the Mac (speed, pitch and lift are measured from them; they also feed hw_analysis.py).
