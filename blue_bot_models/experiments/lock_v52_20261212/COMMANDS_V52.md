# V52 physical test commands (12-12)

Walkers: v19_sess_v52_lock_1in10_2972k, v19_sess_v52_lock_1in30_800k, v19_sess_v52_lock_1in100_1400k, v19_sess_v52_lock_off_2187k

All Pi safety stops (floor tilt rule, watchdogs) are unchanged.

## Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/lock_v52_20261212/pi_install/v19_sess_v52_lock_1in10_2972k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/lock_v52_20261212/pi_install/v19_sess_v52_lock_1in30_800k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/lock_v52_20261212/pi_install/v19_sess_v52_lock_1in100_1400k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/lock_v52_20261212/pi_install/v19_sess_v52_lock_off_2187k leo@192.168.1.21:~/
```

## Pi: install (add-only, sha256 checked)
```
cd ~/v19_sess_v52_lock_1in10_2972k && bash install_on_pi.sh
cd ~/v19_sess_v52_lock_1in30_800k && bash install_on_pi.sh
cd ~/v19_sess_v52_lock_1in100_1400k && bash install_on_pi.sh
cd ~/v19_sess_v52_lock_off_2187k && bash install_on_pi.sh
```

## Pi: test each (suspended check, then the floor trial on the rug, then a stop test)
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in10_2972k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in10_2972k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in10_2972k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in30_800k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in30_800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in30_800k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in100_1400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in100_1400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_1in100_1400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

python3 ppo_suspended_test.py --walker v19_sess_v52_lock_off_2187k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_off_2187k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v52_lock_off_2187k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

```
