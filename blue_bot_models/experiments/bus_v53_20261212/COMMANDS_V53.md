# V53 physical test commands (12-12)

Walkers: v19_sess_v53_one_controller_4560k, v19_sess_v53_two_controllers_1357k

v53_two_controllers was trained for the planned second servo controller (4 + 4 servos, ~31 Hz per servo). On today's single controller it gets ~16 Hz like every other walker; test it anyway, and again once the second controller is installed.

All Pi safety stops (floor tilt rule, watchdogs) are unchanged.

## Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/bus_v53_20261212/pi_install/v19_sess_v53_one_controller_4560k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/bus_v53_20261212/pi_install/v19_sess_v53_two_controllers_1357k leo@192.168.1.21:~/
```

## Pi: install (add-only, sha256 checked)
```
cd ~/v19_sess_v53_one_controller_4560k && bash install_on_pi.sh
cd ~/v19_sess_v53_two_controllers_1357k && bash install_on_pi.sh
```

## Pi: test each (suspended check, then the floor trial on the rug, then a stop test)
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v53_one_controller_4560k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v53_one_controller_4560k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v53_one_controller_4560k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

python3 ppo_suspended_test.py --walker v19_sess_v53_two_controllers_1357k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v53_two_controllers_1357k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v53_two_controllers_1357k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

```
