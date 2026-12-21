# V62 physical test commands (12-12): exact pitch target 13 / 14 deg from V60.2

Walkers: v19_sess_v62_1_pitch_13_6858k, v19_sess_v62_2_pitch_14_5036k

The Pi floor tilt rule (20 deg forward, 15 deg roll / backward) and every other safety stop are unchanged.

## Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v62_20261212/pi_install/v19_sess_v62_1_pitch_13_6858k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v62_20261212/pi_install/v19_sess_v62_2_pitch_14_5036k leo@192.168.1.21:~/
```

## Pi: install (add-only, sha256 checked)
```
cd ~/v19_sess_v62_1_pitch_13_6858k && bash install_on_pi.sh
cd ~/v19_sess_v62_2_pitch_14_5036k && bash install_on_pi.sh
```

## Pi: test each (suspended check, then the floor trial on the rug)
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_1_pitch_13_6858k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v62_2_pitch_14_5036k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"

```
