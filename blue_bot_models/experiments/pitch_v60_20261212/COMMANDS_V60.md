# V60 physical test commands (12-12)

Walkers: v19_sess_v60_2_pitch_8_13_2162k, v19_sess_v60_3_pitch_10_13_3104k, v19_sess_v60_5_pitch_8_13_1400k, v19_sess_v60_6_pitch_10_13_2200k

## Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v60_20261212/pi_install/v19_sess_v60_2_pitch_8_13_2162k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v60_20261212/pi_install/v19_sess_v60_3_pitch_10_13_3104k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v60_20261212/pi_install/v19_sess_v60_5_pitch_8_13_1400k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/pitch_v60_20261212/pi_install/v19_sess_v60_6_pitch_10_13_2200k leo@192.168.1.21:~/
```

## Pi: install (add-only, sha256 checked)
```
cd ~/v19_sess_v60_2_pitch_8_13_2162k && bash install_on_pi.sh
cd ~/v19_sess_v60_3_pitch_10_13_3104k && bash install_on_pi.sh
cd ~/v19_sess_v60_5_pitch_8_13_1400k && bash install_on_pi.sh
cd ~/v19_sess_v60_6_pitch_10_13_2200k && bash install_on_pi.sh
```

## Pi: test each (suspended check, then the floor trial on the rug)
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_2_pitch_8_13_2162k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30

python3 ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_3_pitch_10_13_3104k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30

python3 ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_5_pitch_8_13_1400k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30

python3 ppo_suspended_test.py --walker v19_sess_v60_6_pitch_10_13_2200k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v60_6_pitch_10_13_2200k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30

```
