# V61 left-turn physical test commands (12-12)

Walkers: v19_sess_v61_1_pitch_6_13_1000k, v19_sess_v61_2_pitch_8_13_1600k, v19_sess_v61_3_pitch_10_13_1000k

Each = v19_sess_w6000k with only the turn network replaced. Turns are accepted only from the standing hold, so the test walks 4 s, stops, stands, then turns left at 8 s (P50 profile ~12 s + finish + brake + stand).

## Mac: copy to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/turn_v61_20261212/pi_install/v19_sess_v61_1_pitch_6_13_1000k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/turn_v61_20261212/pi_install/v19_sess_v61_2_pitch_8_13_1600k leo@192.168.1.21:~/
scp -i ~/.ssh/id_ed25519_bluebot -r /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/turn_v61_20261212/pi_install/v19_sess_v61_3_pitch_10_13_1000k leo@192.168.1.21:~/
```

## Pi: install (add-only, sha256 checked)
```
cd ~/v19_sess_v61_1_pitch_6_13_1000k && bash install_on_pi.sh
cd ~/v19_sess_v61_2_pitch_8_13_1600k && bash install_on_pi.sh
cd ~/v19_sess_v61_3_pitch_10_13_1000k && bash install_on_pi.sh
```

## Pi: test each (suspended check, then the floor test on the rug)
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v61_1_pitch_6_13_1000k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_1_pitch_6_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left

python3 ppo_suspended_test.py --walker v19_sess_v61_2_pitch_8_13_1600k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_2_pitch_8_13_1600k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left

python3 ppo_suspended_test.py --walker v19_sess_v61_3_pitch_10_13_1000k --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v61_3_pitch_10_13_1000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left

```
