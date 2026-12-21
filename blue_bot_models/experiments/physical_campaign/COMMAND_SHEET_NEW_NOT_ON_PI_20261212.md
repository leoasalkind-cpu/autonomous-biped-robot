# New walkers not yet tested on the robot and not yet on the Pi (12-12)

7 session walkers (Walk_Forward / Stop_and_Stand), newest and best first:
v19_sess_v50_10_friction_steangth_5400k, v19_sess_v50_6_friction_steangth_19200k, v19_sess_v50_8_friction_steangth_7200k,
v19_sess_v50_4_friction_steangth_5400k, v19_sess_v41p2_40800k, v19_sess_v40_38800k, v19_sess_v40_26400k.

## 1. Mac: copy the 7 install folders to the Pi

```
cd ~/Desktop && unzip -o BlueBot_v50_rug_test_20261212.zip -d BlueBot_v50_rug_test
scp -i ~/.ssh/id_ed25519_bluebot -r ~/Desktop/BlueBot_v50_rug_test/pi_install/v19_sess_v50_* ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/f1_speed_20261210/pi_install_v19_sess_v4* leo@192.168.1.21:~/
```

## 2. Pi: install (add-only, sha256 checked, refuses to overwrite)

```
for d in ~/v19_sess_v50_* ~/pi_install_v19_sess_v4*; do (cd "$d" && bash install_on_pi.sh); done
ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v50_|v40_|v41p2"
```
Expect `sha256 check: OK` 7 times and 7 names in the list.

## 3. Pi: test each walker (suspended check with the robot hanging, then the floor trial)

```
cd ~/bluebot_walk_v13_ism330
W=v19_sess_v50_10_friction_steangth_5400k      # then the next name from the list above
python3 ppo_suspended_test.py --walker $W --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker $W --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30
```

## Maybe: the 12-09 Columbia walkers (only if not on the Pi)

Check: `ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "v13_2_strait|v19_2_straiter"` - if nothing, install:
```
# Mac
scp -i ~/.ssh/id_ed25519_bluebot ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209/bluebot_columbia_20261209.tar.gz ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209/bluebot_columbia_20261209.tar.gz.sha256 leo@192.168.1.21:~/
# Pi
cd ~ && sha256sum -c bluebot_columbia_20261209.tar.gz.sha256 && tar -xzf bluebot_columbia_20261209.tar.gz && cd ~/bluebot_columbia_20261209 && sha256sum -c SHA256SUMS --quiet && bash install_on_pi.sh
```
Then test v13_2_strait_7000k (plain walker: suspended check without `--script`, floor `--floor-seconds 15`), v19_2_straiter_sym_3000k and
v19_2_straiter_4000k (session walkers, same commands as above).
