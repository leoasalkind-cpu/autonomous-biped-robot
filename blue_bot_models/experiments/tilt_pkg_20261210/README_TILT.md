# Blue Bot: tilt-fix walker package, 2026-12-10

This package adds one walker, `v13_line_tilt_6258k`, **next to** the existing ones in `~/bluebot_walk_v13_ism330/artifacts/walkers/`. No launcher file, config, default walker or existing bundle is changed.

`v13_line_tilt_6258k` is the child of `v13_cl_str_4000k` trained on 12-09 with a cost on forward pitch above 13°. On held-out simulated parquet walks of 30 s, time above 13° (estimated) dropped from 1.60 s to 0.40 s per walk, with no falls, about the same speed and about the same number of completed walks. It still drifts diagonally, the same as the parent. The floor runs below measure that drift angle on the real robot, so the heading trim can be set.

Hashes: `MANIFEST.json` gives the walking-policy hash and the bundle hash (what the launcher prints and the floor gate checks). `SHA256SUMS` covers every file.

## 1. Transfer

Mac: check the archive
```
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/tilt_pkg_20261210 && shasum -a 256 -c bluebot_tilt_20261210.tar.gz.sha256
```
Mac: copy it to the Pi (192.168.1.21 is the home address)
```
PI=leo@192.168.1.21; scp -i ~/.ssh/id_ed25519_bluebot ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/tilt_pkg_20261210/bluebot_tilt_20261210.tar.gz ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/tilt_pkg_20261210/bluebot_tilt_20261210.tar.gz.sha256 "$PI":~/
```

## 2. Unpack, verify, install (Pi; nothing moves)

```
cd ~ && sha256sum -c bluebot_tilt_20261210.tar.gz.sha256 && tar -xzf bluebot_tilt_20261210.tar.gz && cd ~/bluebot_tilt_20261210 && sha256sum -c SHA256SUMS --quiet && echo PACKAGE OK
```
```
cd ~/bluebot_tilt_20261210 && bash install_on_pi.sh
```
Expect `INSTALL OK`.
```
cd ~/bluebot_tilt_20261210 && bash verify_on_pi.sh
```
Expect `FAKE CHECKS OK`. The `POWERED-PPO GATE: FAIL` line inside a `--fake` log is normal.

## 3. Torque-off rehearsal (Pi, nothing moves)

Run this right before the powered trials of each walker. The floor gate needs that walker's latest rehearsal to pass.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_suspended_test.py --walker v13_line_tilt_6258k --seconds 5 --command 0.025
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_suspended_test.py --walker v13_cl_str_4000k --seconds 5 --command 0.025
```
If a gate fails on reads per tick, rest 20 s and run it again.

## 4. Drift measurement on the floor (you launch; usual workflow: Enter 1 suspended, Enter 2 lowered)

Set `--cover` to the actual cover. V13 plain walkers are limited to 15 s on the floor (`floor_limits.json`), which is about 1 m of walking.

Setup:
1. Tape a straight line about 1.5 m long on the floor.
2. Place the torso centre (midway between the feet) over the start of the tape, facing exactly along it. The Pi takes the direction at the first walking tick as straight ahead.

Tilt-fix walker:
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_line_tilt_6258k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 15
```
Parent, for comparison:
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_cl_str_4000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 15
```

After each walk, measure:
- **a, forward:** along the tape, from the start mark to the point level with the torso centre.
- **b, sideways:** at right angles from the tape to the torso centre. Note left or right, seen from behind the robot.

The drift angle is atan(b / a). Do 3 walks per walker per floor (parquet, then rug), and note the time of each walk.

Every protection is unchanged. Ctrl+C, any safety stop and the power cutoff all end in torque off.

## 5. Copy the logs back (Mac)

```
PI=leo@192.168.1.21; scp -i ~/.ssh/id_ed25519_bluebot "$PI":~/bluebot_walk_v13_ism330/logs/ppo_floor_v13_*_20261210_*.json ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/physical_campaign/floor_logs/
```
Each log has the nose heading for every tick. Together with a and b, that gives the path angle, the nose angle and the sideways crab between them.
