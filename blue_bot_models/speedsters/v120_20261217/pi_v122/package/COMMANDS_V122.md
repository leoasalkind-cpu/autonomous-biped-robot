# V122 run walker (V122 at checkpoint 52000k): floor test commands

## What gets installed
The install adds three things to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`ppo_run_v122.py`:** a separate launcher that runs V122 only. `ppo_suspended_test.py` and every other walker stay exactly as they are.
- **`bluebot_deploy/table_ref.py`:** feeds teacher A7's running cycle (0.7 s, read 80 ms ahead) to the controller in place of the walking pattern.
- **`artifacts/walkers/v122_run_52000k/`:** the V122 policy and the A7 cycle.

During a V122 run only:
- **Knee limit:** the knees may bend to 85°, which is what V122 trained with. Your recording showed they bend by hand to 104° (left) and 113° (right).
- **Safety stops:** `--no-motion-stops` switches off the gyro, tilt, heading, target-jump and stall stops.

These stay on in every run:
- the stops for stale IMU or servo data, a missing servo, and servo temperature;
- the watchdog;
- Ctrl+C;
- torque off at the end;
- the servo power switch.

This is package r2: it is built on the Pi's own current launcher (copied read-only on 12-17 at 11:39), because the first package was built on the 12-10 version and the install refused it. The Pi's floor limits (12-14) are a gyro stop of 4 rad/s, which matches V122's training, a heading limit of 40° (80° while walking) and a forward tilt limit of 20°. `--no-motion-stops` switches these off for this run only.

The install refuses to run if any file it would add already exists. It also refuses if the Pi's launcher or core modules differ from the versions it was built on; if that happens, send those files to the Mac.

**In simulation, starting from standing:** 11 of 40 starts (28 %) ran the full 10 s at 42–54 cm/s. Most failures happen in the first second, as the robot jumps from the standing crouch into its first running pose. Expect falls; that is what the wire is for.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V122_floor_test_20261217/bluebot_v122_run_20261217_r2.zip ~/Desktop/BlueBot_V122_floor_test_20261217/bluebot_v122_run_20261217_r2.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file, unpack it and install
The install ends with a self-test on a simulated servo bus, so nothing moves. Expect `SELF-TEST PASS`.
```
cd ~ && sha256sum -c bluebot_v122_run_20261217_r2.zip.sha256
python3 -m zipfile -e bluebot_v122_run_20261217_r2.zip ~/
bash ~/bluebot_v122_run_20261217_r2/install_v122.sh
```

## 4. Pi: rehearsal (nothing moves; required before the floor)
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for this walker.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v122.py --walker v122_run_52000k --seconds 5
```

## 5. Pi: floor run, held by the wire
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v122.py --walker v122_run_52000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 10 --no-motion-stops --trial-note "V122 first run, wire"
```
What happens:
1. When you start it, the robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start line, standing on its feet with the wire slack enough for a 2 s check (tilt ≤ 10°, joints within 4° of home, still). Press **Enter**.
4. It runs for 10 s at the speed it trained at, then returns to home and turns the torque off.

To stop it at any time, press Ctrl+C or use the servo power switch. `--floor-seconds` can be up to 15. To keep some stops on, use the individual options instead of `--no-motion-stops`: `--no-gyro-stop`, `--no-tilt-stop`, `--no-heading-stop`, `--no-jump-stop`, `--no-stall-stop`.

## 6. Leave the Pi
```
exit
```

## 7. Mac: fetch the logs
Each run writes a log and a stop plot; Claude analyses them from here.
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v122_run_52000k_*' ~/Desktop/BlueBot_V122_floor_test_20261217/
```
