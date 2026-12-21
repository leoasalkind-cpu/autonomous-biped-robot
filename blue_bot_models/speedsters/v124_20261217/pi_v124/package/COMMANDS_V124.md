# V124 walk → jog → run from standing: floor test commands

## What gets installed
The install adds these files to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`ppo_run_v124.py`:** a separate launcher that runs the V124 walkers only. `ppo_suspended_test.py`, `ppo_run_v122.py` and every other walker stay exactly as they are.
- **`bluebot_deploy/family_ref.py` and `bluebot_deploy/speed_gov.py`:** together they make the gait reference:
  - The reference blends 7 teacher gaits, from a 10 cm/s walk to a 58 cm/s run.
  - It fades in from the home crouch over 0.5 s.
  - The speed plan (below) chooses which gait is used at each moment.
- **`artifacts/walkers/`:** the five walkers listed below.

### The speed plan (`--pace`)
- **`self`:** the speed rises naturally.
  - The robot estimates its own speed from how fast the standing foot moves backwards under the hip (servo angles + IMU).
  - The plan stays 0.06 m/s ahead of that estimate. Walk, jog and run therefore come when the robot actually reaches those speeds.
  - After a stumble, the plan drops back to a slower gait.
  - This is the default for the V124c walkers.
- **`time`:** a fixed ramp.
  - The robot walks slowly (10 cm/s) for 0.3 s, then speeds up by `--accel` m/s each second (default 0.10) until it reaches its top speed.
  - This is the default for V124 and V124b.

Use `--pace time` whenever the feet are not carrying the robot. The `self` speed estimate reads the legs, so while the wire holds the robot's weight it sees the legs sweeping and speeds up as if the robot were running.

### During a V124 run only
- **Knee limit:** the knees may bend to 85°, as trained. Your recording showed they bend by hand to 104° (left) and 113° (right).
- **Safety stops:** `--no-motion-stops` switches off the gyro, tilt, heading, target-jump and stall stops.

These stay on in every run:
- the stops for stale IMU or servo data, a missing servo, and servo temperature;
- the watchdog;
- Ctrl+C;
- torque off at the end;
- the servo power switch.

The install refuses to run if any file it would add already exists. It also refuses if the Pi's launcher or core modules differ from the versions it was built on (copied from this Pi on 12-17 at 11:39, the same versions as the V122 package). If that happens, send the files it lists to the Mac.

## The walkers
All figures are from simulation, with real servo speed and bus timing, starting from standing, over 96 starts each. Order of testing: start with 1; 2 and 3 are the faster ones.

| # | Walker | Default plan | Top speed | Full 12 s runs | Same, weak right hip servo | Distance in 12 s | Drift |
|---|---|---|---|---|---|---|---|
| 1 | `v124b_20000k` (most reliable) | time | 0.45 m/s | 77/96 | 55/96 | 4.2 m | 3.3 cm/m |
| 2 | `v124c_16000k` (self-paced pick) | self | 0.53 m/s | 64/96 | 43/96 | 4.7 m | 3.3 cm/m |
| 3 | `v124c_final_27756k` (fastest) | self | 0.53 m/s | 55/96 | 36/96 | 4.8 m | 3.8 cm/m |
| 4 | `v124b_24000k` (V124b last) | time | 0.45 m/s | 63/96 | 62/96 | 4.2 m | 2.9 cm/m |
| 5 | `v124_12000k` (V124 last) | time | 0.45 m/s | 54/96 | 53/96 | 3.3 m | 8.5 cm/m |

**Floor space:** in 12 s the robot covers 4–5 m, so it needs about 6 m of floor. With `--floor-seconds 8` it covers about 2.5–3 m. The maximum run length is 15 s.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V124_run_20261217/bluebot_v124_run_20261217.zip ~/Desktop/BlueBot_V124_run_20261217/bluebot_v124_run_20261217.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file, unpack it and install
The install ends with a self-test of each walker on a simulated servo bus, so nothing moves. Expect `SELF-TEST PASS` five times.
```
cd ~ && sha256sum -c bluebot_v124_run_20261217.zip.sha256
python3 -m zipfile -e bluebot_v124_run_20261217.zip ~/
bash ~/bluebot_v124_run_20261217/install_v124.sh
```

## 4. Pi: rehearsal (nothing moves; required before the floor, once per walker)
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for that walker.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v124b_20000k --seconds 5
```

## 5. Pi: floor run, with the wire
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v124b_20000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V124b 20000k, wire"
```
For the V124c walkers, change the walker name and the note. They use `self` pacing unless you add `--pace time`.
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v124c_16000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V124c 16000k self pace, wire"
```

What happens:
1. When you start it, the robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start line, standing on its feet. The wire must be slack enough for a 2 s check (tilt ≤ 10°, joints within 4° of home, still). Press **Enter**.
4. The gait fades in from the crouch, starts as a slow walk and speeds up through jog to run. At the end it returns to home and turns the torque off.

Keep the wire slack once the robot is on the floor; with `self` pacing, a wire carrying weight makes the plan speed up too early.

To stop it at any time, press Ctrl+C or use the servo power switch. To keep some stops on, use the individual options instead of `--no-motion-stops`: `--no-gyro-stop`, `--no-tilt-stop`, `--no-heading-stop`, `--no-jump-stop`, `--no-stall-stop`. V124 trained without a gyro stop, and its body rotation while running often goes above the Pi's 4 rad/s limit.

Each tick of the log records the planned speed (`v_plan_mps`), the robot's speed estimate (`v_est_mps`) and the gait period, so the speed-up can be checked afterwards.

## 6. Leave the Pi
```
exit
```

## 7. Mac: fetch the logs
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v124*' ~/Desktop/BlueBot_V124_run_20261217/
```
