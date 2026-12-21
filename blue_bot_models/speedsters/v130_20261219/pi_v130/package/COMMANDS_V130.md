# V130 stable walkers: floor test commands (12-19)

Paste the commands one block at a time.

## What gets installed
The install adds to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`artifacts/walkers/`:** the four V130 walkers below (new folders only).
- **The V124 launcher `ppo_run_v124.py` and `bluebot_deploy/family_ref.py`, `bluebot_deploy/speed_gov.py`:** byte for byte the V124 package's versions.
  - If V124, V126 or V127 is already installed, they are identical and stay as they are.
  - If they are not installed, they are added.
  - If a different version is there, the install refuses and installs nothing.

The install also refuses if any of these walkers already exists, or if the Pi's core code differs from the 12-17 version the launcher was built on. It ends with a self-test of every walker on a simulated servo bus, so nothing moves.

**Their parent, `v127_a_16000k`, comes from the V127 package.** Install that too if you want it as the comparison on the same floor.

Every walker runs exactly like the V126 and V127 walkers:
- `self` speed plan, lead 0.03 m/s;
- knees to 85°;
- top speed 0.53 m/s sim;
- same observation, same launcher.

What changed in training: more exploration (so new recovery moves can be found). Run B also got a bonus for being back in balanced walking 1 s after a disturbance.

## Which walker first
| Order | Walker | Why |
|---|---|---|
| 1 | **`v130_b_20000k`** | The most reliable walker so far in simulation: 515 of 576 normal runs vs 472 for its parent, the fewest startup falls (15 vs 35), and 128 vs 113 of 288 disturbance tests. It is about 12 % slower (0.415 vs 0.469 m/s sim). It is also the parent of tonight's V131 rug models. |
| 2 | **`v130_a_24000k`** | The best at recovering (130 of 288 disturbance tests, 66 % of trips survived vs 61 %) and as fast as the parent (0.476). Normal walking 496 of 576. |
| 3 | `v127_a_16000k` (V127 package) | The parent, 3 runs, as the comparison on the same floor and day. |
| 4 | `v130_a_final_27644k`, `v130_b_final_27464k` | For completeness. B's final is the slowest (0.388 m/s sim). |

Run each walker 3 times. In the trial note, record:
- whether it finished;
- if not, when and which way it fell;
- whether a stumble was caught.

**Floor space:** about 4.5–5 m in 12 s in simulation, so about 6 m. With `--floor-seconds 8`, about 3 m.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V130_stable_20261219/bluebot_v130_stable_20261219.zip ~/Desktop/BlueBot_V130_stable_20261219/bluebot_v130_stable_20261219.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file
```
cd ~ && sha256sum -c bluebot_v130_stable_20261219.zip.sha256
```

## 4. Pi: unpack it
```
python3 -m zipfile -e bluebot_v130_stable_20261219.zip ~/
```

## 5. Pi: install
Expect `SELF-TEST PASS` four times. If V124, V126 or V127 is installed, it also prints `already installed (identical)` three times.
```
bash ~/bluebot_v130_stable_20261219/install_v130.sh
```

## 6. Pi: check the servo link and power first
The servo adapter must be listed. This line must end in `usb-0:1.3:1.0-port0`:
```
ls -l /dev/serial/by-path/
```
With the battery on, all eight servos should read about 11.8–12 V. 4 V means the battery path to the servos is still open: fix that before going on.
```
cd ~/bluebot_walk_v13_ism330 && python3 -c "
import json
from bluebot_deploy.hardware_pi import ServoReader
b = json.load(open('hardware_config.json'))['servo_bus']
r = ServoReader(b['port'], b['baud'], b['timeout_s'])
for sid in range(1, 9):
    try: print('servo', sid, 'supply', r.voltage_v(sid), 'V')
    except Exception as e: print('servo', sid, 'no answer:', e)
r.close()
"
```

## 7. Pi: rehearsal (nothing moves; required before the floor, once per walker)
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for that walker.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v130_b_20000k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v130_a_24000k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v130_a_final_27644k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v130_b_final_27464k --seconds 5
```

## 8. Pi: floor runs, with the wire
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v130_b_20000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V130 b 20000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v130_a_24000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V130 a 24000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_a_16000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 a 16000k (V130 parent), wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v130_a_final_27644k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V130 a final, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v130_b_final_27464k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V130 b final, wire, run 1"
```
For runs 2 and 3, change only the run number in the note.

What happens (as with V124–V127):
1. The robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start line, standing on its feet, with the wire slack. Press **Enter** after the 2 s check passes.
4. The gait fades in, starts slowly and speeds up. At the end it returns to home and turns the torque off.

Keep the wire slack once the robot is on the floor: with `self` pacing, a wire carrying weight makes the plan speed up too early. Use `--pace time` whenever the feet are not carrying the robot.

To stop it at any time, press Ctrl+C or use the servo power switch.

`--no-motion-stops` switches off the gyro, tilt, heading, target-jump and stall stops, as in the earlier commands. These stay on in every run:
- the stops for stale IMU or servo data, a missing servo and servo temperature;
- the watchdog;
- Ctrl+C;
- torque off at the end;
- the servo power switch.

## 9. Leave the Pi
```
exit
```

## 10. Mac: fetch the logs
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v130_*' ~/Desktop/BlueBot_V130_stable_20261219/
```
If you also ran the parent:
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v127_a_16000k_*' ~/Desktop/BlueBot_V130_stable_20261219/
```
