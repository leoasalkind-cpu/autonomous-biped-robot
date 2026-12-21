# V131 rug walkers: rug test commands (12-20)

Paste the commands one block at a time. Each block is one command.

## What gets installed
The install adds to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`artifacts/walkers/`:** the six V131 walkers below (new folders only).
- **The V124 launcher `ppo_run_v124.py` and `bluebot_deploy/family_ref.py`, `bluebot_deploy/speed_gov.py`:** byte for byte the V124 package's versions.
  - If V124, V126, V127 or V130 is already installed, they are identical and stay as they are.
  - If they are not installed, they are added.
  - If a different version is there, the install refuses and installs nothing.

The install also refuses if any of these walkers already exists, or if the Pi's core code differs from the 12-17 version the launcher was built on. It ends with a self-test of every walker on a simulated servo bus, so nothing moves.

**The control walker is the parent, `v130_b_20000k`, from the V130 package** (`~/Desktop/BlueBot_V130_stable_20261219`). Step 4 checks whether it is on the Pi; if not, install the V130 package first with its own `COMMANDS_V130.md` (steps 1–5).

Every walker runs exactly like the V126–V130 walkers:
- `self` speed plan, lead 0.03 m/s;
- knees to 85°;
- top speed 0.53 m/s sim;
- same observation, same launcher.

What changed in training: soft, sinking floors in many episodes, plus one extra reward per strategy:
- **steps** rewards placing the foot where it catches the body (capture point);
- **calm** punishes getting close to a fall (a barrier on lean and rotation);
- **smooth** punishes jerky joint commands.

## The six walkers
| Walker | Strategy | In simulation (ranking + fresh seeds combined) |
|---|---|---|
| **`v131_smooth_4000k`** | smooth, best | **The best overall.** Soft floors 397 of 576 vs the parent's 282, thick rug 42 vs 13 of 192, hard floor 516 vs 515 of 576 (the only V131 walker that does not lose hard-floor reliability), disturbance test 146 vs 128 of 288. **About 13 % slower** (0.36 vs 0.41 m/s sim). |
| **`v131_steps_24000k`** | steps, best | Soft floors 335, disturbance test 146 (81 % of disturbances survived), speed 0.43. Weaker on a slippery hard floor (137 vs 170 of 192 at mu 1.0). |
| **`v131_calm_8000k`** | calm, best | Soft floors 367 (rug soft 160 vs 96 of 192), the fastest (0.45). The weakest on a slippery hard floor (123 vs 170) and with the weak right hip (78 vs 88 of 96). |
| `v131_smooth_final_29556k` | smooth, final | **The best on the thick rug** (64 vs 13 of 192) but the slowest (0.33) and weaker on disturbances (123). |
| `v131_steps_final_29430k` | steps, final | Below its best everywhere; for completeness. |
| `v131_calm_final_29408k` | calm, final | Soft floors 319, disturbance test 142; fails on the thick rug (5 of 192). |

## Rug test order (fair comparison)
**Same rug, same start mark, same walking direction** (rug pile has a direction), same `--floor-seconds` and same wire handling for every run. Every walker runs once per round. The order changes each round, so battery drop and rug wear do not favour one walker.

**Main comparison: parent + the three bests, 3 rounds = 3 runs each (12 runs):**

| Round | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| 1 | parent `v130_b_20000k` | `v131_steps_24000k` | `v131_calm_8000k` | `v131_smooth_4000k` |
| 2 | `v131_smooth_4000k` | `v131_calm_8000k` | `v131_steps_24000k` | parent `v130_b_20000k` |
| 3 | `v131_calm_8000k` | parent `v130_b_20000k` | `v131_smooth_4000k` | `v131_steps_24000k` |

Run the servo supply check (step 6) before each round. If it reads below about 11.5 V, charge the battery before the next round.

**Optional second comparison: the three finals with the parent again**, same scheme:

| Round | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| 4 | parent | `v131_smooth_final_29556k` | `v131_calm_final_29408k` | `v131_steps_final_29430k` |
| 5 | `v131_steps_final_29430k` | `v131_calm_final_29408k` | `v131_smooth_final_29556k` | parent |
| 6 | `v131_calm_final_29408k` | parent | `v131_steps_final_29430k` | `v131_smooth_final_29556k` |

If the rug is thick or very soft (the feet visibly sink), run `v131_smooth_final_29556k` in round 4 even if you skip the rest.

For every run, write down:
- finished or not;
- if not: when (seconds after the gait starts) and which way it fell (forward, backward, left, right);
- whether a stumble was caught;
- the distance walked on the rug.

**Rug length:** in simulation these walkers cover about 3.5–4.5 m on a soft rug in 12 s. If the rug is shorter, use `--floor-seconds 8` (about 2–2.5 m) for **every** run, not just some.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V131_rug_20261220/bluebot_v131_rug_20261220.zip ~/Desktop/BlueBot_V131_rug_20261220/bluebot_v131_rug_20261220.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file
```
cd ~ && sha256sum -c bluebot_v131_rug_20261220.zip.sha256
```

## 4. Pi: check that the control walker (parent) is installed
It should print `v130_b_20000k`. If it prints nothing, install the V130 package first (`COMMANDS_V130.md`, steps 1–5), then come back here.
```
ls ~/bluebot_walk_v13_ism330/artifacts/walkers/ | grep v130_b_20000k
```

## 5a. Pi: unpack the V131 package
```
python3 -m zipfile -e bluebot_v131_rug_20261220.zip ~/
```

## 5b. Pi: install
Expect `SELF-TEST PASS` six times. If V124–V130 is installed, it also prints `already installed (identical)` three times.
```
bash ~/bluebot_v131_rug_20261220/install_v131.sh
```

## 6. Pi: check the servo link and power (before the first run and before each round)
The servo adapter must be listed. This line must end in `usb-0:1.3:1.0-port0`:
```
ls -l /dev/serial/by-path/
```
With the battery on, all eight servos should read about 11.8–12 V. If they read 4 V, the battery path to the servos is still open: fix that before going on. If they read below about 11.5 V, charge the battery first.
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
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for that walker. Do not start a floor run for a walker whose rehearsal did not pass.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v130_b_20000k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_steps_24000k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_calm_8000k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_smooth_4000k --seconds 5
```
For the optional finals:
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_smooth_final_29556k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_calm_final_29408k --seconds 5
```
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v131_steps_final_29430k --seconds 5
```

## 8. Pi: rug runs, with the wire (round 1 shown)
Run them in the order of the table above. For later rounds, keep the same commands and change only the round number in the note.
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v130_b_20000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, parent v130_b_20000k, round 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_steps_24000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, steps 24000k, round 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_calm_8000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, calm 8000k, round 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_smooth_4000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, smooth 4000k, round 1"
```
Optional finals (rounds 4–6):
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_smooth_final_29556k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, smooth final, round 4"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_calm_final_29408k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, calm final, round 4"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v131_steps_final_29430k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V131 rug test, steps final, round 4"
```

What happens (as with V124–V130):
1. The robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start mark on the rug, standing on its feet, with the wire slack. Press **Enter** after the 2 s check passes.
4. The gait fades in, starts slowly and speeds up. At the end it returns to home and turns the torque off.

Keep the wire slack once the robot is on the rug: with `self` pacing, a wire carrying weight makes the plan speed up too early.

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
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v131_*' ~/Desktop/BlueBot_V131_rug_20261220/
```
And the parent's runs:
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v130_b_20000k_*' ~/Desktop/BlueBot_V131_rug_20261220/
```
