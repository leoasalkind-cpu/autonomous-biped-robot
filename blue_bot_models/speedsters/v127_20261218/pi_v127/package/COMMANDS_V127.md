# V127 recovery walkers: floor test commands (12-19)

## What gets installed
The install adds to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`artifacts/walkers/`:** the five V127 walkers below (new folders only).
- **The V124 launcher `ppo_run_v124.py` and `bluebot_deploy/family_ref.py`, `bluebot_deploy/speed_gov.py`:** byte for byte the V124 package's versions.
  - If V124 or V126 is already installed, they are identical and stay as they are.
  - If they are not installed, they are added.
  - If a different version is there, the install refuses and installs nothing.

The install also refuses if any of these walkers already exists, or if the Pi's core code differs from the 12-17 version the launcher was built on. It ends with a self-test of every walker on a simulated servo bus, so nothing moves.

The two V126 parents (`v126_fric1_8000k`, `v126_fric2_8000k`) come from the V126 package. They are not repeated here, so the names do not clash.

Every walker runs exactly like the V126 walkers:
- `self` speed plan (the plan follows the robot's own leg-speed estimate), lead 0.03 m/s;
- knees to 85°;
- top speed 0.53 m/s sim;
- same observation, same launcher.

What changed in training: random pushes, toe trips, slips and leg-weakness dips, and a friction band instead of one friction.

## Which walker first
| Order | Walker | Why |
|---|---|---|
| 1 | **`v127_a_16000k`** | The best all-rounder in simulation. More full runs than its parent `v126_fric1_8000k` on every test: normal walking 244 vs 221 of 288, weak hip 44 vs 36 of 48, disturbance test 73 vs 64 of 192 (fresh seeds). Fewest falls in the first 2 s. |
| 2 | **`v127_a_final_46019k`** | Same family, 30M steps more training. Normal walking 246 of 288 (the most), weak hip 43. Disturbances about the same as the parent. |
| 3 | `v126_fric1_8000k` (from the V126 package) | The parent, 3 runs, as the comparison on the same floor and day. |
| 4 | `v127_b_40000k` | Only if the A walkers walk 2–3 s and then tip over (the sign of a grippier floor than they trained on, as in the V126 bracket). The straightest walker (2.7 cm/m). Best at mu 2.0, weak at mu 1.0. |
| 5 | `v127_a_40000k`, `v127_b_final_46336k` | For completeness. B's final is weaker than its parent in simulation. |

Run each walker 3 times. In the trial note, record:
- whether it finished;
- if not, when and which way it fell (first second / after a few seconds; forward / backward / sideways);
- whether a stumble was caught: a wrong step that it recovered from.

**Optional recovery check (with the wire, only if you want to):**
- After the 3 normal runs, a light tap on the torso from the side or front at about 3 s, with the wire slack and ready to catch.
- Do the same for `v127_a_16000k` and the parent, and note which one keeps walking.
- This is the real-world version of the simulator's push test. Skip it if the robot is not reliably finishing normal runs yet.

**Floor space:** 4.9–5.5 m in 12 s in simulation, so about 6 m of floor. With `--floor-seconds 8`, about 3 m. The maximum run is 15 s.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V127_recovery_20261219/bluebot_v127_recovery_20261219.zip ~/Desktop/BlueBot_V127_recovery_20261219/bluebot_v127_recovery_20261219.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file, unpack it and install
Expect `SELF-TEST PASS` five times. If V124 or V126 is installed, it also prints `already installed (identical)` three times.
```
cd ~ && sha256sum -c bluebot_v127_recovery_20261219.zip.sha256
python3 -m zipfile -e bluebot_v127_recovery_20261219.zip ~/
bash ~/bluebot_v127_recovery_20261219/install_v127.sh
```

## 4. Pi: rehearsal (nothing moves; required before the floor, once per walker)
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for that walker.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v127_a_16000k --seconds 5
```

## 5. Pi: floor run, with the wire
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_a_16000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 a 16000k, wire, run 1"
```
For the next walkers, change the walker name in both the rehearsal and the floor command, and the note:
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_a_final_46019k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 a final, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v126_fric1_8000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V126 fric1 8000k (V127 parent), wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_b_40000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 b 40000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_a_40000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 a 40000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v127_b_final_46336k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V127 b final, wire, run 1"
```

What happens (as with V124 / V126):
1. The robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start line, standing on its feet. The wire must be slack enough for a 2 s check (tilt ≤ 10°, joints within 4° of home, still). Press **Enter**.
4. The gait fades in from the crouch, starts as a slow walk and speeds up. At the end it returns to home and turns the torque off.

Keep the wire slack once the robot is on the floor: with `self` pacing, a wire carrying weight makes the plan speed up too early. Use `--pace time` whenever the feet are not carrying the robot.

To stop it at any time, press Ctrl+C or use the servo power switch.

`--no-motion-stops` switches off the gyro, tilt, heading, target-jump and stall stops, as in the V124 / V126 commands. To keep some on, use these individually instead: `--no-gyro-stop`, `--no-tilt-stop`, `--no-heading-stop`, `--no-jump-stop`, `--no-stall-stop`.

These stay on in every run:
- the stops for stale IMU or servo data, a missing servo and servo temperature;
- the watchdog;
- Ctrl+C;
- torque off at the end;
- the servo power switch.

## 6. Leave the Pi
```
exit
```

## 7. Mac: fetch the logs
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v12[67]_*' ~/Desktop/BlueBot_V127_recovery_20261219/
```
