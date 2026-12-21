# V126 friction walkers + V125: floor test commands (12-18)

## What gets installed
The install adds to `~/bluebot_walk_v13_ism330` and changes nothing that is already there:
- **`artifacts/walkers/`:** the ten walkers below (new folders only).
- **The V124 launcher `ppo_run_v124.py` and `bluebot_deploy/family_ref.py`, `bluebot_deploy/speed_gov.py`:** byte for byte the V124 package's versions.
  - If the V124 package is already installed, they are identical and stay as they are.
  - If it is not installed, they are added.
  - If a different version is there, the install refuses and installs nothing.

The install also refuses if any of these walkers already exists, or if the Pi's core code differs from the 12-17 version the launcher was built on. It ends with a self-test of every walker on a simulated servo bus, so nothing moves.

Every walker runs the same way as V124c: `self` speed plan by default (the plan follows the robot's own leg-speed estimate), knees to 85°, top speed 0.53 m/s (`v125_run60_final`: 0.60). Each walker carries the speed-plan lead it was trained with: 0.03 m/s ahead of the estimate (V124c used 0.06; `v125_run60_final` uses 0.10).

## Which walker first: bracket the floor's friction
Each V126 walker trained on one floor friction (mu 1.0, 1.5, 2.0 or 2.5). In simulation, a walker is most reliable on its own friction and loses runs on a floor that is much less or much more grippy. The real floor's friction is not known, so start in the middle and let the way it fails tell you which way to go:

1. **`v126_fric2_8000k`:** the most even across all four frictions (worst case 38/96, the best worst case of all). Run it 3 times.
2. Then, depending on how it fails:
   - **It falls in the first second or so** (the legs give way during the first steps; in simulation this is how a walker fails on a floor *less* grippy than it trained on, median 1.3 s) → the floor is less grippy: try **`v126_fric1_8000k`** (best at mu 1.0–1.5).
   - **It walks 2–3 s, then tips over** (the wire catches it, or the tilt stop fires if it is on; in simulation, how a walker fails on a floor *more* grippy than it trained on: median 2–3 s, rolled sideways by about 10° and sometimes leaning backward) → the floor is grippier: try **`v126_fric2p5_10000k`** (best at mu 2.0–2.5).
   - **It completes most runs:** the floor is near mu 2.0. Still run `v126_fric1_8000k` and `v126_fric2p5_10000k` 3 times each so the logs show which side is better.
3. **`v126_fric1p5_final_19285k`:** the best walker at its own friction (80/96, weak hip 39/48), the straightest (2.1 cm/m) and the longest distance (5.2 m in 12 s). Good if the floor turns out to be near mu 1.5.
4. The other V126 finals, then V125.

Send the logs afterwards and I will replay the IMU and servo traces against the simulator at each friction to estimate the floor's friction.

## The walkers
Simulation, real servo speed and bus timing, standing start, self pace at each walker's trained lead, 12 s. Full runs out of 96 (healthy servos) on four floor frictions; the weak right hip column is the sum over all four frictions (out of 192).

| # | Walker | Trained on | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Weak hip, all four | End speed (own mu) | Distance (own mu) | Drift |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `v126_fric2_8000k` | mu 2.0 | 45 | 75 | **79** | 38 | 113 | 0.50 m/s | 5.1 m | 3.7 cm/m |
| 2a | `v126_fric1_8000k` | mu 1.0 | **79** | **78** | 60 | 19 | 106 | 0.46 m/s | 4.7 m | 3.4 cm/m |
| 2b | `v126_fric2p5_10000k` | mu 2.5 | 34 | 67 | **82** | **76** | **121** | 0.41 m/s | 4.4 m | 6.9 cm/m |
| 3 | `v126_fric1p5_final_19285k` | mu 1.5 | 51 | **80** | 58 | 20 | 104 | 0.51 m/s | 5.2 m | **2.1 cm/m** |
| 4 | `v126_fric2p5_final_18141k` | mu 2.5 | 12 | 40 | 73 | 66 | 92 | 0.45 m/s | 4.5 m | 4.5 cm/m |
| 5 | `v126_fric2_final_18945k` | mu 2.0 | 20 | 60 | 67 | 27 | 87 | 0.50 m/s | 5.2 m | 4.1 cm/m |
| 6 | `v126_fric1_final_19837k` | mu 1.0 | 67 | 73 | 48 | 14 | 94 | 0.47 m/s | 4.7 m | 4.0 cm/m |
| 7 | `v125_stable_final_48752k` | mu 0.5–1.2 | 68 | 77 | 58 | 22 | 104 | 0.44 m/s | 4.5 m | 3.4 cm/m |
| 8 | `v125_stable_34000k` (V125 pick, V126 parent) | mu 0.5–1.2 | 64 | 61 | 53 | 22 | 94 | 0.40 m/s | 4.4 m | 3.2 cm/m |
| 9 | `v125_run60_final_47723k` (fastest, lead 0.10, top 0.60) | mu 0.5–1.2 | 57 | 67 | 53 | 17 | 67 | 0.50 m/s | 5.3 m | 3.1 cm/m |

"Own mu" for the V125 walkers is mu 1.0. Speeds are simulation; at the old ratio (real ≈ 0.75 × sim), 0.40 sim ≈ 30 cm/s real. The V125 pick ends at 0.39–0.40 sim, right at that floor.

**Floor space:** 4–5.3 m in 12 s, so about 6 m of floor. With `--floor-seconds 8`, about 3 m. The maximum run is 15 s.

## 1. Mac: copy the package to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_V126_friction_20261218/bluebot_v126_friction_20261218.zip ~/Desktop/BlueBot_V126_friction_20261218/bluebot_v126_friction_20261218.zip.sha256 leo@192.168.1.21:~/
```

## 2. Mac: log in to the Pi
```
ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21
```

## 3. Pi: check the file, unpack it and install
Expect `SELF-TEST PASS` ten times. If the V124 package is installed, it also prints `already installed (identical)` three times.
```
cd ~ && sha256sum -c bluebot_v126_friction_20261218.zip.sha256
python3 -m zipfile -e bluebot_v126_friction_20261218.zip ~/
bash ~/bluebot_v126_friction_20261218/install_v126.sh
```

## 4. Pi: rehearsal (nothing moves; required before the floor, once per walker)
Rest the robot with servo power on. The output must end with `POWERED-PPO GATE: PASS`, which opens the floor run for that walker.
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_run_v124.py --walker v126_fric2_8000k --seconds 5
```

## 5. Pi: floor run, with the wire
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v126_fric2_8000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V126 fric2 8000k, wire, run 1"
```
For the next walkers, change the walker name in both the rehearsal and the floor command, and the note:
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v126_fric1_8000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V126 fric1 8000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v126_fric2p5_10000k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V126 fric2p5 10000k, wire, run 1"
```
```
cd ~/bluebot_walk_v13_ism330 && BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_run_v124.py --walker v126_fric1p5_final_19285k --enable-motion --floor --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 12 --no-motion-stops --trial-note "V126 fric1p5 final, wire, run 1"
```

What happens (as with V124):
1. The robot rests still while the IMU calibrates. Wait for "you can pick up Blue Bot now".
2. Lift it on the wire with its feet clear, then press **Enter**. It moves to the home crouch.
3. Lower it onto the start line, standing on its feet. The wire must be slack enough for a 2 s check (tilt ≤ 10°, joints within 4° of home, still). Press **Enter**.
4. The gait fades in from the crouch, starts as a slow walk and speeds up. At the end it returns to home and turns the torque off.

Keep the wire slack once the robot is on the floor: with `self` pacing, a wire carrying weight makes the plan speed up too early. Use `--pace time` whenever the feet are not carrying the robot.

To stop it at any time, press Ctrl+C or use the servo power switch. `--no-motion-stops` switches off the gyro, tilt, heading, target-jump and stall stops, as in the V124 commands; to keep some on, use `--no-gyro-stop`, `--no-tilt-stop`, `--no-heading-stop`, `--no-jump-stop`, `--no-stall-stop` individually instead. These stay on in every run: the stops for stale IMU or servo data, a missing servo and servo temperature; the watchdog; Ctrl+C; torque off at the end; the servo power switch.

For the friction bracket, note for each run whether it fell in the first second or after a few seconds, and which way it went (forward, backward, sideways). The trial note is a good place for it.

## 6. Leave the Pi
```
exit
```

## 7. Mac: fetch the logs
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/ppo_*_v12[56]_*' ~/Desktop/BlueBot_V126_friction_20261218/
```
