# V21 under the Pi's protections (frozen weights, SIMULATION ONLY, Mac only) - 2026-12-07

160 independent starts per condition (40 seeds x parquet-like / mat-like x 2 cover placements), 1.76 kg, 50 Hz, robust servo/bus/IMU model,
15 s, fresh seed block 22.2 M. Pi protections: IMU tilt > 15 deg, rotation > 3 rad/s, heading > 20 deg, joint > 6 deg behind for 0.6 s,
target step > 0.12 rad/tick. Simulator damage indicators (impact > 3 body weights, joint > 1.3 x no-load speed) logged, never a stop.
Mode `pi` = all Pi protections; `pi_nojump` = without the target-step stop (diagnostic). Full numbers: summary.json, rows.json, run.log.

| condition | completed (95% CI) | stops 0-3 s / 3-6 s / >6 s | main stop reasons | 3 s: pitch med/p95, tilt med/p95, fwd rate med/p95 | toe apex R/L, ankle lift, step | >3 BW impact |
|---|---|---|---|---|---|---|
| V13 own pattern, 0.025 (pi) | 159/160 (97-100%) | 0/0/1 | heading 1 | 7.4/12.7, 9.6/13.3, 39/56 | 25/24 mm, 14 mm, 23 mm | 0 |
| V13 own pattern, 0.05 (pi) | 158/160 | 0/0/2 | heading 2 | same | same | 0 |
| V21 best L0.95, any speed (pi) | 0/160 (0-2%) | 160/0/0 | target jump 154 at 0.62 s, tilt 6 | 6.3/11.5, 9.7/14.2, 46/63 | - | 34 |
| V21 best L1.00, any speed (pi) | 0/160 | 160/0/0 | target jump 160 | | | 37 |
| V21 final L0.95 / L1.00 (pi) | 0/160 each | 160/0/0 | target jump 155-158 | | | 36-37 |
| V13 on V21 pattern L0.95 (pi) | 0/160 | 160/0/0 | target jump 160 | | | 6 |
| V21 best L0.95, 0.025 (pi_nojump) | 8/160 (3-10%) | 110/22/20 | gyro 85, heading 51, tilt 16 | 8.8/13.7, 11.7/15.5, 65/100 | 36/33 mm, 18 mm, 31 mm | 132 |
| V21 best L0.95, 0.058 (pi_nojump) | 4/160 | 110/29/17 | gyro 95, heading 44, tilt 17 | same | same | 132 |
| V21 best L1.00, 0.06 (pi_nojump) | 2/160 | 107/38/13 | gyro 95, heading 46 | 8.8/13.5, 11.8/15.4, 68/100 | 36/34, 18, 31 | 139 |
| V13 on V21 pattern L0.95, 0.025 (pi_nojump) | 11/160 | 96/29/24 | gyro 63, tilt 62 | 10.4/14.8, 13.3/15.8, 63/97 | 25/24, 17, 28 | 101 |
| V21 best L0.25 (Pi-step-compatible), 0.025 (pi) | 32/160 (15-27%) | 43/44/41 | target jump 50, heading 46, gyro 29 | 7.9/13.1, 10.8/14.7, 59/87 | 33/30, 17, 29 | 114 |
| V21 best L0.25, 0.05 (pi) | 34/160 | 43/41/42 | heading 51, target jump 39, gyro 32 | same | same | 108 |

Findings
- The V21 stepping pattern itself exceeds the Pi's target-step limit: at L0.95 the reference moves the knee up to 14.2 deg per 20 ms tick
  (V13 pattern 3.2 deg; the 0.12 rad = 6.9 deg limit is crossed above L~0.30), faster than the servo no-load speed (~6.6 deg/tick).
  Every L0.95 / 1.00 attempt is stopped in the first swing (0.62 s, 8.4 deg step while the reference is still ramping in).
- Without that stop, V21 still fails 95-99 % of attempts, ~70 % of them in the first 3 s, mainly body rotation > 3 rad/s and heading > 20 deg
  - limits V21 trained without (8 rad/s, 60 deg) - with > 3 BW foot impacts in 83-87 % of attempts and joint over-speed in ~83 %.
- V21 is not better than V13 on the same V21 pattern under the Pi limits (8 vs 11 / 160 at 0.025): the 9-hour gain depended on the relaxed limits.
- Speed command: the Pi controller clips to [0, 0.05] m/s (the floor launcher offers 0.025 / 0.05); the command scales the reference stride
  (not the step period) and enters the observation. In simulation, V13 walks 0.095 m/s at 0.025 and 0.102 at 0.05 (over-walking; command
  changes actual speed little).
- Not run: the V17 hybrid STOP + w restart test (precondition: V21 keeps its stride under the Pi limits - it does not), and the V20 startup
  correction (the dominant failure is not launch balance alone).
