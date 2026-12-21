# V67 transitions: stop, stand, turn start, combined (12-13, simulation only)

Written for: the BlueBot team before the next rug session. Generated 2026-12-13 18:41:01. Nothing was sent to the Pi. Shared held-out seeds 68000000+ (rug 10, parquet 3, friction 8 3 per test; slow-servo robustness rug x 6). 1.839 kg, measured Pi bus timing, Pi tilt rule, V60.2 walking everywhere, 30 s LATE_SLOW4 turn.

## Configurations

- **original**: original V60.2 + V17 stop + L1490 (stop hold authority k_post 0.15)
- **V67.1**: V67.1 S1b ckpt_344k stop + L1490 (stop hold authority k_post 0.6)
- **V67.2**: V17 stop + V67.2 T2a ckpt_1391k turn (stop hold authority k_post 0.15)
- **V67.3**: V67.3 stop ckpt_441k + V67.3 turn ckpt_2012k (stop hold authority k_post 0.6)

## Pitch scale

Robot-equivalent pitch = simulated torso pitch + 3.2 (IMU offset) + 2.24 (walking calibration) + a phase-dependent correction fitted to the two physical L1490 attempts: 0 while walking; +3.1 deg reached 1.5 s after a stop request (the robot stood 3.1 deg more forward than the simulator); +3.1 rising to +4.7 in the first second of a turn (larger physical lunge), back to 0 by 6 s. Two attempts only: refit from the next logs.

## 1-3. Completion and falls (all surfaces; rug in brackets)

| | original | V67.1 | V67.2 | V67.3 |
|---|---|---|---|---|
| full sequence (walk, stop, L, R, walk, stop) | 0.56 (0.80) | 0.62 (0.80) | 0.69 (0.80) | 0.56 (0.70) |
| stop -> Turn_Left | 0.75 (0.80) | 0.81 (0.90) | 0.75 (0.80) | 0.69 (0.70) |
| stop -> Turn_Right | 0.69 (0.80) | 0.62 (0.70) | 0.69 (0.80) | 0.69 (0.70) |
| stop -> stand -> walk -> stop | 0.94 (1.00) | 1.00 (1.00) | 0.94 (1.00) | 1.00 (1.00) |
| stop -> stand | 0.94 (0.90) | 0.94 (0.90) | 0.94 (0.90) | 0.94 (0.90) |
| forward falls (mean over tests) | 0.05 | 0.05 | 0.04 | 0.04 |
| backward falls (mean over tests) | 0.07 | 0.07 | 0.09 | 0.09 |

## 4-5. Pitch per phase: mean [min, max], share inside the target band (all tests pooled)

| | original | V67.1 | V67.2 | V67.3 |
|---|---|---|---|---|
| walk (8-12) | 9.7 [-9.5, 21.1], 49 % in band | 9.7 [-9.5, 21.1], 49 % in band | 9.7 [-9.5, 21.1], 49 % in band | 9.7 [-9.5, 21.1], 49 % in band |
| brake (toward 6) | 8.8 [0.3, 18.0] | 8.7 [0.5, 18.0] | 8.8 [0.3, 18.0] | 8.6 [0.2, 18.0] |
| stand (5-7) | 8.3 [1.7, 16.6], 9 % in band | 9.0 [3.4, 16.7], 26 % in band | 8.3 [1.7, 16.6], 9 % in band | 8.9 [3.4, 16.6], 25 % in band |
| turn_init (6-8) | 13.2 [-5.4, 26.1], 3 % in band | 13.2 [2.9, 26.1], 3 % in band | 13.3 [-7.0, 25.8], 2 % in band | 12.8 [2.7, 25.6], 4 % in band |
| turn (8-12) | 9.7 [-10.4, 19.8], 50 % in band | 9.7 [-10.7, 19.7], 51 % in band | 9.6 [-10.4, 19.7], 49 % in band | 9.2 [-10.8, 19.5], 47 % in band |
| turn_stand (5-7) | 8.9 [0.7, 15.9], 10 % in band | 9.9 [3.0, 16.2], 18 % in band | 8.9 [0.8, 16.3], 11 % in band | 9.7 [2.2, 16.3], 18 % in band |
| restart (-) | 10.3 [3.0, 17.0] | 10.3 [3.9, 16.6] | 10.5 [3.0, 18.8] | 10.3 [4.0, 16.7] |

## 6. Pitch excursion after each command (mean rise above the pitch at the command; p95 of the maximum in brackets)

| | original | V67.1 | V67.2 | V67.3 |
|---|---|---|---|---|
| Stop_and_Stand | 1 s +1.2 (15.2), 3 s +1.2 (15.2); at command 10.1 | 1 s +0.8 (15.1), 3 s +0.8 (15.1); at command 10.2 | 1 s +1.1 (15.2), 3 s +1.2 (15.3); at command 10.2 | 1 s +0.7 (15.1), 3 s +0.8 (15.1); at command 10.2 |
| Turn_Left | 1 s +8.2 (22.0), 3 s +9.0 (22.6); at command 8.2 | 1 s +7.2 (22.1), 3 s +8.2 (22.7); at command 8.9 | 1 s +8.9 (22.1), 3 s +9.3 (22.5); at command 8.2 | 1 s +7.3 (22.2), 3 s +8.1 (22.3); at command 8.9 |
| Turn_Right | 1 s +8.6 (23.4), 3 s +9.2 (23.4); at command 8.8 | 1 s +7.7 (22.8), 3 s +8.3 (23.0); at command 9.4 | 1 s +9.1 (22.9), 3 s +9.5 (23.3); at command 8.6 | 1 s +7.9 (22.0), 3 s +8.4 (22.9); at command 9.3 |
| Walk_Forward | 1 s +4.9 (15.5), 3 s +5.2 (15.6); at command 7.7 | 1 s +3.8 (15.3), 3 s +4.2 (15.5); at command 8.8 | 1 s +4.8 (16.3), 3 s +5.0 (16.4); at command 8.2 | 1 s +4.0 (15.2), 3 s +4.4 (15.5); at command 8.6 |

## 7-11. Standing, stopping, feet, speed, heading

| | original | V67.1 | V67.2 | V67.3 |
|---|---|---|---|---|
| standing pitch mean / rate rms (deg/s) | 8.3 / 0.7 | 9.0 / 1.4 | 8.3 / 0.7 | 8.9 / 1.5 |
| stopping distance m / settling s | 0.063 / 1.88 | 0.060 / 1.57 | 0.063 / 1.88 | 0.060 / 1.57 |
| sole apex L / R mm, drag share, slip mm/s | 6.0 / 6.2, 0.088, 613.7 | 6.0 / 6.1, 0.087, 646.3 | 6.3 / 6.3, 0.089, 608.6 | 6.0 / 6.1, 0.091, 642.1 |
| walking speed m/s (SW / FULL) | 0.030 / 0.035 | 0.029 / 0.035 | 0.030 / 0.035 | 0.029 / 0.035 |
| Turn_Left: heading ok / |final err| / overshoot deg | 0.87 / 10.5 / -7.2 | 0.81 / 12.3 / -8.7 | 0.87 / 8.2 / -3.8 | 0.86 / 11.2 / -6.7 |
| Turn_Right: heading ok / |final err| / overshoot deg | 0.79 / 20.0 / -14.9 | 0.71 / 20.7 / -15.4 | 0.79 / 19.8 / -15.1 | 0.79 / 13.3 / -7.6 |
| left - right completion (asymmetry) | 0.06 | 0.19 | 0.06 | 0.00 |

## 12. Slow servos (dead time 60-90 ms, ~95-125 ms command to motion; rug)

| | original | V67.1 | V67.2 | V67.3 |
|---|---|---|---|---|
| SL completed | 0.83 | 0.83 | 0.83 | 0.67 |
| SR completed | 0.50 | 0.67 | 0.50 | 0.33 |
| FULL completed | 0.50 | 0.50 | 0.17 | 0.50 |

## 13. Against the parents

- V67.1: SS +0.00, SW +0.06, SL +0.06, SR -0.06, FULL +0.06 (completion vs original, same seeds)
- V67.2: SS +0.00, SW +0.00, SL +0.00, SR +0.00, FULL +0.12 (completion vs original, same seeds)
- V67.3: SS +0.00, SW +0.06, SL -0.06, SR +0.00, FULL +0.00 (completion vs original, same seeds)

Plots (plots/): V67_1_failure.png, V67_1_success.png, V67_2_failure.png, V67_2_success.png, V67_3_failure.png, V67_3_success.png, original_failure.png, original_success.png

Selection details per experiment: V67_1.md, V67_2.md, V67_3.md. Commands: COMMANDS_V67.md.
