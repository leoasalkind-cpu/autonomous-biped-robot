# Startup balance V20 (SIMULATION ONLY)

Built 2026-12-06 20:58 from `../runs/s20_20261206`. Budget 3 h from 18:16:33 (one budget incl. preflight and evaluation).

## Parents and hashes

- Primary parent = the floor-tested `v19_sess_t17p50`: V13 CL clearance 3500k walk, V17 S_hybrid_res 3500k stop (0.8 s handoff), frozen V17 T_signed 2500k turn, P50 12 s profile, K3 finish, turn speed 0.025 m/s. Secondary: `v19_sess_v3late` (V3 ckpt_15418k, LATE 14 s, 0.015 m/s).
- T17: `5c6ffcfe5701d5abeb7bf0dee8a51afa6653766e2ebbc31e8d3c43b7d5b2fdbf`
- S17: `37310a42d998937dd0459dd57142242e3d2d1ccce16895df0bd6504cfb9dcd80`
- V3: `7b804a1121f4e8880c6cf28bc03f90871af325685425101a517bf58d2ae3ff60`
- V3_vecnorm: `99d361c4dc63c45f2e07756ffd5bfff961a7e407c047ef57378fec98974ec050`
- W_CLR: `c218db63c7f07fe94315362b876dc9f16997e0c9dfa05dfffe54affacbec2644`
- W_STR: `e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed`
- Pi bundle `v19_sess_t17p50`: bundle sha256 `53bdcc331d8ceb9ad23fdd73daf056d0d1c59671f0d27d1a4cad354e9b5b0c81`
- Pi bundle `v19_sess_v3late`: bundle sha256 `9b2047a83c65db1d81a4aeb9a4680dd035763f34706b148c99a42dbd19825628`

## Floor evidence used and its limits

- The detailed Pi floor logs (180120, 180203, 180317, 173727) are NOT on the Mac and the Pi was left alone during testing, so signed pitch / roll / rates of the floor runs could not be read. Used: the operator console summary (15.6 deg tilt stop ~1.1 s into the initial walk; 15.1 deg during a right-turn attempt; a right turn held within 2.2 deg, then 15.2 deg during the left-turn attempt; keyboard STOP standing in ~1.7 s twice; fingertip pushes backward on starts = ASSISTED) and, for 173727, only its stop text (15.4 deg total tilt, full sequence 120 s run, launched 17:36:09, stopped 17:37:27): the movement phase and the pitch-vs-roll split of 173727 are UNKNOWN, so it is not counted as a forward startup tip. Direction of the torso motion on the floor is the operator observation (forward), not a log measurement. Motion-disabled rehearsal timing is not a gait outcome and is not used.

## 1. Frozen-weight replay and startup blends (DEV seeds)

384 sequences in total = 3 candidates x 128 each: seeds 2 per surface x 2 placements x 4 start conditions x 2 families (PRES, TT) x 2 orders, one continuous state each (pose, targets, observation history, servo lag carried across commands).

| candidate | full sequences completed | sequences with an early balance failure | early balance failures (all starts) | turns strict | walk advance med (m) | stop+hold ok |
|---|---|---|---|---|---|---|
| B1 | 102/128 (80%, 95% CI 72-86%) | 10/128 (8%, 95% CI 4-14%) | 10 | 138/236 | 0.422 | 234/244 |
| B2 | 108/128 (84%, 95% CI 77-90%) | 6/128 (5%, 95% CI 2-10%) | 6 | 154/251 | 0.398 | 247/249 |
| P0 | 105/128 (82%, 95% CI 74-88%) | 4/128 (3%, 95% CI 1-8%) | 4 | 154/251 | 0.477 | 247/250 |

| condition | B1 | B2 | P0 |
|---|---|---|---|
| nominal {'com_mm': 0.0, 'ankle_deg': 0.0, 'delay': 0} | 26/32 done, 0 early bal. fails | 25/32 done, 4 early bal. fails | 26/32 done, 2 early bal. fails |
| fwd {'com_mm': 8.0, 'ankle_deg': -2.0, 'delay': 0} | 20/32 done, 10 early bal. fails | 27/32 done, 1 early bal. fails | 25/32 done, 2 early bal. fails |
| fwd_lag {'com_mm': 12.0, 'ankle_deg': -3.0, 'delay': 1} | 30/32 done, 0 early bal. fails | 30/32 done, 0 early bal. fails | 32/32 done, 0 early bal. fails |
| back {'com_mm': -8.0, 'ankle_deg': 2.0, 'delay': 0} | 26/32 done, 0 early bal. fails | 26/32 done, 1 early bal. fails | 22/32 done, 0 early bal. fails |

| start | candidate | n | balance failures | protective stops by reason | peak pitch med / p95 (deg, + nose down) | min pitch p05 | peak pitch rate med / p95 (deg/s, + nose down) | time to useful motion med (s) | no useful motion | first step med (s) | progress 3 s med | progress 6 s med (or at STOP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| initial walk (homing crouch) | B1 | 128 | 8 | {'tilt': 8} | 7.8 / 14.7 | -6.1 | 41 / 51 | 1.26 | 0 | 1.26 | 165.9 mm | 347.0 mm |
| initial walk (homing crouch) | B2 | 128 | 0 | - | 8.1 / 14.3 | -6.1 | 42 / 51 | 1.56 | 0 | 1.54 | 136.6 mm | 312.0 mm |
| initial walk (homing crouch) | P0 | 128 | 0 | - | 8.3 / 14.4 | -6.1 | 45 / 76 | 0.53 | 0 | 0.73 | 212.8 mm | 393.8 mm |
| w after a turn | B1 | 116 | 2 | {'tilt': 2} | 8.4 / 11.9 | -4.9 | 42 / 57 | 1.22 | 0 | 0.98 | 170.4 mm | 439.0 mm |
| w after a turn | B2 | 121 | 2 | {'broke': 1, 'tilt': 1} | 8.3 / 13.2 | -4.9 | 41 / 58 | 1.52 | 0 | 1.50 | 138.0 mm | 413.8 mm |
| w after a turn | P0 | 122 | 3 | {'tilt': 3} | 8.4 / 13.6 | -4.7 | 45 / 60 | 0.50 | 0 | 0.46 | 216.5 mm | 489.1 mm |
| l from standing | B1 | 89 | 0 | - | 9.0 / 12.6 | -4.9 | 46 / 63 | 3.02 | 0 | 0.98 | 4.6 deg | 34.0 deg |
| l from standing | B2 | 95 | 1 | {'tilt': 1} | 9.4 / 13.4 | -5.0 | 50 / 64 | 2.38 | 1 | 1.24 | 5.1 deg | 34.0 deg |
| l from standing | P0 | 93 | 0 | - | 9.4 / 13.5 | -4.9 | 49 / 66 | 3.00 | 0 | 0.70 | 4.8 deg | 34.0 deg |
| r from standing | B1 | 89 | 0 | - | 8.9 / 12.6 | -4.9 | 47 / 59 | 2.82 | 0 | 0.98 | 5.6 deg | 34.9 deg |
| r from standing | B2 | 94 | 2 | {'gyro': 1, 'tilt': 1} | 9.2 / 13.2 | -5.0 | 47 / 58 | 2.42 | 1 | 1.24 | 5.8 deg | 34.2 deg |
| r from standing | P0 | 96 | 0 | - | 9.5 / 13.5 | -4.8 | 51 / 63 | 2.36 | 0 | 0.68 | 5.8 deg | 34.9 deg |
| l right after an r hold | B1 | 29 | 0 | - | 9.5 / 12.4 | -3.6 | 50 / 61 | 2.66 | 0 | 0.98 | 4.9 deg | 35.8 deg |
| l right after an r hold | B2 | 31 | 0 | - | 10.1 / 13.5 | -3.3 | 50 / 64 | 2.20 | 0 | 1.26 | 5.5 deg | 35.3 deg |
| l right after an r hold | P0 | 30 | 1 | {'tilt': 1} | 9.7 / 13.1 | -3.4 | 52 / 66 | 2.58 | 0 | 0.70 | 4.3 deg | 34.7 deg |
| r right after an l hold | B1 | 29 | 0 | - | 9.2 / 12.3 | -4.1 | 52 / 61 | 2.82 | 0 | 0.98 | 6.0 deg | 34.3 deg |
| r right after an l hold | B2 | 31 | 1 | {'tilt': 1} | 8.7 / 13.1 | -3.9 | 51 / 62 | 2.90 | 0 | 1.24 | 5.1 deg | 34.3 deg |
| r right after an l hold | P0 | 32 | 0 | - | 8.9 / 13.1 | -3.7 | 50 / 57 | 2.74 | 0 | 0.68 | 6.0 deg | 33.6 deg |

Selection (fixed rule): **P0** (blend B0).

## 2. Learned startup correction

Correction: 3 outputs (both hip-pitch, both knees, both ankles, left/right symmetric), +-0.05 rad, full to 1.5 s after each start command, cosine fade to 0 at 2.5 s, low-pass 0.25. Inputs: Pi-available only (newest sensor frame: gravity direction, low-pass gyro, joint angles, joint speeds; time since the command; window; gait phase; command; turn sign). Walk / stop / turn policies frozen.
Training: blend B0, 1040000 learner steps in 91.3 min; last 200 episodes: reward 1.44, useful-motion rate 0.98; env totals {'episodes': 8683, 'balance_fail': 814, 'other_fail': 0, 'no_useful': 223}.

Checkpoint selection on DEV seeds (REF = the selected blend without correction):

| candidate | full sequences completed | sequences with an early balance failure | early balance failures (all starts) | turns strict | walk advance med (m) | stop+hold ok |
|---|---|---|---|---|---|---|
| L_corr_1000k | 90/128 (70%, 95% CI 62-78%) | 28/128 (22%, 95% CI 16-30%) | 28 | 139/242 | 0.475 | 233/233 |
| L_corr_1040k | 74/128 (58%, 95% CI 49-66%) | 40/128 (31%, 95% CI 24-40%) | 40 | 121/232 | 0.471 | 220/220 |
| L_corr_960k | 89/128 (70%, 95% CI 61-77%) | 26/128 (20%, 95% CI 14-28%) | 26 | 129/234 | 0.485 | 228/228 |
| L_corr_final | 79/128 (62%, 95% CI 53-70%) | 38/128 (30%, 95% CI 22-38%) | 38 | 120/227 | 0.476 | 219/220 |
| REF | 105/128 (82%, 95% CI 74-88%) | 4/128 (3%, 95% CI 1-8%) | 4 | 154/251 | 0.477 | 247/250 |

Best: `L_corr_960k` -> `experiments/startup_v20/runs/s20_20261206/best/corr_960k.zip` (sha256 `c83cead1d9a7a585d53be9d931b3469fae84d34878725da1305c2c8392a35c63`); final -> `experiments/startup_v20/runs/s20_20261206/final/corr_final.zip`. no checkpoint passed the rule against the selected blend on DEV; the lowest-count checkpoint is carried to FINAL for the comparison

## 3. FINAL comparison (held-out seeds, never used for any choice)

768 sequences in total = 4 candidates x 192 each (3 seeds per surface x 2 placements x 4 conditions x 2 families x 2 orders per candidate); same seeds, surfaces, placements and start conditions for every candidate; every attempt counted.

| candidate | full sequences completed | sequences with an early balance failure | early balance failures (all starts) | turns strict | walk advance med (m) | stop+hold ok |
|---|---|---|---|---|---|---|
| L_t17p50 | 110/192 (57%, 95% CI 50-64%) | 54/192 (28%, 95% CI 22-35%) | 54 | 172/330 | 0.442 | 317/325 |
| L_v3late | 108/192 (56%, 95% CI 49-63%) | 77/192 (40%, 95% CI 33-47%) | 77 | 160/323 | 0.452 | 308/316 |
| P0_t17p50 | 119/192 (62%, 95% CI 55-69%) | 39/192 (20%, 95% CI 15-27%) | 39 | 187/319 | 0.435 | 314/339 |
| P0_v3late | 109/192 (57%, 95% CI 50-64%) | 64/192 (33%, 95% CI 27-40%) | 64 | 154/313 | 0.436 | 299/325 |

| condition | L_t17p50 | L_v3late | P0_t17p50 | P0_v3late |
|---|---|---|---|---|
| nominal {'com_mm': 0.0, 'ankle_deg': 0.0, 'delay': 0} | 30/48 done, 15 early bal. fails | 27/48 done, 21 early bal. fails | 30/48 done, 16 early bal. fails | 28/48 done, 17 early bal. fails |
| fwd {'com_mm': 8.0, 'ankle_deg': -2.0, 'delay': 0} | 29/48 done, 6 early bal. fails | 30/48 done, 15 early bal. fails | 29/48 done, 4 early bal. fails | 38/48 done, 9 early bal. fails |
| fwd_lag {'com_mm': 12.0, 'ankle_deg': -3.0, 'delay': 1} | 33/48 done, 11 early bal. fails | 36/48 done, 11 early bal. fails | 30/48 done, 16 early bal. fails | 26/48 done, 22 early bal. fails |
| back {'com_mm': -8.0, 'ankle_deg': 2.0, 'delay': 0} | 18/48 done, 22 early bal. fails | 15/48 done, 30 early bal. fails | 30/48 done, 3 early bal. fails | 17/48 done, 16 early bal. fails |

| start | candidate | n | balance failures | protective stops by reason | peak pitch med / p95 (deg, + nose down) | min pitch p05 | peak pitch rate med / p95 (deg/s, + nose down) | time to useful motion med (s) | no useful motion | first step med (s) | progress 3 s med | progress 6 s med (or at STOP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| initial walk (homing crouch) | L_t17p50 | 192 | 4 | {'gyro': 4} | 10.1 / 13.1 | -4.7 | 49 / 61 | 0.36 | 0 | 0.74 | 231.1 mm | 393.9 mm |
| initial walk (homing crouch) | L_v3late | 192 | 4 | {'gyro': 4} | 10.1 / 13.1 | -4.7 | 49 / 61 | 0.36 | 0 | 0.74 | 231.1 mm | 393.9 mm |
| initial walk (homing crouch) | P0_t17p50 | 192 | 24 | {'tilt': 16, 'gyro': 8} | 10.1 / 13.4 | -4.7 | 42 / 50 | 0.50 | 0 | 0.73 | 224.6 mm | 384.7 mm |
| initial walk (homing crouch) | P0_v3late | 192 | 24 | {'tilt': 16, 'gyro': 8} | 10.1 / 13.4 | -4.7 | 42 / 50 | 0.50 | 0 | 0.73 | 224.6 mm | 384.7 mm |
| w after a turn | L_t17p50 | 133 | 4 | {'tilt': 4} | 10.2 / 13.0 | -4.7 | 50 / 64 | 0.36 | 1 | 0.48 | 231.5 mm | 521.5 mm |
| w after a turn | L_v3late | 124 | 4 | {'gyro': 3, 'tilt': 1} | 10.2 / 12.9 | -3.8 | 51 / 68 | 0.34 | 1 | 0.62 | 230.2 mm | 523.7 mm |
| w after a turn | P0_t17p50 | 147 | 1 | {'gyro': 1} | 9.8 / 13.5 | -4.7 | 43 / 52 | 0.48 | 0 | 0.48 | 219.2 mm | 508.1 mm |
| w after a turn | P0_v3late | 133 | 2 | {'tilt': 2} | 10.3 / 13.4 | -4.6 | 43 / 52 | 0.46 | 0 | 0.44 | 224.1 mm | 513.5 mm |
| l from standing | L_t17p50 | 129 | 22 | {'tilt': 12, 'gyro': 10} | 10.2 / 14.7 | -5.1 | 58 / 72 | 1.76 | 0 | 0.70 | 5.3 deg | 34.9 deg |
| l from standing | L_v3late | 127 | 23 | {'tilt': 18, 'gyro': 5} | 10.9 / 15.1 | -12.0 | 67 / 87 | 0.70 | 0 | 0.64 | 21.0 deg | 54.4 deg |
| l from standing | P0_t17p50 | 121 | 6 | {'gyro': 3, 'tilt': 2, 'broke': 1} | 10.3 / 13.5 | -4.8 | 49 / 64 | 2.76 | 0 | 0.66 | 4.8 deg | 35.5 deg |
| l from standing | P0_v3late | 117 | 6 | {'tilt': 4, 'gyro': 2} | 10.6 / 13.9 | -4.8 | 54 / 67 | 0.69 | 1 | 0.45 | 20.1 deg | 54.9 deg |
| r from standing | L_t17p50 | 129 | 15 | {'tilt': 6, 'gyro': 9} | 10.7 / 13.7 | -5.9 | 61 / 74 | 0.75 | 1 | 0.74 | 5.6 deg | 34.0 deg |
| r from standing | L_v3late | 127 | 35 | {'gyro': 31, 'tilt': 4} | 11.3 / 14.3 | -5.7 | 61 / 77 | 1.00 | 2 | 0.70 | 19.9 deg | 54.1 deg |
| r from standing | P0_t17p50 | 122 | 8 | {'gyro': 2, 'tilt': 6} | 9.8 / 13.6 | -4.1 | 47 / 61 | 2.55 | 0 | 0.66 | 4.2 deg | 32.8 deg |
| r from standing | P0_v3late | 123 | 21 | {'tilt': 13, 'gyro': 8} | 10.4 / 14.9 | -9.3 | 50 / 65 | 1.02 | 7 | 0.68 | 20.7 deg | 53.8 deg |
| l right after an r hold | L_t17p50 | 36 | 1 | {'gyro': 1} | 9.9 / 12.4 | -4.8 | 59 / 75 | 2.09 | 0 | 0.60 | 4.7 deg | 35.5 deg |
| l right after an r hold | L_v3late | 33 | 3 | {'gyro': 3} | 9.9 / 13.5 | -4.8 | 71 / 90 | 0.85 | 1 | 0.42 | 20.7 deg | 55.0 deg |
| l right after an r hold | P0_t17p50 | 37 | 0 | - | 9.5 / 13.1 | -4.7 | 46 / 64 | 2.80 | 0 | 0.68 | 4.5 deg | 36.5 deg |
| l right after an r hold | P0_v3late | 33 | 6 | {'tilt': 4, 'gyro': 2} | 10.4 / 13.9 | -11.4 | 57 / 68 | 0.70 | 3 | 0.42 | 22.1 deg | 54.9 deg |
| r right after an l hold | L_t17p50 | 36 | 8 | {'tilt': 4, 'gyro': 4} | 11.0 / 13.7 | -5.3 | 58 / 73 | 0.74 | 0 | 0.90 | 6.6 deg | 35.6 deg |
| r right after an l hold | L_v3late | 36 | 8 | {'tilt': 5, 'gyro': 3} | 11.4 / 14.9 | -6.3 | 60 / 71 | 0.98 | 6 | 0.73 | 20.4 deg | 54.6 deg |
| r right after an l hold | P0_t17p50 | 39 | 0 | - | 10.7 / 13.0 | -5.2 | 49 / 57 | 2.86 | 0 | 0.70 | 4.2 deg | 34.5 deg |
| r right after an l hold | P0_v3late | 40 | 5 | {'tilt': 4, 'gyro': 1} | 11.6 / 14.2 | -9.7 | 52 / 67 | 1.20 | 1 | 0.66 | 19.5 deg | 54.8 deg |

Change in sequences with an early balance failure vs the parent (difference, 95% Newcombe interval):

- L_t17p50: +8 points (-1 to +16); halved: no; interval includes 0: the evidence is too limited to establish a reduction

Transfer to v3late:
- L_v3late vs P0_v3late: +7 points (-3 to +16)

Recommended by the fixed rule: **P0_t17p50**.

## Clips (first 3 s after each start, parent | candidate, same attempt, real time)

- `experiments/startup_v20/runs/s20_20261206/clips/start_PRES_RL_nominal_mat_v7_cad_s26700001.mp4`: attempt [26700001, 'mat', 'v7_cad', 'nominal', 'PRES', 'RL']; starts ['initial', 'restart', 'turn_R', 'walk_after_turn']
- `experiments/startup_v20/runs/s20_20261206/clips/start_TT_RL_nominal_mat_v7_cad_s26700001.mp4`: attempt [26700001, 'mat', 'v7_cad', 'nominal', 'TT', 'RL']; starts ['initial', 'turn_R', 'turn_L_after_turn', 'walk_after_turn']
- `experiments/startup_v20/runs/s20_20261206/clips/start_TT_LR_nominal_parquet_v7_shell_s26700000.mp4`: attempt [26700000, 'parquet', 'v7_shell', 'nominal', 'TT', 'LR']; starts ['initial', 'turn_L', 'turn_R_after_turn', 'walk_after_turn']

