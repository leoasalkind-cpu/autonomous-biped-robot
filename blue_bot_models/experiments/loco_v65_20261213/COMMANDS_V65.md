# V65 turn / stop models: physical test commands (12-13)

Written for: whoever runs the BlueBot floor tests. Simulation and export only were done on the Mac; nothing was sent to the Pi.

Every bundle = a walker (column "walker"; V60.2 unless stated) + a turn network + a stop network, with a slow turn profile (column "profile": LATE_SLOW = 65 deg in 10 s then the last 25 deg over 8 s, 18 s; LATE_SLOW4 = 18 s + 12 s, 30 s; LATE_SLOW6 = 22 s + 14 s, 36 s) and 0.025 m/s forward speed during the turn. In simulation a turn takes about profile + 8 s from Turn_Left / Turn_Right to standing, and the robot walks an ARC: about 1.0 m (18 s), 1.6 m (30 s) or 1.9 m (36 s) of forward travel per 90 deg turn - leave room on the rug. The Pi turn.py already supports this profile kind (read from the bundle), so there is no Pi code change. All Pi safety stops are unchanged (floor tilt rule, heading watchdog, gyro / joint watchdogs, session limits). Script commands run at T or as soon as accepted after T (turns and Walk_Forward only from the standing hold); the script times below follow each bundle's profile.

Simulation success (1.839 kg, measured Pi bus timing, Pi tilt rule, new seeds per cycle): L / R = the turn from standing after a V60.2 walk + stop; S = stop + restart + stop; FULL = walk, stop, left, right, walk, stop.

Order: bundles are listed in the recommended test order (priority 1 first; see the "priority" column). The rest follow by cycle, newest first.

| priority | bundle | walker | profile | what | sim (its own test) | sim parent, same seeds | sim FULL | sha256 (bundle) |
|---|---|---|---|---|---|---|---|---|
| 1 (first in the final shared-seed comparison: L 0.85 / R 0.76 / FULL 0.76, FULL rug 0.83; 30 s) | v19_sess_v65c8_R1454 | V60.2 | LATE_SLOW4 | cycle 8 R: right only from L1490k, 30 s, RUG ONLY, no extra shaping; selected: score 0.822 vs parent 0.769 | L: rug 0.81, parquet 0.67, fric8 0.83; R: fric8 0.83, parquet 0.83, rug 0.81 | R: fric8 0.75, parquet 0.83, rug 0.75 | fric8 0.75, parquet 0.38, rug 0.69 | 0c01da8ccb0f |
| 2 (steady near the top in every evaluation: L 0.83 / R 0.76 / FULL 0.72; 30 s) | v19_sess_v65c4_L1490 | V60.2 | LATE_SLOW4 | cycle 4 L: left only from J241k, 30 s profile, NO extra shaping (w_extra 0: pitch cap / floor / drag off); selected: score 0.821 vs parent 0.727 | L: fric8 0.83, parquet 0.83, rug 0.81; R: rug 0.84, parquet 0.67, fric8 0.67 | L: fric8 0.67, parquet 0.75, rug 0.75 | fric8 0.75, parquet 0.75, rug 0.81 | f9907f362daa |
| 3 (best full sequence: FULL 0.79, rug 0.83, but weaker right turns 0.69; 30 s re-export) | v19_sess_v65c7_J293_slow30 | V60.2 | LATE_SLOW4 | final pick: turn network c7_J293 re-exported at LATE_SLOW4 (its best profile in the final comparison); V60.2 walk, V17 stop | L: fric8 0.88, parquet 0.75, rug 0.79; R: fric8 0.75, parquet 0.50, rug 0.75 | - | fric8 0.62, parquet 0.88, rug 0.83 | 95df59d6fb47 |
| 4 (36 s re-export of c5 R700k, the alternative if 30 s turns are cut short on the rug: L 0.85 / R 0.71 / FULL 0.73; needs about 1.9 m of arc) | v19_sess_v65c5_R700_slow36 | V60.2 | LATE_SLOW6 | final pick: turn network c5_R700 re-exported at LATE_SLOW6 (its best profile in the final comparison); V60.2 walk, V17 stop | L: fric8 0.75, parquet 1.00, rug 0.83; R: fric8 0.75, parquet 0.50, rug 0.79 | - | fric8 0.62, parquet 0.62, rug 0.83 | 3ee48fc32e41 |
| 5 (V63.1 walking + L1490k turn + stop adapted to V63.1: only after V63.1 walks well on the rug) | v19_sess_v65c4_S818 | V63.1 g0_5200k | LATE_SLOW4 | cycle 4 S: stop adapted to V63.1 walking (the new recommended walker): prefix walker V63.1 g0_5200k, from S17 3500k, rug-heavy; judged after V63.1 walking; selected: score 0.963 vs parent 0.948 | S: fric8 0.92, parquet 1.00, rug 0.97 | S: fric8 0.92, parquet 1.00, rug 0.94 | - | 8680f41bfaeb |
| - | v19_sess_v65c8_J697 | V60.2 | LATE_SLOW4 | cycle 8 J: both directions from L1490k, 30 s, RUG ONLY, no extra shaping; selected: score 0.814 vs parent 0.783 | L: fric8 0.92, parquet 0.83, rug 0.84; R: fric8 0.75, parquet 0.83, rug 0.75 | L: fric8 0.83, parquet 0.67, rug 0.84; R: fric8 0.75, parquet 0.83, rug 0.75 | fric8 0.50, parquet 0.25, rug 0.62 | fdb0327588df |
| - | v19_sess_v65c8_L268 | V60.2 | LATE_SLOW4 | cycle 8 L: left only from L1490k, 30 s, RUG ONLY, no extra shaping; selected: score 0.801 vs parent 0.796 | L: fric8 0.83, parquet 0.75, rug 0.81; R: rug 0.75, parquet 0.67, fric8 0.83 | L: fric8 0.83, parquet 0.67, rug 0.84 | fric8 0.75, parquet 0.38, rug 0.69 | 2e1d2c98f9f2 |
| - | v19_sess_v65c7_J293 | V60.2 | LATE_SLOW6 | cycle 7 J: continue both directions from J1728k, 36 s, backward floor only; selected: score 0.765 vs parent 0.757 | L: fric8 0.92, parquet 0.75, rug 0.81; R: fric8 0.67, parquet 0.42, rug 0.88 | L: fric8 0.92, parquet 0.67, rug 0.81; R: fric8 0.67, parquet 0.50, rug 0.84 | fric8 0.75, parquet 0.38, rug 0.69 | 95b1aca41247 |
| - | v19_sess_v65c7_L1045 | V60.2 | LATE_SLOW6 | cycle 7 L: continue left only from L1601k, 36 s, plain; selected: score 0.848 vs parent 0.822 | L: fric8 0.83, parquet 1.00, rug 0.78; R: rug 0.81, parquet 0.58, fric8 0.58 | L: fric8 0.83, parquet 0.83, rug 0.81 | fric8 0.75, parquet 0.25, rug 0.69 | 6f6675a7c057 |
| - | v19_sess_v65c7_R480 | V60.2 | LATE_SLOW6 | cycle 7 R: right only from J1728k, 36 s, backward floor only (the change that lifted right turns in cycle 6); selected: score 0.770 vs parent 0.712 | L: rug 0.81, parquet 0.75, fric8 0.83; R: fric8 0.67, parquet 0.67, rug 0.88 | R: fric8 0.67, parquet 0.50, rug 0.84 | fric8 0.75, parquet 0.25, rug 0.62 | 690ca759ee08 |
| - | v19_sess_v65c7_S566 | V60.2 | LATE_SLOW6 | cycle 7 S: continue the both-walker stop (S876k, ranks V60.2 / V63.1), judged after V60.2 walking this time; newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | S: fric8 0.83, parquet 0.88, rug 1.00 | S: fric8 0.83, parquet 0.92, rug 1.00 | - | ff1d7f537361 |
| - | v19_sess_v65c6_J1728 | V60.2 | LATE_SLOW6 | cycle 6 J: both directions from R700k, 36 s profile, extra shaping = backward-pitch floor only (below 2 deg robot-eq; forward cap and drag off); selected: score 0.798 vs parent 0.774 | L: fric8 1.00, parquet 0.75, rug 0.75; R: fric8 0.83, parquet 0.75, rug 0.78 | L: fric8 1.00, parquet 0.75, rug 0.78; R: fric8 0.58, parquet 0.75, rug 0.78 | fric8 0.62, parquet 0.62, rug 0.69 | 15fd954516d3 |
| - | v19_sess_v65c6_L1601 | V60.2 | LATE_SLOW6 | cycle 6 L: left only from R700k, 36 s profile, no extra shaping; selected: score 0.879 vs parent 0.827 | L: fric8 0.92, parquet 0.92, rug 0.84; R: rug 0.78, parquet 0.58, fric8 0.75 | L: fric8 1.00, parquet 0.75, rug 0.78 | fric8 0.50, parquet 0.50, rug 0.69 | 353114e70c73 |
| - | v19_sess_v65c6_R1582 | V60.2 | LATE_SLOW6 | cycle 6 R: right only from R700k, 36 s profile, no extra shaping; newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | R: fric8 0.67, parquet 0.50, rug 0.84 | R: fric8 0.58, parquet 0.75, rug 0.78 | (parent pair) fric8 0.50, parquet 0.62, rug 0.56 | 209ff650e032 |
| - | v19_sess_v65c6_S876 | V63.1 g0_5200k | LATE_SLOW6 | cycle 6 S: one stop network for both walkers: from S818k, env rank 0 walks V60.2 and rank 1 V63.1; judged after V63.1 walking (V60.2: the FULL run with the parent turn); newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | S: fric8 0.92, parquet 1.00, rug 1.00 | S: fric8 0.92, parquet 1.00, rug 1.00 | - | 47aa70582ca8 |
| - | v19_sess_v65c5_J780 | V60.2 | LATE_SLOW4 | cycle 5 J: both directions from L1490k, extra shaping OFF (the one-network bundle); selected: score 0.803 vs parent 0.780 | L: fric8 0.83, parquet 0.75, rug 0.84; R: fric8 0.92, parquet 0.75, rug 0.75 | L: fric8 0.83, parquet 0.83, rug 0.81; R: fric8 0.92, parquet 0.67, rug 0.69 | fric8 0.75, parquet 0.75, rug 0.69 | 03331eaf4631 |
| - | v19_sess_v65c5_L1507 | V60.2 | LATE_SLOW4 | cycle 5 L: continue left only from L1490k, no extra shaping (the cycle-4 winner); selected: score 0.858 vs parent 0.822 | L: fric8 0.83, parquet 0.92, rug 0.84; R: rug 0.69, parquet 0.50, fric8 0.92 | L: fric8 0.83, parquet 0.83, rug 0.81 | fric8 0.62, parquet 0.62, rug 0.75 | 3c2b66d111c1 |
| - | v19_sess_v65c5_R700 | V60.2 | LATE_SLOW4 | cycle 5 R: right only from L1490k, extra shaping OFF (cycle 4: shaping-on R declined); selected: score 0.759 vs parent 0.737 | L: rug 0.88, parquet 1.00, fric8 0.83; R: fric8 0.92, parquet 0.75, rug 0.69 | R: fric8 0.92, parquet 0.67, rug 0.69 | fric8 0.62, parquet 0.62, rug 0.75 | 0f96d81109d3 |
| - | v19_sess_v65c5_S832 | V63.1 g0_5200k | LATE_SLOW4 | cycle 5 S: continue S818k on V63.1 walking (rising in cycle 4), same recipe; newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | S: fric8 1.00, parquet 0.83, rug 0.97 | S: fric8 1.00, parquet 0.83, rug 0.97 | - | f9bccae509f8 |
| - | v19_sess_v65c4_J327 | V60.2 | LATE_SLOW4 | cycle 4 J: BOTH directions from J241k, 30 s profile, same recipe (the one-network bundle); selected: score 0.777 vs parent 0.728 | L: fric8 0.83, parquet 0.67, rug 0.84; R: fric8 0.58, parquet 0.83, rug 0.81 | L: fric8 0.67, parquet 0.75, rug 0.75; R: fric8 0.58, parquet 0.83, rug 0.75 | fric8 0.62, parquet 0.50, rug 0.69 | 9eec7b78b362 |
| - | v19_sess_v65c4_R1406 | V60.2 | LATE_SLOW4 | cycle 4 R: right only from J241k, 30 s profile, same recipe (the weaker direction); newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | R: fric8 0.50, parquet 0.67, rug 0.75 | R: fric8 0.58, parquet 0.83, rug 0.75 | (parent pair) fric8 0.62, parquet 0.62, rug 0.62 | 651e65a2a404 |
| - | v19_sess_v65c3_J241_slow30 | V60.2 | LATE_SLOW4 | cycle 3 J: BOTH directions (alternating) from R365, lr 3e-5: the one-network bundle; selected: score 0.676 vs parent 0.629 | L: rug 0.88, parquet 0.75, fric8 0.50; R: rug 0.62, parquet 0.75, fric8 0.25 | L: rug 0.88, parquet 1.00, fric8 0.75; R: rug 0.62, parquet 0.75, fric8 0.25 | rug 0.50, parquet 1.00, fric8 0.75 | 6898d3a6e263 |
| - | v19_sess_v65c3_L543_slow30 | V60.2 | LATE_SLOW4 | cycle 3 L: left only, parent = R-lineage R365 (plan tracking recipe), lr 3e-5; selected: score 0.708 vs parent 0.666 | L: rug 0.81, parquet 1.00, fric8 0.50; R: rug 0.56, parquet 0.75, fric8 0.25 | L: rug 0.88, parquet 1.00, fric8 0.75; R: rug 0.62, parquet 0.75, fric8 0.25 | rug 0.50, parquet 1.00, fric8 0.75 | f350b2de30da |
| - | v19_sess_v65c3_R232_slow30 | V60.2 | LATE_SLOW4 | cycle 3 R: right only from R365, lr 1e-4 (3.3x: are the 1-h updates too small?); selected: score 0.624 vs parent 0.592 | L: rug 0.88, parquet 0.50, fric8 0.75; R: rug 0.69, parquet 0.75, fric8 0.25 | L: rug 0.88, parquet 1.00, fric8 0.75; R: rug 0.62, parquet 0.75, fric8 0.25 | rug 0.50, parquet 1.00, fric8 0.75 | 4dd6fcf55e62 |
| - | v19_sess_v65c3_S814_slow30 | V60.2 | LATE_SLOW4 | cycle 3 S: continue c2 S 299k on slippery + extreme floors (same recipe); newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | S: fric10 0.79, fric2 0.92, rug 1.00 | S: fric10 0.83, fric2 0.92, rug 1.00 | (parent pair) fric8 0.50, parquet 0.62, rug 0.44 | d41c917070d6 |
| - | v19_sess_v65c2_L367 | V60.2 | LATE_SLOW | cycle 2 L: left only from V3: plan tracking x3 (as R), backward floor P_LO 5 k_lo 1.0, drag k 0.05 (was 0.5); selected: score 0.519 vs parent 0.519 | L: fric8 0.50, parquet 1.00, rug 0.29 | L: fric8 0.50, parquet 1.00, rug 0.29 | fric8 0.25, parquet 1.00, rug 0.19 | 2894004a7813 |
| - | v19_sess_v65q2_r365_slow30 | V60.2 | LATE_SLOW4 | quick win 2 (no new training): turn network c2 R365 (best so far; improves BOTH directions) with the 30 s LATE_SLOW4 profile; V60.2 walk, V17 stop | L: rug 0.88, parquet 1.00, fric8 0.75; R: rug 0.62, parquet 0.75, fric8 0.25 | L: rug 0.44, parquet 1.00, fric8 0.25; R: rug 0.19, parquet 1.00, fric8 0.25 | rug 0.50, parquet 1.00, fric8 0.75 | 426f095d5842 |
| - | v19_sess_v65q3_r365_slow36 | V60.2 | LATE_SLOW6 | quick win 3 (no new training): turn network c2 R365 with the 36 s LATE_SLOW6 profile; V60.2 walk, V17 stop | L: rug 0.94, parquet 0.75, fric8 1.00; R: rug 0.75, parquet 1.00, fric8 0.25 | L: rug 0.44, parquet 1.00, fric8 0.25; R: rug 0.19, parquet 1.00, fric8 0.25 | rug 0.50, parquet 1.00, fric8 0.75 | dbf424633590 |
| - | v19_sess_v65c2_R365 | V60.2 | LATE_SLOW | cycle 2 R: right: continue c1 ckpt_584k, same recipe; selected: score 0.551 vs parent 0.509 | R: fric8 0.62, parquet 0.75, rug 0.42 | R: fric8 0.62, parquet 0.75, rug 0.33 | fric8 0.38, parquet 0.88, rug 0.31 | 57f49113514d |
| - | v19_sess_v65c2_S299 | V60.2 | LATE_SLOW | cycle 2 S: stop on slippery + extreme floors: 45 % rug, 45 % friction levels 0/1/2/9/10, drag k 0.1; judged on rug / fric2 / fric10; selected: score 0.969 vs parent 0.958 | S: fric10 1.00, fric2 1.00, rug 0.94 | S: fric10 1.00, fric2 0.96, rug 0.94 | fric8 0.25, parquet 1.00, rug 0.19 | 109d2bf1a602 |
| - | v19_sess_v65c1_L804 | V60.2 | LATE_SLOW | cycle 1 L: left only, LATE_SLOW / 0.025, 60 % rug, pitch cap 12 + floor 4, drag penalty; newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | L: fric8 0.38, parquet 0.75, rug 0.33 | L: fric8 0.38, parquet 0.88, rug 0.33 | (parent pair) fric8 0.38, parquet 0.62, rug 0.31 | 8c8c9bf1c95e |
| - | v19_sess_v65c1_R584 | V60.2 | LATE_SLOW | cycle 1 R: right only, same + plan tracking x3 (w_plan 1.0, free 2 deg); selected: score 0.707 vs parent 0.634 | R: fric8 0.75, parquet 1.00, rug 0.54 | R: fric8 0.75, parquet 0.88, rug 0.46 | fric8 0.38, parquet 0.62, rug 0.25 | f479016421e7 |
| - | v19_sess_v65c1_S643 | V60.2 | LATE_SLOW | cycle 1 S: stop after V60.2 walking, any gait phase + after restarts, 60 % rug, pitch band + drag; newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule) | S: fric8 1.00, parquet 1.00, rug 0.98 | S: fric8 1.00, parquet 1.00, rug 0.98 | (parent pair) fric8 0.38, parquet 0.62, rug 0.31 | d4abacad4568 |
| - | v19_sess_v65q_v602_v3_slowturn | V60.2 | LATE_SLOW | quick win, no training: deployed V3 turn network + V17 stop with the slower LATE_SLOW turn profile (65 deg in 10 s, last 25 deg over 8 s) and 0.025 m/s during the turn | L: fric8 0.38, parquet 0.88, rug 0.33; R: fric8 0.75, parquet 0.88, rug 0.46; S: fric8 1.00, parquet 1.00, rug 0.98 | - | fric8 0.38, parquet 0.62, rug 0.31 | aff0f0af4ad0 |

## Mac: copy to the Pi (the zip or the folders)
```
cd ~/Desktop && scp -i ~/.ssh/id_ed25519_bluebot BlueBot_v65_turn_stop_20261213.zip BlueBot_v65_turn_stop_20261213.zip.sha256 leo@192.168.1.21:~/
```

## Pi: checksum, unpack, install (add-only, sha256 checked)
```
cd ~ && sha256sum -c BlueBot_v65_turn_stop_20261213.zip.sha256 && python3 -m zipfile -e BlueBot_v65_turn_stop_20261213.zip ~/v65_bundles
cd ~/v65_bundles/pi_install/v19_sess_v65c8_R1454 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c4_L1490 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c7_J293_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c5_R700_slow36 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c4_S818 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c8_J697 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c8_L268 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c7_J293 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c7_L1045 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c7_R480 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c7_S566 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c6_J1728 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c6_L1601 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c6_R1582 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c6_S876 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c5_J780 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c5_L1507 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c5_R700 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c5_S832 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c4_J327 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c4_R1406 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c3_J241_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c3_L543_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c3_R232_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c3_S814_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c2_L367 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65q2_r365_slow30 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65q3_r365_slow36 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c2_R365 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c2_S299 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c1_L804 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c1_R584 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65c1_S643 && bash install_on_pi.sh
cd ~/v65_bundles/pi_install/v19_sess_v65q_v602_v3_slowturn && bash install_on_pi.sh
```

## Pi: tests (per bundle: read-only rehearsal first, then the floor runs on the rug, in this order)

### v19_sess_v65c8_R1454
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c8_R1454 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_R1454 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_R1454 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_R1454 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c4_L1490
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c4_L1490 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_L1490 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_L1490 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_L1490 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c7_J293_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c5_R700_slow36
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700_slow36 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c4_S818
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c4_S818 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_S818 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_S818 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c8_J697
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c8_J697 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_J697 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_J697 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_J697 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c8_L268
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c8_L268 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_L268 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_L268 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c8_L268 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c7_J293
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_J293 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c7_L1045
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c7_L1045 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_L1045 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_L1045 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_L1045 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c7_R480
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c7_R480 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_R480 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_R480 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_R480 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c7_S566
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c7_S566 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_S566 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c7_S566 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c6_J1728
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c6_J1728 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_J1728 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_J1728 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_J1728 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c6_L1601
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c6_L1601 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_L1601 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_L1601 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_L1601 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c6_R1582
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c6_R1582 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_R1582 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_R1582 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_R1582 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c6_S876
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c6_S876 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_S876 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c6_S876 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c5_J780
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c5_J780 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_J780 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_J780 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_J780 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c5_L1507
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c5_L1507 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_L1507 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_L1507 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_L1507 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c5_R700
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_R700 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c5_S832
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c5_S832 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_S832 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c5_S832 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c4_J327
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c4_J327 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_J327 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_J327 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_J327 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c4_R1406
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c4_R1406 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_R1406 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_R1406 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c4_R1406 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c3_J241_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c3_J241_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_J241_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_J241_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_J241_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c3_L543_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c3_L543_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_L543_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_L543_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_L543_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c3_R232_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c3_R232_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_R232_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_R232_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_R232_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c3_S814_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c3_S814_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_S814_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c3_S814_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c2_L367
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c2_L367 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_L367 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_L367 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_L367 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65q2_r365_slow30
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q2_r365_slow30 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
```

### v19_sess_v65q3_r365_slow36
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 58 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 117 --script 6:Stop_and_Stand,9:Turn_Left,56:Turn_Right,103:Walk_Forward,110:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q3_r365_slow36 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
```

### v19_sess_v65c2_R365
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c2_R365 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_R365 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_R365 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_R365 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c2_S299
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c2_S299 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_S299 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c2_S299 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65c1_L804
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c1_L804 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_L804 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_L804 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_L804 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
```

### v19_sess_v65c1_R584
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c1_R584 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_R584 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_R584 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_R584 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
```

### v19_sess_v65c1_S643
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65c1_S643 --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_S643 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65c1_S643 --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
```

### v19_sess_v65q_v602_v3_slowturn
```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn --seconds 5 --command 0.025 --script 3:Stop_and_Stand
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, left turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, right turn"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 81 --script 6:Stop_and_Stand,9:Turn_Left,38:Turn_Right,67:Walk_Forward,74:Stop_and_Stand --trial-note "rug, full sequence: walk, stop, left 90, right 90, walk, stop"
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_v65q_v602_v3_slowturn --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop, restart, stop"
```

