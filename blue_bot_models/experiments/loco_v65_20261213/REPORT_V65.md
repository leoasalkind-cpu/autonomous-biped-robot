# V65 overnight: turning and stopping (12-13, simulation only)

Written for: the BlueBot team, for the morning physical session. Updated 2026-12-13 12:21. Nothing was sent to the Pi or the robot; every number is from simulation (1.839 kg, measured Pi servo bus timing, the Pi tilt rule, from standing after a real V60.2 walk + Stop_and_Stand).

## Summary

- Best after 8 cycles (final shared-seed comparison, 40 sequences per test): turn network c8 R1454k (cycle 8: right turns only, RUG ONLY, from L1490k) with the 30 s LATE_SLOW4 profile: left 0.85, right 0.76, full target sequence 0.76 (rug 0.83) vs the deployed V3 network at 30 s 0.79 / 0.64 / 0.46 (rug 0.42). Bundle v19_sess_v65c8_R1454 (V60.2 walking, V17 stop).
- The trained networks of cycles 4-8 are within one standard error (about 0.06) of each other; the order of the top three (c8 R1454k, c4 L1490k, c7 J293k at 30 s) is a simulation guess and the physical runs should decide. All of them are clearly better than the deployed V3 network on the full sequence.
- There is one turn network for both directions and it is mirror-symmetric by construction, so training either direction improves both; the left/right gap comes from the robot / state asymmetry, not from separate weights.
- Stopping is already reliable in simulation (stop + restart + stop 94-99 %); fine-tuning gave at most one extra success per 40, so the stop track was dropped in cycle 8.

## Recommended physical tests (in order)

1. Before any floor run: servo check (python3 ~/v13_imu/joint_check.py; the right hip-roll servo is the known weak joint) and the read-only rehearsal line of each bundle.
2. Space: a 30 s turn walks an arc of about 1.6 m forward per 90 deg (36 s: about 1.9 m); the full sequence needs about 2 m x 2 m of rug. Spot the robot as always.
3. v19_sess_v65c8_R1454 (30 s): left turn, right turn, then the full sequence (commands in COMMANDS_V65.md). If both single turns complete, run the full sequence twice.
4. v19_sess_v65c4_L1490 and v19_sess_v65c7_J293_slow30 (both 30 s): the same three runs; the simulation cannot separate the three networks, so keep whichever completes the most turns on the real rug.
5. If the 30 s turns are cut short by the heading watchdog (the robot barely rotates and stops partway), try v19_sess_v65c5_R700_slow36 (36 s) - more time per turn, larger arc.
6. v19_sess_v65c4_S818 only once V63.1 walks well on the rug (it uses the V63.1 walker).
7. Afterwards copy the ppo_floor_*.json logs back to the Mac so experiments/hw_analysis_20261212/hw_analysis.py can be rerun; note for each failure whether it was a backward tilt at the start of a turn, the heading watchdog, or something else.

Commands for every bundle: COMMANDS_V65.md (rehearsal, single turns, stop / restart, full sequence; script times follow each bundle's turn profile). Zip: ~/Desktop/BlueBot_v65_turn_stop_20261213.zip (+ .sha256).

## What the night showed

- Final comparison on one shared seed set (40 sequences per test, results/final/FINAL_TABLE.md, 12 candidates x 30 s / 36 s): c8 R1454k at 30 s ranks first (L 0.85 / R 0.76 / FULL 0.76), then c7 J293k at 30 s (0.80 / 0.69 / 0.79, best full sequence) and c4 L1490k at 30 s (0.83 / 0.76 / 0.72); every network trained in cycles 4-8 lands within noise of the others and clearly above the deployed V3 network (30 s: 0.79 / 0.64 / 0.46) and the cycle-2 R365 (0.77 / 0.70 / 0.60). For the trained networks 36 s is not consistently better than 30 s, so the faster 30 s profile (smaller arc) is preferred; c7 J293k (trained at 36 s) was re-exported at 30 s for that reason (v19_sess_v65c7_J293_slow30).
- Rug-only training (cycle 8) did not cost the other floors: R1454k parquet 0.88 / 0.75 and friction 8 0.88 / 0.88 (left / right) on the final seeds. Its gain over the parent is still within noise (+0.05 in its cycle, +0.01 to +0.04 in the final comparison).
- Settings that change on the Pi without retraining, tested on the same seeds (L1490k, 30 s): 0.035 m/s during the turn and/or 4 s of standing before the turn gave no gain over 0.025 m/s and 2 s (all within noise; right turns slightly worse) -> keep 0.025 m/s and the script times in COMMANDS_V65.md.
- Turn failures on the rug are (a) the heading watchdog: the robot rotates too slowly for the plan and gets "stuck" (barely advances, ~25 deg of rotation when the plan is at ~50 deg) and (b) BACKWARD Pi tilt stops (pitch minimum about -10 deg robot-equivalent) - not forward. The physical +20.3 deg forward stop came with V61.3, which was trained with a 10 deg minimum pitch.
- A slower plan is the biggest lever: 18 s -> 24 s -> 30 s -> 36 s profiles keep lifting rug turns (R365: left 0.69 -> 0.88 -> 0.88 -> 0.94, right 0.25 -> 0.50 -> 0.62 -> 0.75). It costs time and floor space: about profile + 8 s per turn and an arc of about 1.6 m (30 s) / 1.9 m (36 s) forward travel per 90 deg.
- The 1-hour fine-tunes move the turn network only a little: improvements per cycle are +0.03 to +0.07 (about the evaluation noise); the best checkpoint is usually the first or second (15-30 min). A higher learning rate (1e-4) degraded later checkpoints.
- The extra pitch-cap / backward-floor / foot-drag shaping hurt: in cycle 4 the left track without it gained on every checkpoint (0.80-0.82 vs parent 0.73) with unchanged pitch (median max 14.7 vs 14.3 deg robot-equivalent), while the right track with it declined on every checkpoint. From cycle 5 all turn tracks train without it.
- Remaining failures are mostly BACKWARD Pi-rule tilt stops (robot-equivalent about -9.5 deg) in the first seconds of a turn from standing, or right after a turn is cut short by the heading watchdog. Forward (+21 deg) stops happen only when the robot walks off after a cut-short second turn at 30 s. The training environment already ends an episode at the same 15 deg tilt.
- Selection noise: picking the best of 4 checkpoints on 32 rug + 24 other seeds inflates the winner by about +0.05. Re-evaluated on 28 new seeds per test (36 s), L1601k scored 0.72 on left turns (0.88 when it was selected) and J1728k 0.78 / 0.81. A weight average of L1601k + J1728k (both children of R700k) works (0.82 / 0.78, mean 0.80) but is not clearly better than J1728k (0.80); adding R1582k made right turns worse. The final pick therefore uses one large shared evaluation.
- The full-sequence score is very seed-dependent: L1490k completed it on the rug 0.81 on the cycle-4 seeds and 0.56 on 16 new seeds. Treat single-cycle FULL differences under about 0.15 as noise; the final pick uses a larger evaluation.
- The foot-drag penalty of the first recipe dominated the turn reward (about -1600 per episode); switching it to 10x lighter plus a stronger backward-pitch floor did not help the left track from the old V3 parent.
- Turn networks initialised from the V60.2 / V63.1 walkers do not turn at all (0-6 %, they only follow the rotating heading target weakly) - learning to turn from there would take many hours, so it was dropped.
- Stop: saturated on rug / parquet / friction 8 (0.94-0.99); on slippery / extreme floors 0.96-1.00 after cycle 2.

## Cycles (1 h of training per track, then every 15-min checkpoint vs its parent on the same new seeds)

Score = (2 x rug + parquet + friction 8) / 4 success share of the track's own test (joint tracks: mean of left and right; the stop track on its own surfaces). Differences under about 0.07 are within the evaluation noise.

| cycle | profile | track | idea | best | score | parent | per surface (best) | decision afterwards |
|---|---|---|---|---|---|---|---|---|
| 1 | LATE_SLOW | L | left only, LATE_SLOW / 0.025, 60 % rug, pitch cap 12 + floor 4, drag penalty | parent | 0.476 | 0.476 | L: fric8 0.38, parquet 0.88, rug 0.33 | R gained -> continue; L none (backward tilts, drag term dominated) -> L gets R recipe + backward floor + light drag; S saturated -> harder floors |
| 1 | LATE_SLOW | R | right only, same + plan tracking x3 (w_plan 1.0, free 2 deg) | ckpt_584k | 0.707 | 0.634 | R: fric8 0.75, parquet 1.00, rug 0.54 |  |
| 1 | LATE_SLOW | S | stop after V60.2 walking, any gait phase + after restarts, 60 % rug, pitch band + drag | parent | 0.990 | 0.990 | S: fric8 1.00, parquet 1.00, rug 0.98 |  |
| 2 | LATE_SLOW | L | left only from V3: plan tracking x3 (as R), backward floor P_LO 5 k_lo 1.0, drag k 0.05 (was 0.5) | ckpt_367k | 0.519 | 0.519 | L: fric8 0.50, parquet 1.00, rug 0.29 | L none again; R365 small gain; probe: R365 turns LEFT better than V3 too (mirror-symmetric policy) -> all tracks from R365, add a joint L+R track |
| 2 | LATE_SLOW | R | right: continue c1 ckpt_584k, same recipe | ckpt_365k | 0.551 | 0.509 | R: fric8 0.62, parquet 0.75, rug 0.42 |  |
| 2 | LATE_SLOW | S | stop on slippery + extreme floors: 45 % rug, 45 % friction levels 0/1/2/9/10, drag k 0.1; judged on rug / fric2 / fric10 | ckpt_299k | 0.969 | 0.958 | S: fric10 1.00, fric2 1.00, rug 0.94 |  |
| 3 | LATE_SLOW | L | left only, parent = R-lineage R365 (plan tracking recipe), lr 3e-5 | ckpt_543k | 0.708 | 0.666 | L: fric8 0.75, parquet 1.00, rug 0.54 | J241k best combined (L 0.708 / R 0.644); profile probe: 30 s plan lifts rug turns a lot -> cycle 4 trains + evaluates under LATE_SLOW4, parent J241k, 40 % more eval seeds |
| 3 | LATE_SLOW | R | right only from R365, lr 1e-4 (3.3x: are the 1-h updates too small?) | ckpt_232k | 0.624 | 0.592 | R: fric8 0.62, parquet 0.62, rug 0.62 |  |
| 3 | LATE_SLOW | J | BOTH directions (alternating) from R365, lr 3e-5: the one-network bundle | ckpt_241k | 0.676 | 0.629 | L: fric8 0.75, parquet 1.00, rug 0.54; R: fric8 0.62, parquet 0.62, rug 0.67 |  |
| 3 | LATE_SLOW | S | continue c2 S 299k on slippery + extreme floors (same recipe) | parent | 0.937 | 0.937 | S: fric10 0.83, fric2 0.92, rug 1.00 |  |
| 4 | LATE_SLOW4 | L | left only from J241k, 30 s profile, NO extra shaping (w_extra 0: pitch cap / floor / drag off) | ckpt_1490k | 0.821 | 0.727 | L: fric8 0.83, parquet 0.83, rug 0.81 | L without shaping gained on all 4 checkpoints (L1490k 0.821, FULL 0.78), shaped R declined, J327k +0.05 -> cycle 5: shaping off everywhere, all turn tracks from L1490k; S818k (V63.1 walking) rising -> continue |
| 4 | LATE_SLOW4 | R | right only from J241k, 30 s profile, same recipe (the weaker direction) | parent | 0.728 | 0.728 | R: fric8 0.58, parquet 0.83, rug 0.75 |  |
| 4 | LATE_SLOW4 | J | BOTH directions from J241k, 30 s profile, same recipe (the one-network bundle) | ckpt_327k | 0.777 | 0.728 | L: fric8 0.83, parquet 0.67, rug 0.84; R: fric8 0.58, parquet 0.83, rug 0.81 |  |
| 4 | LATE_SLOW | S | stop adapted to V63.1 walking (the new recommended walker): prefix walker V63.1 g0_5200k, from S17 3500k, rug-heavy; judged after V63.1 walking | ckpt_818k | 0.963 | 0.948 | S: fric8 0.92, parquet 1.00, rug 0.97 |  |
| 5 | LATE_SLOW4 | L | continue left only from L1490k, no extra shaping (the cycle-4 winner) | ckpt_1507k | 0.858 | 0.822 | L: fric8 0.83, parquet 0.92, rug 0.84 | all gains within noise (L1507k +0.04, R700k +0.02, J780k +0.02; FULL children <= parent) -> 30 s plateau; R700k best both-direction (L 0.90 / R 0.76) -> cycle 6 trains + evaluates at 36 s from R700k, J tests a backward floor alone; S flat -> one stop for both walkers |
| 5 | LATE_SLOW4 | R | right only from L1490k, extra shaping OFF (cycle 4: shaping-on R declined) | ckpt_700k | 0.759 | 0.737 | R: fric8 0.92, parquet 0.75, rug 0.69 |  |
| 5 | LATE_SLOW4 | J | both directions from L1490k, extra shaping OFF (the one-network bundle) | ckpt_780k | 0.803 | 0.780 | L: fric8 0.83, parquet 0.75, rug 0.84; R: fric8 0.92, parquet 0.75, rug 0.75 |  |
| 5 | LATE_SLOW | S | continue S818k on V63.1 walking (rising in cycle 4), same recipe | parent | 0.942 | 0.942 | S: fric8 1.00, parquet 0.83, rug 0.97 |  |
| 6 | LATE_SLOW6 | L | left only from R700k, 36 s profile, no extra shaping | ckpt_1601k | 0.879 | 0.827 | L: fric8 0.92, parquet 0.92, rug 0.84 | 36 s: L1601k +0.05 (L only), J1728k with the backward floor lifted right turns 0.72 -> 0.79 and gave the best FULL (0.66 vs 0.56); plain R and S flat -> cycle 7: L continues, J continues with the floor, R from J1728k with the floor, S judged on V60.2; weight-average probe of the cycle-6 networks |
| 6 | LATE_SLOW6 | R | right only from R700k, 36 s profile, no extra shaping | parent | 0.722 | 0.722 | R: fric8 0.58, parquet 0.75, rug 0.78 |  |
| 6 | LATE_SLOW6 | J | both directions from R700k, 36 s profile, extra shaping = backward-pitch floor only (below 2 deg robot-eq; forward cap and drag off) | ckpt_1728k | 0.798 | 0.774 | L: fric8 1.00, parquet 0.75, rug 0.75; R: fric8 0.83, parquet 0.75, rug 0.78 |  |
| 6 | LATE_SLOW | S | one stop network for both walkers: from S818k, env rank 0 walks V60.2 and rank 1 V63.1; judged after V63.1 walking (V60.2: the FULL run with the parent turn) | parent | 0.979 | 0.979 | S: fric8 0.92, parquet 1.00, rug 1.00 |  |
| 7 | LATE_SLOW6 | L | continue left only from L1601k, 36 s, plain | ckpt_1045k | 0.848 | 0.822 | L: fric8 0.83, parquet 1.00, rug 0.78 | 36 s: all within noise (L1045k +0.03, R480k +0.06, J293k +0.01; FULL flat 0.56-0.62); S flat 4th time -> cycle 8: rug-only training at 30 s from L1490k (best in the final comparison), no stop track |
| 7 | LATE_SLOW6 | R | right only from J1728k, 36 s, backward floor only (the change that lifted right turns in cycle 6) | ckpt_480k | 0.770 | 0.712 | R: fric8 0.67, parquet 0.67, rug 0.88 |  |
| 7 | LATE_SLOW6 | J | continue both directions from J1728k, 36 s, backward floor only | ckpt_293k | 0.765 | 0.757 | L: fric8 0.92, parquet 0.75, rug 0.81; R: fric8 0.67, parquet 0.42, rug 0.88 |  |
| 7 | LATE_SLOW | S | continue the both-walker stop (S876k, ranks V60.2 / V63.1), judged after V60.2 walking this time | parent | 0.937 | 0.937 | S: fric8 0.83, parquet 0.92, rug 1.00 |  |
| 8 | LATE_SLOW4 | L | left only from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_268k | 0.801 | 0.796 | L: fric8 0.83, parquet 0.75, rug 0.81 | rug-only at 30 s: R1454k +0.05 (also first in the final comparison: L 0.85 / R 0.76 / FULL 0.76, FULL rug 0.83), L268k and J697k flat -> loop ended at the 12-hour mark (13:15); final pick from the shared-seed comparison; c7 J293k re-exported at 30 s (its best profile) |
| 8 | LATE_SLOW4 | R | right only from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_1454k | 0.822 | 0.769 | R: fric8 0.83, parquet 0.83, rug 0.81 |  |
| 8 | LATE_SLOW4 | J | both directions from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_697k | 0.814 | 0.783 | L: fric8 0.92, parquet 0.83, rug 0.84; R: fric8 0.75, parquet 0.83, rug 0.75 |  |

## Full target sequence per cycle (walk, stop, Turn_Left, Turn_Right, walk, stop)

| cycle | pair | completed | rug | parquet | friction 8 | first failures |
|---|---|---|---|---|---|---|
| 1 | best R turn + best stop | 0.38 | 0.25 | 0.62 | 0.38 | {'turn L:heading': 8, 'turn R:heading': 5, '2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 1} |
| 1 | parent turn + parent stop | 0.41 | 0.31 | 0.62 | 0.38 | {'turn L:heading': 9, '2:tilt (Pi rule)': 4, 'turn R:heading': 2, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 1, '1:tilt (Pi rule)': 1} |
| 2 | best L turn + best stop | 0.41 | 0.19 | 1.00 | 0.25 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 5, 'turn R:heading': 5, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| 2 | best R turn + best stop | 0.47 | 0.31 | 0.88 | 0.38 | {'2:tilt (Pi rule)': 7, 'turn L:heading': 6, '1:tilt (Pi rule)': 1, 'turn R:heading': 1, 'walk+stop:hold': 1, 'turn L:heading miss': 1} |
| 2 | parent turn + best stop | 0.41 | 0.19 | 1.00 | 0.25 | {'2:tilt (Pi rule)': 7, 'turn L:heading': 5, 'turn R:heading': 4, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| 2 | parent turn + parent stop | 0.41 | 0.19 | 1.00 | 0.25 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 5, 'turn R:heading': 4, '1:tilt (Pi rule)': 3, 'walk+stop:hold': 1} |
| 3 | anchor turn (deployed V3) + parent stop | 0.44 | 0.38 | 0.62 | 0.38 | {'turn L:heading': 6, 'turn R:heading': 5, '2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
| 3 | best J turn + best stop | 0.53 | 0.50 | 0.50 | 0.62 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 3, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
| 3 | best L turn + best stop | 0.56 | 0.44 | 0.75 | 0.62 | {'turn L:heading': 6, 'turn R:heading': 4, '1:tilt (Pi rule)': 2, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1} |
| 3 | best R turn + best stop | 0.53 | 0.50 | 0.50 | 0.62 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 2, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1, 'turn L:gyro': 1, '3:tilt (Pi rule)': 1} |
| 3 | parent turn + parent stop | 0.50 | 0.44 | 0.62 | 0.50 | {'turn L:heading': 7, 'turn R:heading': 3, '1:tilt (Pi rule)': 2, '2:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
| 4 | anchor turn (R365, cycle 2) + parent stop | 0.69 | 0.69 | 0.75 | 0.62 | {'turn L:heading': 3, '2:tilt (Pi rule)': 3, 'walk+stop:hold': 1, 'turn R:heading': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1} |
| 4 | best J turn + best stop | 0.62 | 0.69 | 0.50 | 0.62 | {'turn L:heading': 4, '3:tilt (Pi rule)': 2, 'walk+stop:hold': 1, '2:tilt (Pi rule)': 1, 'walk-away+stop:hold': 1, '1:tilt (Pi rule)': 1, 'walk-away+stop:heading': 1, 'turn L:heading miss': 1} |
| 4 | best L turn + best stop | 0.78 | 0.81 | 0.75 | 0.75 | {'turn L:heading': 2, 'walk+stop:hold': 1, '2:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1} |
| 4 | parent turn + best stop | 0.56 | 0.62 | 0.50 | 0.50 | {'turn L:heading': 4, '3:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 3, 'walk+stop:hold': 1, '1:tilt (Pi rule)': 1, 'turn R:heading': 1, 'turn L:gyro': 1} |
| 4 | parent turn + parent stop | 0.62 | 0.62 | 0.62 | 0.62 | {'turn L:heading': 4, 'walk+stop:hold': 1, '1:tilt (Pi rule)': 1, 'turn L:gyro': 1, '3:tilt (Pi rule)': 1, 'turn R:heading': 1, '2:tilt (Pi rule)': 1, 'turn R:heading miss': 1} |
| 5 | anchor turn (deployed V3) + parent stop | 0.62 | 0.44 | 0.75 | 0.88 | {'2:tilt (Pi rule)': 5, 'turn L:heading': 4, '1:tilt (Pi rule)': 3} |
| 5 | best J turn + best stop | 0.72 | 0.69 | 0.75 | 0.75 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn R:heading miss': 1, 'turn R:hold': 1, 'turn L:heading miss': 1, '3:tilt (Pi rule)': 1} |
| 5 | best L turn + best stop | 0.69 | 0.75 | 0.62 | 0.62 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 3, 'turn R:heading miss': 1, 'turn L:heading': 1, 'turn L:heading miss': 1, '2:tilt (Pi rule)': 1} |
| 5 | best R turn + best stop | 0.69 | 0.75 | 0.62 | 0.62 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn L:heading miss': 2} |
| 5 | parent turn + parent stop | 0.75 | 0.75 | 0.88 | 0.62 | {'2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 1, 'turn L:heading miss': 1} |
| 6 | anchor turn (deployed V3) + parent stop | 0.62 | 0.69 | 0.50 | 0.62 | {'turn L:heading': 2, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 2, '2:tilt (Pi rule)': 2, 'turn L:gyro': 1, 'walk+stop:heading': 1, 'turn L:heading miss': 1, 'sequence:ended early': 1} |
| 6 | best J turn + best stop | 0.66 | 0.69 | 0.62 | 0.62 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn L:gyro': 2, '3:tilt (Pi rule)': 1, 'turn R:hold': 1, 'walk+stop:heading': 1, 'turn L:hold': 1} |
| 6 | best L turn + best stop | 0.59 | 0.69 | 0.50 | 0.50 | {'2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 1, 'walk-away+stop:hold': 1, 'walk+stop:heading': 1, 'turn L:heading': 1, 'turn L:gyro': 1, 'sequence:ended early': 1} |
| 6 | parent turn + parent stop | 0.56 | 0.56 | 0.62 | 0.50 | {'2:tilt (Pi rule)': 3, 'walk+stop:hold': 2, 'turn L:gyro': 2, 'turn L:hold': 2, 'turn L:heading': 1, '3:tilt (Pi rule)': 1, 'walk-away+stop:hold': 1, 'walk+stop:heading': 1} |
| 7 | anchor turn (deployed V3) + parent stop | 0.59 | 0.50 | 0.75 | 0.62 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 1, '0:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1} |
| 7 | best J turn + best stop | 0.62 | 0.69 | 0.38 | 0.75 | {'turn R:heading': 3, 'turn L:heading': 3, '1:tilt (Pi rule)': 2, 'sequence:ended early': 1, '3:tilt (Pi rule)': 1, '0:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1} |
| 7 | best L turn + best stop | 0.59 | 0.69 | 0.25 | 0.75 | {'2:tilt (Pi rule)': 3, 'turn R:heading': 2, '1:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 1, 'turn L:gyro': 1, '0:tilt (Pi rule)': 1, 'turn L:heading': 1, 'turn R:hold': 1} |
| 7 | best R turn + best stop | 0.56 | 0.62 | 0.25 | 0.75 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn R:heading': 2, 'turn L:gyro': 2, '3:tilt (Pi rule)': 2, 'sequence:ended early': 1, '0:tilt (Pi rule)': 1, 'turn R:heading miss': 1} |
| 7 | parent turn + parent stop | 0.59 | 0.62 | 0.38 | 0.75 | {'3:tilt (Pi rule)': 3, 'turn L:heading': 3, '2:tilt (Pi rule)': 2, 'sequence:ended early': 2, '0:tilt (Pi rule)': 1, 'turn R:heading': 1, '1:tilt (Pi rule)': 1} |
| 8 | anchor turn (deployed V3) + parent stop | 0.50 | 0.50 | 0.50 | 0.50 | {'turn L:heading': 5, '1:tilt (Pi rule)': 4, '2:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 1, 'turn R:heading': 1, 'turn L:heading miss': 1, 'turn L:gyro': 1, 'turn L:hold': 1} |
| 8 | best J turn + best stop | 0.50 | 0.62 | 0.25 | 0.50 | {'turn L:heading': 6, '1:tilt (Pi rule)': 2, 'turn R:heading miss': 2, '4:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1, 'turn L:heading miss': 1, 'turn R:heading': 1} |
| 8 | best L turn + best stop | 0.62 | 0.69 | 0.38 | 0.75 | {'turn L:heading': 4, '2:tilt (Pi rule)': 2, 'turn R:heading': 2, 'walk-away+stop:hold': 2, 'turn L:heading miss': 1, '1:tilt (Pi rule)': 1} |
| 8 | best R turn + best stop | 0.62 | 0.69 | 0.38 | 0.75 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 2, 'turn L:heading miss': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1, 'turn R:heading': 1} |
| 8 | parent turn + parent stop | 0.59 | 0.62 | 0.50 | 0.62 | {'turn L:heading': 4, '2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 1, 'sequence:ended early': 1, 'turn L:gyro': 1, 'turn L:heading miss': 1, 'walk-away+stop:hold': 1} |

## Bundles (all exported, parity-checked; standing rule: every finished model)

| bundle | profile | turn network | stop network | sim: left / right / full (rug) | sha256 |
|---|---|---|---|---|---|
| v19_sess_v65q_v602_v3_slowturn | LATE_SLOW | V3 ckpt_15418k | V17 S_hybrid_res 3500k | 0.33 / 0.46 / 0.31 | aff0f0af4ad0 |
| v19_sess_v65c1_L804 | LATE_SLOW | c1_L_slowprof_rug/ckpt_804k | V17 S_hybrid_res 3500k | 0.33 / - / - | 8c8c9bf1c95e |
| v19_sess_v65c1_R584 | LATE_SLOW | c1_R_plan_rug/ckpt_584k | V17 S_hybrid_res 3500k | - / 0.54 / 0.25 | f479016421e7 |
| v19_sess_v65c1_S643 | LATE_SLOW | ckpt_15418k | c1_S_v602_stops/ckpt_643k | - / - / - | d4abacad4568 |
| v19_sess_v65c2_L367 | LATE_SLOW | c2_L_plan_backfloor/ckpt_367k | V17 S_hybrid_res 3500k | 0.29 / - / 0.19 | 2894004a7813 |
| v19_sess_v65c2_R365 | LATE_SLOW | c2_R_cont584/ckpt_365k | V17 S_hybrid_res 3500k | - / 0.42 / 0.31 | 57f49113514d |
| v19_sess_v65c2_S299 | LATE_SLOW | ckpt_15418k | c2_S_hardfloor/ckpt_299k | - / - / 0.19 | 109d2bf1a602 |
| v19_sess_v65q2_r365_slow30 | LATE_SLOW4 | c2_R_cont584/ckpt_365k | V17 S_hybrid_res 3500k | 0.88 / 0.62 / 0.50 | 426f095d5842 |
| v19_sess_v65q3_r365_slow36 | LATE_SLOW6 | c2_R_cont584/ckpt_365k | V17 S_hybrid_res 3500k | 0.94 / 0.75 / 0.50 | dbf424633590 |
| v19_sess_v65c3_J241_slow30 | LATE_SLOW4 | c3_J_both/ckpt_241k | V17 S_hybrid_res 3500k | 0.88 / 0.62 / 0.50 | 6898d3a6e263 |
| v19_sess_v65c3_L543_slow30 | LATE_SLOW4 | c3_L_fromR365/ckpt_543k | V17 S_hybrid_res 3500k | 0.81 / 0.56 / 0.50 | f350b2de30da |
| v19_sess_v65c3_R232_slow30 | LATE_SLOW4 | c3_R_lr1e4/ckpt_232k | V17 S_hybrid_res 3500k | 0.88 / 0.69 / 0.50 | 4dd6fcf55e62 |
| v19_sess_v65c3_S814_slow30 | LATE_SLOW4 | ckpt_365k | c3_S_hard_cont/ckpt_814k | - / - / - | d41c917070d6 |
| v19_sess_v65c4_J327 | LATE_SLOW4 | c4_J_both_slow30/ckpt_327k | V17 S_hybrid_res 3500k | 0.84 / 0.81 / 0.69 | 9eec7b78b362 |
| v19_sess_v65c4_L1490 | LATE_SLOW4 | c4_L_noshape_slow30/ckpt_1490k | V17 S_hybrid_res 3500k | 0.81 / 0.84 / 0.81 | f9907f362daa |
| v19_sess_v65c4_R1406 | LATE_SLOW4 | c4_R_slow30/ckpt_1406k | V17 S_hybrid_res 3500k | - / 0.75 / - | 651e65a2a404 |
| v19_sess_v65c4_S818 | LATE_SLOW4 | c4_L_noshape_slow30/ckpt_1490k | c4_S_v63walker/ckpt_818k | - / - / - | 8680f41bfaeb |
| v19_sess_v65c5_J780 | LATE_SLOW4 | c5_J_noshape/ckpt_780k | V17 S_hybrid_res 3500k | 0.84 / 0.75 / 0.69 | 03331eaf4631 |
| v19_sess_v65c5_L1507 | LATE_SLOW4 | c5_L_cont1490/ckpt_1507k | V17 S_hybrid_res 3500k | 0.84 / 0.69 / 0.75 | 3c2b66d111c1 |
| v19_sess_v65c5_R700 | LATE_SLOW4 | c5_R_noshape/ckpt_700k | V17 S_hybrid_res 3500k | 0.88 / 0.69 / 0.75 | 0f96d81109d3 |
| v19_sess_v65c5_R700_slow36 | LATE_SLOW6 | c5_R_noshape/ckpt_700k | V17 S_hybrid_res 3500k | 0.83 / 0.79 / 0.83 | 3ee48fc32e41 |
| v19_sess_v65c5_S832 | LATE_SLOW4 | c5_R_noshape/ckpt_700k | c5_S_cont818/ckpt_832k | - / - / - | f9bccae509f8 |
| v19_sess_v65c6_J1728 | LATE_SLOW6 | c6_J_slow36_backfloor/ckpt_1728k | V17 S_hybrid_res 3500k | 0.75 / 0.78 / 0.69 | 15fd954516d3 |
| v19_sess_v65c6_L1601 | LATE_SLOW6 | c6_L_slow36/ckpt_1601k | V17 S_hybrid_res 3500k | 0.84 / 0.78 / 0.69 | 353114e70c73 |
| v19_sess_v65c6_R1582 | LATE_SLOW6 | c6_R_slow36/ckpt_1582k | V17 S_hybrid_res 3500k | - / 0.84 / - | 209ff650e032 |
| v19_sess_v65c6_S876 | LATE_SLOW6 | c6_L_slow36/ckpt_1601k | c6_S_bothwalkers/ckpt_876k | - / - / - | 47aa70582ca8 |
| v19_sess_v65c7_J293 | LATE_SLOW6 | c7_J_cont1728_backfloor/ckpt_293k | V17 S_hybrid_res 3500k | 0.81 / 0.88 / 0.69 | 95b1aca41247 |
| v19_sess_v65c7_J293_slow30 | LATE_SLOW4 | c7_J_cont1728_backfloor/ckpt_293k | V17 S_hybrid_res 3500k | 0.79 / 0.75 / 0.83 | 95df59d6fb47 |
| v19_sess_v65c7_L1045 | LATE_SLOW6 | c7_L_cont1601/ckpt_1045k | V17 S_hybrid_res 3500k | 0.78 / 0.81 / 0.69 | 6f6675a7c057 |
| v19_sess_v65c7_R480 | LATE_SLOW6 | c7_R_backfloor/ckpt_480k | V17 S_hybrid_res 3500k | 0.81 / 0.88 / 0.62 | 690ca759ee08 |
| v19_sess_v65c7_S566 | LATE_SLOW6 | c7_L_cont1601/ckpt_1045k | c7_S_bothwalkers_v602eval/ckpt_566k | - / - / - | ff1d7f537361 |
| v19_sess_v65c8_J697 | LATE_SLOW4 | c8_J_rugonly/ckpt_697k | V17 S_hybrid_res 3500k | 0.84 / 0.75 / 0.62 | fdb0327588df |
| v19_sess_v65c8_L268 | LATE_SLOW4 | c8_L_rugonly/ckpt_268k | V17 S_hybrid_res 3500k | 0.81 / 0.75 / 0.69 | 2e1d2c98f9f2 |
| v19_sess_v65c8_R1454 | LATE_SLOW4 | c8_R_rugonly/ckpt_1454k | V17 S_hybrid_res 3500k | 0.81 / 0.81 / 0.69 | 0c01da8ccb0f |

## Next

- Simulation has plateaued at about 0.80 for single turns and 0.75 for the full sequence: eight 1-hour fine-tunes moved the score by less than the evaluation noise. More of the same is not worth it.
- The next step should follow the physical failure mode. Backward tilt in the first seconds of a turn -> train a turn-start transition (a short step-in-place / forward weight shift before the heading target starts rotating). Turn cut short by the heading watchdog -> the slower 36 s profile, or retrain with a plan that rotates later (the watchdog itself stays unchanged). Robot drifts or the right hip roll sags -> hardware first (see REPORT_HW.md).
- If more simulation gain is wanted anyway: one longer run (4-6 h, larger batch, rug friction randomisation) from c8 R1454k instead of 1-hour fine-tunes, judged only on the shared final seeds (final_eval_v65.py).
- Stop: no further simulation work; check stop + restart + stop on the real rug with the bundles above.
