# Blue Bot: Turn Compare V1, Phase 2 setup (simulation only)

**Status.** A2, B2 and C2 are prepared, preflighted (8/8, plus a trainer preflight for each) and ready for you to train. Every change was chosen on CMP_DEV seeds. CMP_VALID was used once, by Phase 1. CMP_FINAL is untouched. The 362 protected files, the 8 frozen Phase 1 training modules and every Phase 1 checkpoint are unchanged.

## Phase 1 in one paragraph
B1 and C1 trained for 3M steps each and never mastered ±15°. Their selected checkpoints are early (B1 = 250k, C1 = 300k): later checkpoints had more stops. On CMP_VALID (`results/compare_phase1_valid/`, 51 turns per candidate and direction):
- **Completion:** 92–98 % for every candidate.
- **Heading:** A1 has the best heading (p95 1.3–1.7°). B1 and C1 undershoot by 3–5° (p95 9–12°).
- **Speed and space:** B1 and C1 are 3× faster (2.7 s and 3.4 s against A1's 8.7 s) and sweep similar floor area.
- **Hold:** the "settled and still" rate was 69 / 84 % for A1 L / R, 29 / 43 % for B1 and 53 / 57 % for C1.

## ±45° radius probe and heading vs distance
**Prepared probe:** `dev_probes/lookahead_probe.py --angle 45 --offset 1300`, outputs `results/dev_lookahead_probe_45deg.{json,png}`.
- With the current 80 mm lead, B's heading leads C's by +10.8° at 77.5 mm (the test needs ≥ 4.4°).
- It fails the own-endpoint test: only 70 % of C's turns end nearer C's endpoint.
- Only the 30 mm lead passes all three tests.

**Phase 1 checkpoints:** `results/phase2/heading_distance_45deg.png` runs the same measurement on the scripted arcs and on B1/C1, with left and right kept separate.

| | B − C at 77.5 mm | final heading B / C (target 45°) | stops B / C (of 31) |
|---|---|---|---|
| scripted, left | +10.1° | 38.3° / 39.7° | 3 / 1 |
| scripted, right | +7.8° | 38.5° / 41.2° | 3 / 0 |
| B1 / C1, left | +12.0° | 39.4° / 40.2° | 4 / 4 |
| B1 / C1, right | +11.2° | 39.7° / 41.4° | 3 / 1 |

At 45° B and C are clearly different arcs, both scripted and learned. Both stop 4–7° short of the target heading.

## 15° hold limits: what fails (CMP_VALID, completed turns)
| | A1 L | A1 R | B1 L | B1 R | C1 L | C1 R |
|---|---|---|---|---|---|---|
| holds failing any limit | 12 / 47 | 5 / 48 | 33 / 48 | 27 / 50 | 19 / 47 | 21 / 50 |
| foot slide > 3 mm | **12** | **5** | **33** | **27** | **19** | **21** |
| … foot slide as the only failure | 10 | 4 | 32 | 25 | 18 | 21 |
| torso drift > 5 mm | 2 | 1 | 1 | 2 | 1 | 0 |
| yaw drift, both-feet-loaded, lift-off, tilt | 0 | 0 | 0 | 0 | 0 | 0 |

**Foot slide is the hold failure, for every candidate and direction.**

## Poor command vs lagging servo (synchronized traces)
**Hold** (`results/phase2/trace_study.json`, `hold_study.json`: 96 traced 15° turns per candidate, CMP_DEV offset 200):
- **The command is steady.** In failing holds the final joint targets move only 0.2–0.5°, the same as in passing holds.
- **The servos give way.** Joint angles move 1.6–1.8° (0.5° in passing holds), mostly both hip rolls. Their error to the target they have *received* changes by 1.4–1.7° (0.4° in passing holds).
- **The cause is the stance the turn leaves.** Standing on the same robots for 6 s without a turn never exceeds 3 mm (median below 1 mm). At HOLD_HOME, failing holds have a track 8–11 mm *narrower* than before the turn (2–3 mm in passing holds). During the hold the feet slide 9–11 mm back apart, with the fore-aft split unchanged.
- **So the hold failure starts at the stop, not in the hold.** The feet are set down too close together, and the hip-roll servos slowly push them back toward the unchanged home target.
- **Where it happens:** mostly the soft, randomized, stiff/slow and low-grip cells; almost never nominal.

**Turn stops:**
- **A1** stops in the return step (1.36–1.42 s). The first signal is hip-pitch tracking above 6°. The target there lies inside the 5–95 % band of completed turns, and the error splits about equally into dead time (target vs received, 2.3–3.7°) and servo lag (received vs angle, 2.7–4.0°). The nominal case reaches 7.7° at the same moment. That is a reasonable command which the servo trails. The ">6°" flag is not specific to failures.
- **B1 / C1** (difficult case): the hip-roll target is close to the nominal one. On the reversal at 0.40–0.48 s the servo trails its *received* target by 5–7.6° (nominal 0.5–3°). That is servo lag under load, after the 15° heading step at the command.

## Probes (CMP_DEV; each change alone, then combined; Phase 1 checkpoints loaded)
**B/C steering onset.** The walker's heading target is held at the start heading for a delay after the command. The first weight transfer is measured at 0.38–0.42 s, so 0.38 s is "at the transfer".

| onset (B / C stops) | 15° | 45° |
|---|---|---|
| Phase 1: at the command, ~0.4 s before the transfer | 2 / 2 | **7 / 2** |
| 0.20 s (0.2 s before) | 2 / 1 | 12 / 6 |
| 0.38 s (at the transfer) | 2 / 2 | 14 / 7 |
| 0.55 s (after the first step) | 2 / 2 | 10 / 5 |
| ramp in over 0.4 s from the command | 1 / 1 | 14 / 7 |

- At 15°, onset at the transfer gives slightly better heading (B p95 12.5 → 11.3°, C 10.2 → 8.8°). Stops there are too rare to compare.
- At 45°, **every delay roughly doubles the stops** (pooled: 9 against 15–21 per 100 turns).
- Steering while both feet are still loaded is safer than starting the heading change at or after a foot unloads. **Onset kept as in Phase 1.**

**B/C braking and settling** (15°, B / C):

| | still for 5 s | foot slide > 3 mm | track narrowing (mm) | endpoint p95 (mm) |
|---|---|---|---|---|
| Phase 1 | 45 / 53 % | 30 / 25 | 8.1 / 5.1 | 45 / 57 |
| fade at double support only | 41 / 53 % | 32 / 25 | 7.7 / 4.8 | 46 / 67 |
| step in place 0.3 s before the fade | 53 / 64 % | 25 / 19 | 4.8 / 3.7 | 55 / 73 |
| step in place 0.52 s (both feet) | 43 / 62 % | 29 / 19 | 6.2 / 3.2 | 56 / 74 |
| settle test 1.0 s (was 0.5 s) | 53 / 66 % | 25 / 18 | 4.9 / 3.1 | 44 / 56 |
| hip-roll damping 0.02 | 36 / 53 % | 35 / 25 | 8.6 / 5.4 | 44 / 56 |
| **step in place 0.3 s + settle 1.0 s** | **57 / 74 %** | **23 / 13** | **3.0 / 2.1** | 54 / 73 |

**A return step after the pivot** (A1 policy):

| | stops 15° | stops 45° | still 15° / 45° | max distance p95 15° (mm) |
|---|---|---|---|---|
| Phase 1 (fade 0.35 s, blend 0.30 s) | 2 | 19 | 71 / 43 % | 168 |
| **fade 0.60 s, blend 0.40 s** | 1 | 11 | 76 / 58 % | 139 |
| pause 0.5 s before the quiet test | 1 | 13 | 78 / 62 % | 147 |
| both | 1 | 11 | 79 / 65 % | 172 (heading p95 3.0°, overshoot 9.8°) |
| amplitude ramp 1.0 s | 0 | – | 71 % | 200 (turn 12.4 s) |
| reset amplitude 0.2 / 0.5 | 2 | – | 71 % | 168 (identical: the threshold never binds) |

**Confirmation** on fresh CMP_DEV pairs (offsets 800 and 850, 8 seeds per cell), Phase 1 → chosen setting:

| | B 15° | C 15° | B 45° | C 45° | A 15° | A 45° |
|---|---|---|---|---|---|---|
| stops | 3 → 3 | 4 → 4 | 8 → 8 | 4 → 4 | 11 → 11 | 9 → 7 |
| still for 5 s | 43 → 55 % | 49 → 69 % | 36 → 62 % | 49 → 72 % | 62 → 67 % | 56 → 65 % |
| heading p95 | 11.3 → 9.4° | 7.8 → 9.0° | 12.1 → 12.2° | 13.1 → 13.7° | 1.4 → 1.8° | 1.8 → 1.5° |
| endpoint p95 (mm) | 44 → 58 | 62 → 70 | 90 → 99 | 105 → 111 | – | – |

## The three Phase 2 candidates
Each is warm-started from its Phase 1 selection: weights, log-std and optimiser state. The warm-started actor reproduces A1 / B1 / C1 to 1e-7.

| | warm start | the one change (`cmp/phase2/p2_settings.py`) |
|---|---|---|
| **A2** | A1 `tip_pilot_3003k` | return step: amplitude fade 0.35 → 0.60 s, residual blend 0.30 → 0.40 s |
| **B2** | B1 `arc_B_250k` | braking: step in place 0.3 s at zero speed before the fade; settling: 1.0 s of quiet (was 0.5 s) before HOLD_HOME; steering onset unchanged |
| **C2** | C1 `arc_C_300k` | **identical to B2** (the same settings object); only the radius differs |

**Unchanged from Phase 1 (per branch):**
- frozen walker; learner architecture with Pi-only inputs and mirror symmetry;
- reward, PPO settings, curriculum (15 → 45 → 90°);
- gate size, frozen criteria, mastery rule (two consecutive passing 50K gates), 3M-step budget;
- safety limits (preflight P2).

**What differs from Phase 1 training:**
- training episodes use seed offset 1, so they are new;
- all three runs gate on the same CMP_SELECT pairs (Pilot A gated on TIP_SELECT);
- every gate episode is checked to have run on the Phase 2 controller.

**Code:** all new, in `cmp/phase2/`. `turn_v2.py` holds the pure-NumPy controllers, which pull in no simulator module (P5). With default settings they reproduce Phase 1 episodes exactly (P3, 20/20). `controllers_v2.py` is the simulation-side dispatch. `p2_train.py` is the trainer and `select_p2.py` the selection script. `cmp_candidates.py` gained a three-line pass-through of a record's `v2` settings. The Phase 2 code is hashed in `integrity/phase2_code_frozen.json` and checked at every checkpoint.

## Launch (one command)
```bash
cd /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123 && nohup caffeinate -is /bin/zsh experiments/turn_compare_v1/cmp/phase2/run_phase2.sh > experiments/turn_compare_v1/runs/phase2.log 2>&1 &
```
- **What it runs:** A2, then B2, then C2, each to `runs/<cand>/`. Then, for each finished run: selection on CMP_DEV with the Phase 1 rule (`candidates/<cand>/`, `results/<cand>_selection.json`), the nominal and difficult joint-motion videos and CSVs (`results/motion_videos/<cand>_<case>/`), and a final integrity check.
- **Monitor:** `tail -F experiments/turn_compare_v1/runs/phase2.log experiments/turn_compare_v1/runs/phase2_logs/*.train.log`
- **Expected time:** about 3.5–4 h for training (Phase 1: A ≈ 0.8 h, B ≈ 1.3 h, C ≈ 1.1 h; B2/C2 episodes are about 0.8 s longer), plus about 15 min for selection and videos.
- **CMP_FINAL** stays reserved: `cmp_compare.py --cands A1 B1 C1 A2 B2 C2 --seeds CMP_FINAL --n 20 --tag final --all-six-fixed`, only once all six are fixed.

## What remains uncertain
- **Stops are rare, so stop differences are noisy.** At 15° every variant had 1–4 stops per 72–96 turns. The onset decision rests on the 45° runs (9 against 15–21 per 100 turns, paired).
- **The B2/C2 in-place step added 2 stops for C at 45°** on the probe pairs, both during the in-place step at the end of a right turn. The fresh confirmation pairs showed no increase (C 4 → 4). This is the main risk of the B2/C2 change.
- **B2/C2 endpoint error gets worse:** p95 +6 to +14 mm, because the in-place steps travel a little. The endpoint limit (28 / 32 mm) was already failed (44–62 mm). The stop distance (`dist_bias_m`) was deliberately not recalibrated, to keep a single change.
- **The settle-time part partly measures later.** The 1.0 s quiet window doesn't fix the narrow stance; it lets part of the re-widening happen before HOLD_HOME. On its own the in-place step gives 53 / 64 % still, and the combination 57 / 74 %.
- **A2 doesn't address A1's tilt stops at 15°** (11 → 11 on the confirmation pairs). It reduces stops at 45° (19 → 11 and 9 → 7) and improves holds and compactness.
- **A's turn-time tail.** A1 already fails turn time (p95 33–40 s at 15°, from repeated pivot/return cycles near the target). A2 leaves the tail about the same (9–10 against 8–11 turns over the limit). On the nominal video seed, a near-A1 dry-run A2 cycled for 31.8 s against A1's 6.1 s, so A2's nominal video may look slow.
- **The B1/C1 start-of-walk trip** (servo lag at the hip roll just after the heading step) is not targeted by Phase 2. The difficult case still trips for a near-B1 dry-run B2.
- **Warm starts from early checkpoints:** B1 and C1 are 250k / 300k checkpoints, chosen because later ones stopped more. Whether 3M more steps help or drift the same way is unknown; selection again picks the lowest-stop checkpoint.
- **Simulation only.** The servo model (kp spread, 30–80 ms dead time) decides the hold creep and the lag. On the robot, stiction and backlash may change both.

## Files
- **Analysis and probes:** `results/phase2/` (trace_study, hold_study, probe_*, heading_distance_45deg.png, dev_seed_ledger.json)
- **Preflights:** `results/phase2/p2_preflight.json` (8/8), `p2_preflight_{A2,B2,C2}.json`
- **Code:** `cmp/phase2/` (turn_v2, controllers_v2, p2_settings, p2_train, select_p2, probe, trace_study, hold_study, heading_distance, phase2_preflight, run_phase2.sh)
- **Phase 1 videos and CSVs, kept:** `results/motion_videos/{A1,B1,C1}_{nominal,difficult}/`
