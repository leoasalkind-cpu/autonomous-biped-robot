# Blue Bot: Turn Compare V1, Phase 1 setup (simulation only)

> **Update 2026-11-27:** Phase 1 has been trained, selected, filmed and compared on CMP_VALID (`results/compare_phase1_valid/`). Phase 2 (A2 / B2 / C2) is prepared and preflighted: see **REPORT_PHASE2.md** for the findings, the chosen changes and the launch command. The status paragraph below describes the state before Phase 1 training.

**Status.** A1 is selected. B1 and C1 are implemented, preflighted and probed, and are ready for you to train. Joint-motion videos exist for A1 and the scripted B/C baselines, and the comparison script is tested on development seeds. No B/C training has been run, and nothing has touched CMP_VALID or CMP_FINAL. Every protected file still matches: 362 files, covering the package, stop_and_stand_v1, and turn_in_place_v1 including Pilot A.

## The three candidates
| | motion | how it turns | learned part |
|---|---|---|---|
| **A1** | turns in place | pivots its planted feet, then one reset step (turn_in_place_v1) | Pilot A checkpoint `tip_pilot_3003k`, copied to `candidates/A1/` |
| **B1** | walks a 20 cm arc, stop to stop | frozen walker; its heading target is rotated along the arc | to train: 8 joint corrections plus 1 steering offset |
| **C1** | walks a 30 cm arc, stop to stop | identical to B1 | identical to B1 |

**Commands.** All three take a signed angle through `turn_left(a)` / `turn_right(a)`. They start only from settled HOLD_HOME and finish in powered HOLD_HOME. They keep the same handling of duplicate, stop and invalid commands, and walk forward only on `move_forward` (checked in preflight Q8).

**What differs between B and C.** Only the radius. Preflight Q4 checks that both use the same scripted parameters, learner, observations, reward, PPO settings and 3M-step budget, which is also Pilot A's budget.

## How the arc works, and the steering probe
- **What steers it.** A DEV probe (`results/dev_steer_probe.json`) compared two ways of steering the walker:
  - Rotating the walker's IMU heading target turned it at 11–14°/s, always in the requested direction.
  - Making one leg's stride longer than the other's gave less than 1°/s.

  So the arc controller uses the walker's heading input.
- **Walking the arc.** The controller uses stop_and_stand_v1's walking start and its controlled stop, both unchanged. The heading target follows the arc using the Pi's own odometry. The robot stops after travelling the arc length minus 30 mm, with the heading target 80 mm ahead along the arc.
- **Calibration.** Those two values were tuned on DEV seeds (`results/dev_arc_calibration.json`). One setting serves both radii.
- **Heading guard.** The guard is anchored to the start heading, uses the same rule as A, and the injected-fault test still trips it.

**Scripted steering probe** (`results/plots/scripted_steering_probe.png`): one DEV seed per cell, all six cells, the same pairs for left, right and both radii.

| | B 15° | C 15° | B 45° | C 45° | B 90° | C 90° |
|---|---|---|---|---|---|---|
| steered the requested way (completed turns) | 11/11 | 11/11 | 8/8 | 10/10 | 8/8 | 9/9 |
| median heading error, L / R | 8.1° / 3.9° | 6.1° / 3.2° | 11.9° / 8.5° | 9.4° / 1.5° | 18.6° / 11.2° | 15.1° / 13.3° |
| median endpoint error, L / R | 25 / 24 mm | 32 / 27 mm | 43 / 42 mm | 59 / 62 mm | 72 / 62 mm | 107 / 111 mm |
| protective stops | 1/12 | 1/12 | 4/12 | 2/12 | 4/12 | 3/12 |

The robot always steers the right way, but it **stops short of the target heading**, and the shortfall grows with angle. The protective stops are tilt or rotation-rate trips just after the walking start, in the low-grip, random and stiff/slow cells. I tried rate-limiting the heading target; it removed stops only by turning more slowly, which made heading error worse (`results/dev_plan_rate.json`). That option is left switched off.

**Video (scripted baseline).** `results/video_scripted_baseline_B/…_15deg.mp4` and `results/video_scripted_baseline_C/…_15deg.mp4` show left | right on the same cell and seed, with an inset map of the intended arc against the actual path. The synchronized joint-motion videos are described below.

## A1 selection (development data only)
1. **Shortlist.** I scored Pilot A's own gate log (TIP_SELECT, about 17 turns per direction): stops first, then the number of failed criteria, then distance. The gates are small and noisy, so stage 2 also took every 250K checkpoint from 1.5M on.
2. **Decision.** I re-evaluated 14 checkpoints and the scripted baseline on fresh CMP_DEV pairs at 15° (60 turns each). The rule, in order: fewest protective stops, then fewest failed criteria, then lowest worse-direction heading p95.

**Result: A1 = `tip_pilot_3003k`, the final checkpoint.**

| | stops | heading p95 | max torso distance p95 L / R |
|---|---|---|---|
| A1 (`tip_pilot_3003k`) | 1.7 % (1/60) | 1.8° | 140 / 201 mm |
| scripted baseline | 16.7 % | 4.4° | 393 / 368 mm |

- 2250K and 2500K tie on stops but fail more criteria and have a larger heading p95.
- A1 still fails 14 criteria across left and right, mainly compactness, foot slip and turn time.
- Full record: `results/a1_selection.json`.

## Pass criteria for B and C
Frozen before any FINAL run in `results/ARC_PASS_CRITERIA.json`. A keeps turn_in_place_v1's own criteria. All of these are checked separately for left and right.

- **Heading.** p95 error within 3° and bias within 1°; overshoot p95 within 3°. Same as A.
- **Follows the arc.** The torso stays within 15 mm + 10 % of the arc length of the intended arc (20 mm for B, 23 mm for C at 15°).
- **Ends where planned.** It stops within 20 mm + 15 % of the arc length of the intended endpoint (28 mm for B, 32 mm for C at 15°).
- **Safety, stillness and commands.** The same rules as A: protective stops ≤ 1 % and none in the nominal cell; HOLD_HOME ≥ 99 % and still for 5 s; command handling; left = right.
- **Mastery.** Both directions pass at two consecutive 50K checkpoints. The checkpoint is then copied to `mastered/arc_<A>deg/`, and training moves from 15° to 45° to 90°.

The scripted arc currently fails at 15° on:
- heading bias and p95;
- arc deviation and endpoint error;
- foot creep during the 5 s hold, in some cells;
- tilt during the hold, in the soft cell.

## Preflight
- **Simulation, 10/10** (`results/preflight.json`):
  - protected files match;
  - safety thresholds unchanged;
  - anchored heading guard with fault injection;
  - B = C apart from the radius;
  - exact left/right mirror symmetry;
  - a zero-initialised learner reproduces the scripted arc exactly;
  - the controller and policy use Pi-only inputs (126);
  - command handling;
  - seed blocks disjoint;
  - one end-to-end episode with every metric finite.
- **PPO preflight, B and C** (`results/ppo_preflight_{B,C}.json`): the real training path on a scratch directory.
  - A1–A5 pass: the optimiser holds only the 136,595 learner parameters, the walker is frozen in all 7 workers, protected files match, and FINAL seeds are untouched.
  - Checkpoints export, the gates run and the logs are written.
  - The forced-mastery path copies the checkpoint and advances to 45°.
  - The exported NumPy policy matches torch.

## Seeds
| block | use |
|---|---|
| CMP_DEV | probes, calibration, A1 choice |
| CMP_SELECT | B/C gates |
| ARC_TRAIN | B/C training |
| CMP_VALID | **fresh validation seeds** for the Phase 1 comparison (A1/B1/C1) that guides Phase 2; defined in `cmp_compare.py` |
| **CMP_FINAL** | untouched; reserved for the comparison after all six candidates (A1–C2) are fixed |

All blocks are new and disjoint from each other and from every earlier experiment. `cmp_compare.py` enforces the separation and logs every use in `results/seed_ledger.json`:
- CMP_VALID refuses any candidate set other than the one it was first used with.
- CMP_FINAL refuses anything but the six fixed candidates, and refuses a second use.

**Training code frozen.** The seven modules that training imports, plus the arc criteria, are hashed in `integrity/training_code_frozen.json`. During training every gate worker re-imports them from disk, so they must not change mid-run. Everything written after the freeze is in new files.

## Launch Phase 1 (B1, then C1)
```bash
cd /Users/leo/Downloads/BlueBot_models_20261123 && mkdir -p experiments/turn_compare_v1/runs && PYTHONPATH=portable nohup caffeinate -is /bin/zsh -c '.venv/bin/python experiments/turn_compare_v1/cmp/arc_train.py --branch B --run-dir experiments/turn_compare_v1/runs/B1 --steps 3000000 > experiments/turn_compare_v1/runs/B1.log 2>&1; .venv/bin/python experiments/turn_compare_v1/cmp/arc_train.py --branch C --run-dir experiments/turn_compare_v1/runs/C1 --steps 3000000 > experiments/turn_compare_v1/runs/C1.log 2>&1' > experiments/turn_compare_v1/runs/phase1.log 2>&1 &
```
Monitor:
```bash
tail -F /Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_compare_v1/runs/B1.log /Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_compare_v1/runs/C1.log
```
- **Order.** C1 starts when B1 ends, whether or not B1 succeeded.
- **Expected runtime:** about 1.5–1.75 h each, 3–3.5 h in total. This is an estimate from the preflight throughput.
- **Log.** Each 50K checkpoint prints the gate result for left and right, heading p95, endpoint p95 and the stop rate. Each run ends with `DONE; … protected files still match; walker unchanged`.

## Joint-motion videos (standard output)
`cmp/motion_video.py` writes `results/motion_videos/<cand>_<case>/`, containing the video, a CSV of synchronized traces, and `review.json`.

**Frame layout** (1920 × 1080, real time):
- **Robot:** front and side views, plus a top-down map with the intended and actual path on one scale.
- **Eight joints:** rows are hip roll, hip pitch, knee and ankle; columns are the physical left and right legs. Each panel overlays the final servo target and the simulated joint angle, in degrees.
- **Turn and timing:** commanded heading, steering target (arcs) and actual heading on one clock, with foot-contact lanes. Markers show turn start, braking, HOLD_HOME, protective stop and the first sign of trouble.

**Cases.** Every candidate uses the same two fixed cases (`results/motion_cases.json`). The difficult case adds a quarter-speed replay around the first sign of trouble.

**Done:** A1, scripted B and scripted C, nominal and difficult. Review with timestamps: `results/motion_videos/REVIEW.md`. Main findings:
- **A1** fails in its reset step. The right hip pitch servo falls behind its target first, at 1.42 s; tilt stop at 1.96 s.
- **Scripted B and C** fail identically. The command comes first: a 15° step in the walker's heading input at t = 0. The first measured signal is left hip roll tracking at 0.36 s; rotation-rate stop at 0.80 s.

The traced episodes reproduce the scored episodes exactly; I checked that before rendering.

## After training (evaluation only)
```bash
cd /Users/leo/Downloads/BlueBot_models_20261123
# 1. select + register (CMP_DEV, same rule as A1)
PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/select_ckpt.py --name B1 --run experiments/turn_compare_v1/runs/B1
PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/select_ckpt.py --name C1 --run experiments/turn_compare_v1/runs/C1
# 2. joint-motion videos, same cases as A1
for c in B1 C1; do for k in nominal difficult; do PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/motion_video.py --cand $c --case $k; done; done
# 3. Phase 1 comparison on fresh validation seeds
PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/cmp_compare.py --cands A1 B1 C1 --seeds CMP_VALID --n 10 --tag phase1_valid
```
- **Comparison output.** Per candidate and direction:
  - completion, with a 95 % interval;
  - protective stops and their reasons;
  - heading error and overshoot;
  - settled-and-still rate and turn time;
  - displacement for all three; arc deviation and endpoint error for B/C;
  - floor area swept by the whole robot, and clearance radius;
  - each candidate's own pass criteria, and command handling.

  It also draws a reliability-vs-floor-space plot.
- **Tested** on CMP_DEV (`results/compare_dev_test/`) with A1 and the scripted B/C standing in for B1/C1: 162 episodes, no errors.

We then choose the Phase 2 changes together. A2/B2/C2 use the same selection, video and comparison scripts.

## Caveats
- Turning in only 3M steps is uncertain. The scripted arc's heading shortfall and start-of-walk trips at larger angles are what the learner has to fix.
- The steering offset gives the learner real authority over the heading. The joint residual is limited to ±0.3 action units, as in A.
- **A1's stop rate is probably about 10–15 %, not the 1.7 % it was selected on.**
  - The selection sample (60 turns) had 1 stop. The CMP_DEV comparison test had 10 stops in 34 turns, mostly in the soft (5/8) and low-grip (3/6) cells.
  - The selection probably drew favourable seeds. I checked that the comparison's swept-area tracking does not change outcomes.
  - The CMP_VALID run will measure A1 properly. B1/C1 are selected on the same CMP_DEV pairs as A1, so the comparison stays like for like.
- The swept area is the union of the top-down shadows of the robot's 13 collision boxes on a 2 mm grid. The cables, LiDAR beam and any carried load are not included.

## Are B and C different tasks at 15°? (pre-launch check, evaluation only)
**Overlay** of the nominal scripted traces: `results/plots/bc_overlay_nominal_15.png`, made from the existing motion-video CSVs.
- The steering target is 15° from the first tick for both. The 80 mm lead divided by R is 23° for B and 15.3° for C, so both hit the 15° cap.
- B and C are **bit-identical until t = 1.22 s**. That is when B's stop is triggered: its commanded distance is 22 mm against C's 49 mm.
- The first signals to differ are B's mode (walking → stopping) and speed command, then the hip-pitch, knee and ankle targets.
- Braking: B 1.22 s, C 1.96 s. HOLD_HOME: B 2.64 s, C 3.38 s.

**Where the radius enters:**
- **Stopping:** arc length L = R·|A| (`arc_controller.py:118`), and commanded distance d = L − 30 mm (`:119`).
- **Steering:** heading plan min(|A|, (odometry + lead)/R) (`:215`). At 15° this is capped from t = 0.
- **Learner observations:** R/0.3 and odometry/d (`:182`), plus the plan-minus-progress feature. The critic also sees the arc deviation and the endpoint vector (`arc_train.py:178`).
- **Reward:** the intended arc and endpoint (`arc_train.py:139-141`), the path term (`:221`), and the HOLD_HOME bonus with an L-scaled tolerance (`:202`).
- **Criteria:** P1/P2 limits scale with L (`arc_criteria.py:62`).

**Lookahead probe** (CMP_DEV offset 1100, 56 matched turns per branch and variant): `results/dev_lookahead_probe.json`, `results/plots/dev_lookahead_probe.png`. The decision rule was fixed before running: (1) B's heading leads C's by at least 1.5° at 25 mm; (2) at least 75 % of turns end nearer their own endpoint; (3) no more stops than the current setting.

| lead (B / C) | heading at 25 mm, B / C | own endpoint, B / C | stops | heading error median, B / C | distinct? |
|---|---|---|---|---|---|
| current: 80 / 80 mm | 2.3° / 2.3° | 88 % / 80 % | 0 | −6.0° / −3.5° | no (test 1) |
| none | 0.5° / 0.6° | 59 % / 76 % | 1 | −14.3° / −12.4° | no |
| fixed 30 mm | 2.0° / 1.8° | 77 % / 78 % | 1 | −8.4° / −8.0° | no |
| R × 3° (10 / 16 mm) | 1.2° / 1.5° | 62 % / 78 % | 1 | −12.5° / −9.9° | no |
| R × 6° (21 / 31 mm) | 1.7° / 1.8° | 71 % / 78 % | 1 | −10.4° / −7.8° | no |

No variant produces two distinct arcs at 15°.
- The heading-vs-distance curves of B and C overlap in every variant, at every distance.
- The robot covers about the first 25 mm with under 3° of heading. That is the walker's start-up, and no lookahead changes it.
- A 15° arc is only 52 mm (B) or 79 mm (C) long, so there is no room left for the two curvatures to separate.
- A shorter lookahead only turns less, adding 2–11° of heading shortfall.
- What does separate B from C at 15° is walking distance, through the stop: the own-endpoint rate is 80–88 % with the current lead.
