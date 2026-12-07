# BlueBot Walk V11: swing clearance, then straight walking and stance width in both orders (simulation only)

**Status (2026-12-01):**
- Built, preflighted (full preflight PASSED), benchmarked and resume-tested on a labelled fixture.
- **The parent is unset.** No V11 training has started.
- You choose the parent after the V10 physical screen. You launch everything; nothing here touches the Pi.

## 0. Before you start: what you choose

1. **The parent: there is no default.** Supported parents are any checkpoint of the V8 controller stack:
   - V9-B 6500k;
   - V9-D 2000k;
   - V10-A and V10-B checkpoints, or their Pi exports.

   All of them share one inference path:
   - frozen V05-A base with its observation normaliser;
   - V06-A2 startup module × w(t);
   - K8 = 0.5 × the learned correction;
   - joint target = reference + 0.25 × the 0.6-filtered action.

   The preflight checked that the three candidates are compatible and roll out identically for 499 ticks in V11 and in their own
   environments (max |diff| = 0).
2. **The shared A**, after stage A: by the frozen simulation rule, or by hand after a physical A25 / A50 comparison.

## 1. Commands (Mac)

```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
```

**Freeze the parent**, once per run. The tag names the run, and a different parent is a new tag:
```bash
.venv/bin/python experiments/walk_v11/v11/parent.py select --tag p_v10a_2500k --checkpoint experiments/walk_v10/runs/v10_A/checkpoints/checkpoint_2500k --label "V10-A 2500k"
.venv/bin/python experiments/walk_v11/v11/parent.py select --tag p_v9b_6500k  --checkpoint experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k  --label "V9-B 6500k"
.venv/bin/python experiments/walk_v11/v11/parent.py select --tag p_v10b_6000k --from-export experiments/walk_v10/physical/export_20261201_160402/BlueBot_V10_Pi_inputs_20261201_160402.tar.gz --walker v10_b_6000k
```
`select` checks compatibility and step-zero parity, then freezes `runs/<tag>/parent.json` (path and hashes), `config_used.json` and
`budget.json`.

**Launch:**
```bash
nohup caffeinate -i -m -s bash experiments/walk_v11/run_v11.sh all <tag> >> experiments/walk_v11/runs/<tag>.log 2>&1 &   # whole tree, one night (~6.7-7.5 h)
nohup caffeinate -i -m -s bash experiments/walk_v11/run_v11.sh A   <tag> >> experiments/walk_v11/runs/<tag>.log 2>&1 &   # stage A only (~2.0-2.3 h)
```

**Choose the shared A** (both B branches start from it; it cannot change once B starts):
```bash
.venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag>                  # evaluate + recommend (cached; nothing frozen)
.venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag> --choose auto    # freeze the simulation rule's choice (refused if inconclusive)
.venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag> --choose A50     # or A25 / parent, e.g. after a physical comparison
.venv/bin/python experiments/walk_v11/v11/v11_export.py --run <tag> --branches A25 A50 # Pi inputs + trial plan for that comparison
```

**Continue:**
```bash
nohup caffeinate -i -m -s bash experiments/walk_v11/run_v11.sh B <tag> >> experiments/walk_v11/runs/<tag>.log 2>&1 &   # B1 + B2, then freeze them for C (~2.0-2.3 h)
nohup caffeinate -i -m -s bash experiments/walk_v11/run_v11.sh C <tag> >> experiments/walk_v11/runs/<tag>.log 2>&1 &   # C1 + C2 + final + videos (~2.5-2.8 h)
```
Other stages: `AB` runs A, the automatic freeze and B. `final` reruns the held-out comparison.

**Progress:**
```bash
.venv/bin/python experiments/walk_v11/v11/v11_progress.py --run <tag>
```

**Pause:**
```bash
pkill -f experiments/walk_v11/run_v11.sh; pkill -f walk_v11/v11/
```
Run it from a plain terminal, not from a command line that itself contains these paths.

**Resume:** rerun the same launch command.
- Finished branches are skipped.
- An unfinished branch continues from its latest complete checkpoint (weights, Adam state, reward normaliser, step counter) with its
  monitor records.
- The lineage (init checkpoint sha, clearance target, budget, config, parent) is re-checked, and the resume is refused if any changed.
- Frozen selections never change.

**Results:** `runs/<tag>/final/`
- `final.md`, `final.json`, `episodes.csv`;
- `video_representative/` and `video_failure/`.

## 2. Branch tree (equal budgets within a stage: 5.5M steps per branch, `results/budget.json`)

```
parent (frozen, explicit) ──┬── A25 (clearance 25 mm) ──┐
                            └── A50 (clearance 50 mm) ──┴─ shared A (rule or your choice) ──┬── B1 (+ straight) ── C1 (+ width)      ┐ identical final
                                                                                            └── B2 (+ width)    ── C2 (+ straight)   ┘ formula and evaluation
D (torso tilt): deferred, not in any automatic sequence
```

**Handoff rule** (identical at every arrow; both paths):
- load actor, critic and learned log-std from the selected checkpoint;
- **fresh Adam state**;
- constant learning rate 3e-5, restarted;
- fresh reward normaliser;
- critic warm-up with the actor frozen for 102,400 steps;
- step counter restarts at 0;
- same seed for both branches of a stage.

**Within-branch checkpoint selection** (same procedure everywhere):
- every 500k steps and at the end, on DEV seeds × 2 mass placements × low and normal grip, against the init and the frozen parent;
- ELIGIBLE = stop rate ≤ init + 0.05 per grip and travel ≥ 0.8 × the init's;
- choose the highest mean `score11`;
- the init itself (`checkpoint_0k`) is the fallback.

## 3. Reward

The reward is V10's walking objective R10, unchanged, plus bounded penalties. R10 covers progress along the starting line up to the
commanded pace, steps landing ahead of the other foot and the own hip (weaker side of each pair), the 6 mm / 80 ms step targets, slip,
drag, swing path, startup and the hardware factor. Its maximum is +500 per 10 s; `T` = 500 ticks and `N_exp` = 38.9 expected swings.

| Term | When | Formula | Max per 10 s |
|---|---|---|---|
| Clearance (all branches) | once per **expected** swing (gait clock; a missed lift-off counts) | −0.40 · T/N_exp · max(0, 1 − h / (H · ramp)) | −200 |
| Straightness (B1, C1, C2) | every tick | −[0.20 · min(1, c(stride-mean y; 5, 20 mm) + c(stride lateral velocity; 2, 6 mm/s)) + 0.10 · c(stride-mean heading; 2°, 8°)] | −150 |
| Stance width (B2, C1, C2) | each alternating load-bearing touchdown | −0.20 · T/N_exp · c_w(w / W0) | −100 |
| Walking stop | at the stop | −50 − every remaining penalty at its maximum | — |

**Clearance measure:**
- h = the peak, over the scheduled mid-swing (swing progress 0.15–0.85), of the **lowest sole point** (toe or heel, every foot geom)
  above the floor measured on the crouch;
- ramp = the reference gait's own 1 s startup amplitude;
- no bonus above H.

**Width measure:**
- w = |landing sole − other sole| projected on the **body lateral** axis at that tick;
- W0 = the same on the settled crouch of that episode;
- the band is free from 0.75 to 1.15 × W0, rising quadratically to full cost at 0.50 and 1.40 × W0.

**Logged only:**
- toe contact during each swing (ticks below 1 mm, and contact after the peak = kick then drag);
- frontal-plane leg angle and hip-roll joints at touchdown;
- pitch, roll, and pitch rate before and after each touchdown;
- yaw error and the stop trigger.

c(x; free, scale) = min(1, (max(0, x − free) / scale)²).

## 4. Preflight findings (`results/preflight/preflight.json`)

### Swing clearance feasibility (left and right separately)

| | Left | Right |
|---|---|---|
| Reference gait lift (ankle) | 8.6 mm | 8.6 mm |
| Kinematic max, full ±0.25 rad authority | 21.8 mm | 22.4 mm |
| Kinematic max, correction only (±0.125 rad) | 15.0 mm | 15.5 mm |
| Scripted lift synergy on the fixture: swings ≥ 25 mm | ≤ 14 % | ≤ 14 % |
| Scripted lift synergy on the fixture: swings ≥ 50 mm | 0 % | 0 % |

The scripted lift caused stops in 75–83 % of episodes.

- **25 mm is marginal, and 50 mm is infeasible** within the parent's controller.
- The kinematic figure assumes a level torso. Torso roll toward the stance foot adds some height, which is how the parents reach their
  ~10 mm.
- Neither height can be guaranteed without changing the reference lift or the action scale. Both are part of the Pi controller, so I
  did not change them.
- A50 therefore keeps a non-zero penalty throughout and tests whether pressure toward 50 mm yields more robust ≥ 25 mm swings or less
  stability. The A selection gates on stops, travel, drift and step-through.

### Candidate parents (CHECK seeds, 10 s, low + normal)

| | V9-D (fixture) | V9-B 6500k | V10-A 2500k | V10-B 6000k |
|---|---|---|---|---|
| Swing peak L / R median (mm) | 11 / 10 | 10 / 8 | 8 / 7 | 8 / 8 |
| Swings ≥ 25 mm (after 1 s) | 0 | 0 | 0 | 0 |
| Toe-contact share L / R | 0.23 / 0.28 | 0.23 / 0.28 | 0.26 / 0.30 | 0.26 / 0.29 |
| Touchdown width / standing W0 (131 mm) | 0.66 | 0.57 | 0.57 | 0.55 |
| Frontal leg angle | −12 / −13° | −13 / −14° | −13 / −14° | −13 / −14° |
| Pitch rate before → after touchdown (°/s) | +6.9 → −4.4 | +4.2 → +0.9 | +4.7 → +0.3 | +5.2 → +1.0 |

All candidates walk narrow, and their feet land inside their hips (a V-shape). That fits the V9-B mat observation.

### Reward scenarios (all PASS; maximum 500)

| Scenario | A25 | B2 | C |
|---|---|---|---|
| Clean straight steps at target clearance | 491 | 491 | 491 |
| Same with 20 mm lateral weight transfer | 490 | 490 | 489 |
| Parent-like 10 mm clearance | 379 | 379 | 379 |
| Brief kick then drag | 459 | 459 | 459 |
| Narrow (0.55 × W0) | 491 | 430 | 430 |
| Wide (1.55 × W0) | 491 | 396 | 396 |
| Sideways drift | 374 | 374 | 261 |
| V04-A-style sideways shuffle | −56 | −56 | −151 |
| High marching in place | 141 | 141 | 141 |
| Sliding on planted feet | 25 | 25 | 25 |
| Lunge into a stop | −95 | −179 | −305 |

**Ending early never pays:**
- synthetic stops at 1, 3, 6 and 9.5 s always score below continuing;
- on real fixture episodes, continuing beats stopping by at least 51.6 at every tick.

## 5. Frozen rules (`results/rules_frozen.json`, written before any training)

### Shared A (SELECT seeds, common 25 mm basis)

**Gates against the parent:**
- stops ≤ parent + 0.03 per grip;
- travel ≥ 0.9 × parent and ≥ 219 mm;
- peak cross-track ≤ parent + 10 mm;
- weaker-foot step-through ≥ 0.8.

**Improves:** weaker-foot 25 mm hit rate ≥ parent + 0.10, with no more toe contact.

**Order:** among candidates that pass and improve, the larger paired score11 gain. Gains within 0.01 go to the higher 50 mm hit rate.

**Outcomes:**
- no candidate passes and improves → retain the parent, with a 25 mm target for B and C;
- both qualify and their 95 % intervals overlap → **inconclusive**: you choose after a physical comparison.

### score11 (common scorecard)

score11 = 0.25 progress + 0.20 clearance (weaker foot) + 0.15 straightness + 0.10 width + 0.15 step-through + 0.15 grip − stopped

### Final

- FINAL seeds × 2 placements × low / normal × the **10 s and 20 s** profiles.
- **Per stage:** each stage against its immediate parent **and** the frozen V11 parent.
- **B1 / B2:** against the shared A.
- **C1 vs C2:** a TIE if the paired score11 interval contains 0 or |Δ| < 0.01.
- **LOST:** C against its B and B against A, when clearance, straightness, width or balance drops beyond the thresholds.
- **Phases:** startup (< 2.5 s), established, and finishing (return to crouch).
- **Reference:** V9-B 6500k is added when the parent is not V9-B.

### Videos

Every policy is rendered on two episodes of the latest-stage policy:
- **representative:** its normal-grip 20 s episode closest to its median score11;
- **failure:** its 20 s episode with a stop, or else the worst clearance + cross-track.

Each video set has side, front and top views at 1×, and side + front at quarter speed for the startup and for an aligned touchdown.

## 6. V11-D (deferred)

D is not in any sequence.

**Logged now:**
- pitch, roll, and pitch rate before and after each touchdown;
- the fraction of forward-rotating touchdowns that arrest the rotation;
- yaw error and the actual stop trigger.

The Pi stop thresholds (tilt 15°, heading 20°, 3 rad/s) and the IMU freshness checks are unchanged for A–C.

**Hypotheses to choose between after physical testing:**
- excessive backward lean;
- recoverable forward lean;
- a landing that fails to arrest forward rotation.

V9-A's two stops are distinct events: heading 21° on parquet, and total tilt 15.2° on the mat.

## Files

| File | Purpose |
|---|---|
| `config11.json` | every weight, threshold, stage, budget and rule |
| `v11/reward11.py`, `v11/env_v11.py` | R11 and the environment |
| `v11/parent.py` | parent selection, verification and freeze |
| `v11/v11_train.py` | one branch: lineage, handoff, monitor, selection, resume |
| `v11/v11_select.py` | shared-A and B selections |
| `v11/v11_eval.py` | matched evaluation and score11 |
| `v11/v11_final.py`, `v11/v11_video.py` | held-out comparison and videos |
| `v11/v11_export.py`, `v11/verify_on_pi.py` | Pi inputs for physical comparisons |
| `v11/v11_preflight.py`, `v11/v11_bench.py`, `v11/v11_progress.py`, `v11/integrity.py`, `run_v11.sh` | checks, timing, progress, integrity, sequence |
