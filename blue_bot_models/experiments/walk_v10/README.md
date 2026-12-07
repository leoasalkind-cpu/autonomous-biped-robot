# BlueBot Walk V10: forward gap, hip-relative landing, straightness and friction range (simulation only)

**Status (2026-12-01):** prepared, full preflight passed, timing and resume tested. **Not trained.** You launch it on the Mac mini.
Nothing here uses the Pi. The existing walkers, deploy packages, turning experiments and Walks V7, V8 and V9 (including the V8-C and
V9-D checkpoints) are hash-protected: 3,095 files plus BOTH's 10, checked before and after the run.

## Launch, progress, pause and resume

```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
nohup caffeinate -i -m -s bash experiments/walk_v10/run_v10.sh >> experiments/walk_v10/runs/v10_sequence.log 2>&1 &
```

**Progress:**
```bash
.venv/bin/python experiments/walk_v10/v10/v10_progress.py
```

**Pause:**
```bash
pkill -f walk_v10/run_v10.sh; pkill -f walk_v10/v10/
```
To resume, run the launch command again.

**Sequence:**
1. A pre-run integrity check.
2. A quick preflight.
3. Arms A–E, at 7.5M steps each (`results/budget.json`).
4. The held-out final with the frozen ranking and the videos.
5. A post-run integrity check.

**Estimated time:** 7.6 h (7.0 h of training at a measured 1,484 steps/s).

**Results:** `runs/final/`
- `final.md`
- `final.json`
- `episodes.csv`
- `video_representative/` and `video_failure/`, each with `topdown_full_1x.mp4`, `topdown_full.png`, `startup_side_0.25x.mp4` and
  per-walker traces and touchdowns

**Editing:** all settings are in `config10.json`. It is frozen into `runs/config_used.json` at the first launch.

## Shared setup

- **Warm start:** every arm starts from the exact V9-D 2000k composite (sha256 `8de54519…`). Preflight check 1 confirms:
  - all parameters are identical in every arm;
  - the V05-A observation normalizer is identical and frozen;
  - the base actor and the V06-A2 startup correction are identical;
  - the gait period and the startup time window are identical;
  - over 499 ticks, observations, composite actions and joint states are identical to frozen V9-D.
- **Frozen comparisons:** V9-D 2000k and V8-C 8500k.
- **Robot and profile:** 1.806 kg, both V9 mass placements, and the Pi profile (10 s from rest, ramping at 0.010 m/s² to
  0.025 m/s, 219 mm commanded).
- **Unchanged from V9-D:** joint limits, Pi stops, PPO settings and every other setting. Only the V10 block is added.

| Arm | Gap target at touchdown | Friction μ (effective MuJoCo contact = the draw, verified to 2e-16) |
|---|---|---|
| A | 16 mm | V9's mixture: bands 0.40–0.50, 0.50–0.725 and 0.725–1.20 in rotation |
| B | 16 mm | Expanded 0.20–1.80: 60 % V9 mixture, 30 % U(0.20, 0.40), 10 % U(1.20, 1.80), as an exact 10-slot rotation |
| C | 32 mm | Expanded |
| D | 64 mm (stretch) | Expanded |
| E | 128 mm (stretch) | Expanded |

Arms B–E draw the identical friction sequence, episode by episode (checked).

## Measurements (simulation truth, never policy inputs)

- **Touchdown:** the first tick of sustained contact (≥ 0.15 BW for 2 ticks) after an unloaded swing of at least 20 ms. A
  touchdown is load-bearing if it reaches 0.5 BW.
- **Gap:** the landing sole center minus the other sole center, along the commanded start direction. Positive means the landing
  foot leads.
- **Hip-relative landing:** the landing sole center minus its own hip-pitch joint anchor, along the body's forward direction at that
  tick. The hip-carrier body origins sit on the fore-aft roll axes, 51 mm apart at rest, so the symmetric pitch anchors are used.
- **Stance width:** logged as an independent diagnostic.
- **Swing travel (V9's measure):** still logged.
- **Foot labels:** foot 0 is the physical **left** foot; the MJCF names are mirrored.

## Reward (identical structure in every arm; maximum 500 per episode)

**Straightness (tighter than V9):**
- costs on stride-averaged cross-track displacement (free 5 mm, scale 20 mm) and stride-averaged lateral velocity (free 2 mm/s,
  scale 6 mm/s), both relative to the commanded line;
- a small heading term;
- yaw rate logged, not penalized;
- a 20 mm in-stride sway costs nothing: 488.6 vs 489.1.

**Progress:** capped at the commanded pace.

**Step credit (each touchdown scored once):**
```
credit = (0.6 g_gap + 0.4 g_hip) * (0.4 g_clear(6 mm) + 0.3 g_air(80 ms) + 0.3 g_load)
         * g_prog * g_slip(opposite stance foot) * g_path(swing loops / reversals) * g_heading
```
- g_gap and g_hip give smooth, capped credit. g_hip's target is half the gap target, and at least 4 mm.
- The adjusted gap is min(gap − 2 × the trailing foot's backward motion, own swing travel).
- **Payment:** each alternating touchdown is paid min(its credit, the previous opposite-foot credit), so the weaker side of each
  left–right pair is what counts.

## Preflight findings (`results/preflight/preflight.json`)

### Parent V9-D

**Landing per foot:**

| Foot | Phase | Gap median | Gap 5–95 % | Hip-relative median |
|---|---|---|---|---|
| Left | Cruise | 16 mm | 2–32 mm | 31 mm |
| Right | Cruise | 13 mm | 0–31 mm | 32 mm |
| Left | Startup | 18 mm | — | 28 mm |
| Right | Startup | 15 mm | — | 25 mm |

**Share of touchdowns reaching each gap:**

| Gap | Share |
|---|---|
| ≥ 16 mm | 35–51 % |
| ≥ 32 mm | about 5 % |
| ≥ 64 mm | 0 |
| ≥ 128 mm | 0 |

**By grip:**

| Grip | Walking stops | Slip | Score |
|---|---|---|---|
| vlow (0.20–0.40) | 40 % | 66 mm/s | 0.05 |
| low | — | — | 0.73 |
| normal | — | — | 0.76 |

### Feasibility
- **Cadence:** the base gait's cadence is 3.93 touchdowns/s. A steady gap g therefore implies a pace of about g × 3.9:

  | Gap | Implied pace | × the commanded 0.025 m/s |
  |---|---|---|
  | 16 mm | 63 mm/s | 2.5× |
  | 32 mm | 126 mm/s | 5× |
  | 64 mm | 252 mm/s | 10× |
  | 128 mm | 504 mm/s | 20× |

- **Kinematics:** they allow a static fore-aft sole separation of about 107 mm at the crouch hip height (198 mm), and 150 mm with
  the hips 10 mm lower.
- **Verdict:** 16 mm is feasible. 32, 64 and 128 mm are flagged as stretch targets beyond the cadence-limited pace, and 128 mm
  would need about 1.3 m/s of swing-foot speed. A target is a reward reference, never a commanded servo position.

### Scenario totals

| Scenario | A (16 mm) | C (32 mm) | E (128 mm) |
|---|---|---|---|
| Clean walk at the commanded pace (6.5 mm gap) | 462 | 426 | 345 |
| Clean walk at the target gap | 489 | 489 | 489 |
| Diagonal walk, 12° | 312 | 341 | **398** |
| Figure-eight swing | 456 | 446 | 441 |
| One-sided catch-up | 321 | 321 | 321 |
| Trailing-foot drag-back | 111 | 111 | 111 |
| Rotated sideways | 245 | 245 | 245 |
| One foot re-touching | 269 | 269 | 269 |
| Marching in place / standing | 141 | 141 | 141 |
| Planted-foot skating | 226 | 226 | 226 |
| Long lunge into a stop | −7 | −7 | −7 |

- **Larger targets reward faster-than-commanded walking.** In E, a diagonal walk at the target gap outscores a straight walk at the
  commanded pace, although the straight walk at the target gap still scores highest.
- **Ending early never pays.** On real V9-D episodes, the lowest continuation value is 1.5, well above the −50 stop penalty.

## Comparison rule (frozen before training: `results/selection_rule_frozen.json`)

- **Comparisons:** A vs V9-D (the common reward changes), B vs A (friction), and C, D and E vs B (target size).
- **Episodes:** all on the same held-out V10_FINAL episodes, disjoint from the V10_DEV seeds used for checkpoint choice, with
  paired 95 % intervals.
- **Gates for the parquet ranking** (shared low + normal grip episodes):
  - walking stops ≤ V9-D + 0.03 per grip;
  - travel ≥ 0.9 × V9-D's and ≥ 219 mm;
  - no increase in peak or final cross-track;
  - slip ≤ +1 mm/s;
  - weaker-foot step-through ≥ 0.8.
- **Order:** among candidates that pass every gate, the larger paired score10 gain. If none passes, V9-D stays first.
- **Videos:** on two episodes of the first-ranked policy:
  - the normal-grip episode closest to its median;
  - the low or normal episode with the worst max(final cross-track / 100 mm, 1 − weaker-foot step-through).

  Every walker is rendered on the same two episodes.
