# BlueBot Walk V9: five reward experiments from the Pi's V8-C (simulation only)

**Status:** prepared, preflighted, timing and resume tested. **Not trained.** You launch it. Nothing touches the Pi.
Everything V9 writes is in `experiments/walk_v9/`. The existing walkers, deploy packages, turning experiments, Walk V7 and all of
Walk V8 (including the V8-C checkpoint) are hash-protected: 2,655 files plus BOTH's 10 (`v9/integrity.py`).

## Launch, progress, pause and resume

```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
nohup caffeinate -i -m -s bash experiments/walk_v9/run_v9.sh >> experiments/walk_v9/runs/v9_sequence.log 2>&1 &
```

**Progress:**
```bash
.venv/bin/python experiments/walk_v9/v9/v9_progress.py
```

**Pause:**
```bash
pkill -f walk_v9/run_v9.sh; pkill -f walk_v9/v9/
```
To resume, run the launch command again. Finished branches are skipped, an unfinished branch continues from its latest checkpoint,
and the final runs once.

**Results:** `experiments/walk_v9/runs/final/`
- `final.md`
- `final.json`
- `episodes.csv`
- `video_low/` and `video_normal/`, each with `walk_1x.mp4`, `first_steps_0.25x.mp4` and `paths.png`

**Sequence:**
1. A quick preflight.
2. Branches V9-A, B, C, D and E in turn, each with an equal budget (`results/budget.json`).
3. The held-out comparison on fresh seeds.
4. The matched videos.
5. An integrity check.

**Editing:** all weights and thresholds are in **`config9.json`**. It is frozen into `runs/config_used.json` at the first launch,
so a resumed run keeps the settings it started with.

## What is shared

**Starting point:**
- Every branch starts from the exact V8-C 8.5M checkpoint the Pi ran (sha256 `499964af…`, the hash in the Pi's policy log). That
  includes its actor, critic and learned exploration std.
- It also uses V8's full controller and observation handling: the frozen V05-A base, the V06-A2 startup correction and V8-C's
  correction e, which sees the 116 Pi-available inputs.
- Preflight check 1 compares every branch at step zero with V8-C. All parameters are identical, every action difference is 0, and
  V8Env and V9Env give identical observations and joint states for 249 ticks.

**Training setup (identical in all branches):**
- the 1.806 kg robot;
- V8-C's randomized friction (bands 0.40–0.50, 0.50–0.725 and 0.725–1.20, in strict rotation);
- the same seeds, PPO settings and budget;
- the Pi stop limits, unchanged: tilt 15°, rotation 3 rad/s, heading 20°, 3 BW break.

**Profile:** the Pi floor launcher:
- start from the settled crouch;
- ramp 0 → 0.025 m/s at 0.010 m/s², which commands 219 mm in 10 s;
- then the Pi return to crouch.

Evaluations never apply a kick. Training keeps V06's symmetric random start spin in half the episodes, for robustness.

**Frozen baseline:** V8-C itself, deterministic.

## Reward (identical formula in every branch; printed by the preflight)

```
r(tick) = [s_prog q_prog + s_grip q_grip + s_str q_str] * exp(-hardware)
        + s_steps * T / N_exp * credit       per scored touchdown, summed credit capped at N_exp
        + s_start * T * startup credit       one time, <= 1
        + stop_penalty (-50)                 walking stop: fall, tilt, rotation or heading stop (the episode ends)
        + ret_ok (+1) / ret_fail (-1)        return to crouch, after a completed walk only (separate, small)
```

- **Normalization:** T = 500 walking ticks and N_exp = 38.9 touchdowns (the reference cadence × 10 s). The maximum walking reward is
  500 in every branch.
- **Shares (A, B, C):** steps 35 %, progress 30 %, grip 15 %, straightness 15 %, startup 5 %.
- **Shares (D, E):** startup 15 %, with the rest scaled by 0.85/0.95.
- **Ending early never pays.** Every walking reward is ≥ 0, and the preflight checks this tick by tick on real V8-C episodes.

| Branch | Experiment | Settings |
|---|---|---|
| V9-A | Control | Full credit at 3 mm clearance, 40 ms unloaded, 8 mm forward swing travel |
| V9-B | Double the targets | A with only those three changed: 6 mm, 80 ms, 16 mm |
| V9-C | Reduce the figure eight | B plus the swing-path factor in each step's credit (lateral excursion beyond 6 mm, fore-aft reversals beyond 2 mm), measured relative to low-passed hips in the heading frame |
| V9-D | Start without the push | B with startup share 15 % |
| V9-E | Combined | B plus C's path factor plus D's startup share |

**Inherited reward terms:** they are no longer paid, but each is still computed and logged per episode (`inh_*` in the episode
records and `results/preflight/preflight.json`). The exception is the parent's own hardware penalty exponents, which are kept as a
multiplicative factor: impact, servo overload and load, joint limits, leg collision, backdrive, and V04's hard landing.

## Selection

- **During training:** every 500k steps and at the end of the budget, each checkpoint is compared with V8-C on development seeds
  (12 × 2 mass placements × the low, medium and normal grip bands).
- **Chosen checkpoint:** the one with the highest mean `walk_score9` whose walking-stop rate is no more than V8-C's + 0.05 in every
  grip. If none qualifies, the fallback is `checkpoint_0k`, which is V8-C itself.
- **The return to crouch is never a criterion.**
- **Final:** the chosen checkpoints and V8-C on fresh seeds (48 × 2 placements × 3 grips), with paired 95 % intervals. Walking and
  the return are reported separately.

See `v9/v9_eval.py` for the metric definitions and `v9/v9_final.py` for the draft recommendation rule.

## Preflight findings to read before interpreting results (`results/preflight/preflight.json`)

### In simulation, V8-C over-walks the Pi command
- **Distance:** 623 mm in 10 s against 219 mm commanded, about 2.8x.
- **Steps:** about 32 mm of forward swing travel, 10 mm of clearance and 220 ms unloaded.
- **Swings meeting the targets:**

  | Swings meeting | Original (3 mm / 40 ms / 8 mm) | Doubled (6 mm / 80 ms / 16 mm) |
  |---|---|---|
  | All swings | 96 % | 86 % |
  | First two touchdowns | 48 % | 26 % |

- **16 mm is rare only at startup.** Of the first two touchdowns, 63 % travel at least 8 mm and 42 % at least 16 mm, and the median
  first clearance is 1.7 mm. Only 7 % of V8-C episodes pass the branch-neutral first-two-step test.
- **Implication:** V8-C's sustained gait already exceeds the doubled targets, so in simulation B can differ from A mainly at
  startup. The physical problem (little progress, slip, figure eight) is a gap between simulation and the robot. Any simulated
  improvement needs parquet verification.

### Cadence and B's targets
- The reference cadence is 3.84 touchdowns/s, so at the Pi's 0.025 m/s a walker needs only about 13 mm of forward travel per swing.
- B's 16 mm target therefore implies either a faster pace or fewer steps.
- Synthetic clean walk at the commanded pace: A 488, B 447. With 2x step length: B 488.

### Progress term
The "ahead of the command" penalty is **off** (`progress.ahead_free_m` null). Otherwise it would zero the 30 % progress share for
most of every V8-C episode and train the gait to slow down, while the real robot barely moves. Progress is capped at the commanded
pace, so walking faster earns nothing extra.

### Scenario totals (branch A, maximum 500)

| Scenario | Total |
|---|---|
| Clean forward walk | 488 |
| Sliding forward on planted feet | 252 |
| Marching in place | 160 |
| Lunge into a stop | −14 |

Discounted returns are in the json.

### Swing path (branch C)

| Swing | g_path | Step credit |
|---|---|---|
| Direct | 1.0 | 0.81 |
| Figure eight (same clearance and landing) | 0.0 | 0 |
| Direct, with V8-C's measured pelvis sway (19.6 mm) | 1.0 | 0.81 |

- Relative to raw, unfiltered hips, the same sway would show 5 mm of lateral excursion. That is why the hips are low-passed.
- 45 % of V8-C's swings already exceed 6 mm of lateral excursion or reverse fore-aft, so C's term will be active from the start.

### Inherited reward audit (V8-C per episode)
- The inherited reward totals 2,589. Goal V2's progress term alone pays 1,322 (speed toward a 50 m goal), V8's R8 pays 300, and the
  servo-load penalty costs 274.
- V9 pays 382 out of a maximum of 500. The hardware factor averages 0.84.

## Files

| File | Purpose |
|---|---|
| `config9.json` | every weight, threshold, branch setting and budget |
| `v9/reward9.py` | the R9 scorer, also used by the synthetic preflight scenarios |
| `v9/env_v9.py` | V8-C's environment with the R9 reward and the reward audit |
| `v9/v9_eval.py` | matched evaluation, branch-neutral metrics and `walk_score9` |
| `v9/v9_train.py` | one branch: init, monitoring, selection and resume |
| `v9/v9_preflight.py` | the checks |
| `v9/v9_final.py`, `v9/v9_video.py` | the held-out comparison and the videos |
| `v9/v9_progress.py`, `v9/integrity.py`, `run_v9.sh` | progress, integrity and the resumable sequence |
