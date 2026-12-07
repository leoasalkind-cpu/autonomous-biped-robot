# BlueBot Walk V8: three friction branches from the Pi's V06-A2 walker (simulation only)

**Status (2026-11-30): prepared and verified, NOT trained.** You launch it. Nothing touches the Pi, and powered tests are a separate step.
The existing walkers, turning experiments, Pi deploy packages, BOTH and Walk V7 are unchanged: 2,237 protected files plus BOTH's 10
match `integrity/protected_before.json`.

## What V8 is

```
a = clip( a_V05A + 1.0 w(t) d_A2 + 0.5 e ,  -1, 1 )
```

- **Parent, frozen:** `a_V05A + w(t) d_A2` is the V06-A2 400K composite that ran on the Pi. The local `portable/v06a2_400k` files
  are byte-identical to the components the Pi logged.
- **New residual e:** bounded to ±0.5 action units (±7.2° of joint target) and active for the whole episode, so unlike d_A2, which
  fades out by 2.5 s, it can change both the startup and sustained walking.
  - Its inputs are the 116 entries d_A2 already uses on the Pi.
  - It starts as V06-A2's own learner with its output layer zeroed. At step 0, V8 matches the deployed controller to 1.4e-7 over
    750 observations (preflight check 4), and its episodes are bit-identical to the parent's (check 5).
- **Identical in A, B and C:**
  - initialization, trainable parameters, reward, seed and step budget;
  - PPO settings (V06-A2's: lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, rollout 4096, batch 512, applied std 0.09, 40,960-step
    critic warm-up);
  - every non-friction randomization.
- **Only difference:** the floor friction (below).

**Training episodes:**
- **Pi floor launcher (60 %):**
  - start from the settled crouch at gait phase 0;
  - ramp at 0.010 m/s² to 0.025 m/s and walk 250 ticks (5 s);
  - then the Pi's return-to-crouch sequence, simulated with the episode's own servo and bus model, during which no policy acts.
- **V06-A2's native profile (40 %):** 0.065 m/s with a 0.013 m/s² ramp, 8 s.

**Mass:** the assembled 1.806 kg robot with both covers, LiDAR and camera (Walk V7's mass model).

### The Pi's return to crouch (reconstructed from the trial records)

- **Sequence:** every 0.1 s each servo gets q_k = q_last + (q_home − q_last)·min(k, 15)/15. That is a synchronized 1.5 s linear
  ramp from the last walking target, followed by holding home until 2.0 s and releasing torque.
- **Safety:** the floor attitude check (tilt 15°, rotation 3 rad/s) stays active throughout.
- **Source:** the Pi's launcher code (`walk_from_home.py`) is not on this Mac, so this comes from what the Pi actually wrote
  (`samples.jsonl` written-target events and `events.csv` phases).

## Friction (`results/friction_frozen.{json,md}`, frozen before training by `v8/probe.py`)

**How V06-A2's friction works**, inspected rather than assumed:
- Each episode draws s ~ U(0.5, 1.2) inside the base physics randomization. Reset order: mass variant → base randomization →
  settle.
- That draw scales the sliding friction of every geom. Floor, soles and shoes are all nominal 1.0, at equal priority.
- MuJoCo combines a contact pair's coefficients with max(), so the effective sole–floor coefficient equals s. Measured from the
  active contacts over 200 resets, the difference is at most 2e-16.
- condim is 3, so torsional (0.005) and rolling (1e-4) friction are inactive. They stay that way in every branch, along with contact
  softness, actuators and all other distributions.

**Probe:** the frozen parent on the Pi profile, 24 matched episodes per level:

| μ | slide rate | clean steps (median) | clearance | travel | stops |
|---|---|---|---|---|---|
| 0.85 (typical) | 16 mm/s | 16 | 7.3 mm | 165 mm | 0 % |
| 0.60 | 17 mm/s | 15 | 7.5 mm | 178 mm | 0 % |
| **0.40** | **34 mm/s (2.1×)** | **10** | 5.2 mm | 161 mm | 0 % |
| 0.35 | 55 mm/s | 4 | 3.4 mm | 136 mm | 0 % |
| 0.30 | 80 mm/s | 1 | 1.3 mm | 104 mm (sliding) | 17 % |

| Branch | Training surface |
|---|---|
| **V8-A**, very slippery | μ = 0.40 fixed: the lowest level where the parent still takes forward steps with at least 2× its planted-foot slip |
| **V8-B**, moderately slippery | μ = 0.60 fixed: midway between A and the parent's typical 0.85 |
| **V8-C**, randomized | one band per episode in strict rotation: low [0.40, 0.50], medium [0.50, 0.725], normal/high [0.725, 1.20]; μ uniform within the band; realized values logged to `runs/v8_C/realized_friction.csv` |

## Objective (`v8/env_v8.py`, identical for all branches)

**Base:** the parent's reward (V05-A's full reward and V06-A2's startup and hand-over costs).

**Added per tick:** an alive allowance of 1.0 minus the capped sum of these costs:

| Cost | What it penalizes |
|---|---|
| Lag | Torso behind the integrated command: no standing still or shuffling |
| Ahead | Torso ahead of the command: no lunging |
| Planted-foot slip | Slip of feet carrying ≥ 0.25 body weight: no sliding |
| Toe drag | Foot touching, lightly loaded and sliding forward |
| Lateral drift and heading error | Leaving the line |
| Attitude | Pitch and roll after 2.5 s |
| Effort | Size and smoothness of e |

**Bonuses and penalties:**
- **+0.5 per clean alternating step:** at least 40 ms in the air, at least 3 mm clearance, lands at least 8 mm further forward, and
  alternates feet.
- **Return:** +5 if the Pi return completes, −10 if it doesn't.
- **Protective stop:** the parent's −10, plus the return-failure penalty in Pi episodes.

**Why an early stop can't pay:** each walking tick's V8 term lies in [0, 1], so stopping can only forfeit reward. On the parent's own
episodes, the worst continuation from any tick is −11.3, while stopping pays −20 (preflight check 7).

## Scoring and selection (frozen before training)

**Per-episode metrics (simulation truth):**
- forward torso travel along the start heading;
- planted-foot slide and slide rate;
- clean alternating steps, swing clearance, shuffled swings, toe-drag share;
- lateral drift, heading error, startup pitch and roll (0–1.5 s);
- protective stops;
- walking completion and return success, reported separately.

`walk_score` punishes standing still (about −0.5), sliding both feet (about 0 or below), and lunging then falling (about 0 or below).
Every attempted episode counts. A start that can't hold the crouch is redrawn, as the Pi's static check would refuse it.

**During training:** every 250k steps, on 24 V8_DEV episodes in each of four conditions, the checkpoint and the parent are compared.
The checkpoint can't stop more often (+0.08 in any condition), regress on normal grip (−0.05), regress on the native profile (−0.08),
or finish the return less often (−0.08) than the parent. `best_safe.json` is the safe checkpoint with the best low-grip score.

**Held-out choice** (`results/selection_rule_frozen.json`, applied by `v8/v8_final.py`): 96 V8_FINAL episodes per condition, with the
parent and each branch's best_safe on identical episodes. Conditions: grips A, B and N (μ ~ U(0.5, 1.2) per seed) on the Pi profile,
plus native at N. A branch is eligible only if all of these hold:
1. Pooled low-grip walk_score gain with a 95 % CI above 0.
2. Low-grip travel change ≥ 0 and slide-rate change ≤ 0.
3. Normal grip: walk_score change ≥ −0.03 and walk_ok change ≥ −0.03.
4. Stop rate up by no more than 0.03 in every condition.
5. Return success down by no more than 0.03 in every Pi condition.
6. Native: walk_score change ≥ −0.05 and stop rate up by no more than 0.03.

The winner is the eligible branch with the largest low-grip gain. If no branch is eligible, V06-A2 is retained.

## Launch (you run this)

```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
nohup caffeinate -i -m -s bash experiments/walk_v8/run_v8.sh >> experiments/walk_v8/runs/v8_sequence.log 2>&1 &
```

**The sequence:**
1. A quick preflight (checks 1–7).
2. V8-A, V8-B and V8-C, at 8.75M steps each.
3. The held-out final with matched parent/A/B/C videos on the slippery (A) and normal (N) surfaces.
4. An integrity check.

**Resuming:** after an interruption, rerun the same command. Finished branches are skipped and an unfinished branch continues from
its latest checkpoint (`RESUME_TEST.md`).

**Budget:** measured at 1,434 steps/s training, about 20 s per monitor evaluation, and about 1 min for the final. That gives about
1.7–2.0 h per branch, about 6–7 h in total.

**Progress:**
```bash
.venv/bin/python experiments/walk_v8/v8/v8_progress.py
grep -h "^\[V8" experiments/walk_v8/runs/v8_sequence.log experiments/walk_v8/runs/v8_*.log | tail -20
pkill -f walk_v8/run_v8.sh; pkill -f walk_v8/v8/v8_train.py       # pause (resume with the launch command)
```

## Physical evidence (`results/physical/physical_v06a2.md`)

Three V06-A2 floor runs on 2026-11-29 (`~/Desktop/BlueBot_walk_trials_20261129_235239.tar.gz`), all walking all 250 ticks at
1.806 kg with both covers:

| Run | Surface | Return to crouch |
|---|---|---|
| 23:46:19 | **Sticky mat** (IMG_4118), matched by your description | Tripped 0.65 s into the return at 17.1° tilt; roll reached +12.5° |
| 23:39:48 | Not recorded | Completed |
| 23:40:47 | Not recorded | Completed |

- **Parquet:** no log after 23:46 is on this Mac, and IMG_4118 and IMG_4120 aren't here either, so the parquet run can't be located
  yet.
- **Distances:** commanded distance is 94 mm in every run (the command integral, not motion). Video-measured travel needs the videos.
  Simulator ground truth is reported separately.
- **Start tilt:** two runs started at 8.7–9.4° static tilt (the static limit is 10°), so the 15° floor limit leaves about 6° of
  margin on those starts.

## Files

| File | Purpose |
|---|---|
| `v8/common.py` | paths, parent and Pi hashes, 1.806 kg mass, seeds |
| `v8/env_v8.py` | V8 environment: composite plus e, friction treatments, profiles, objective, episode metrics |
| `v8/pi_return.py` | the Pi's return-to-crouch sequence in simulation |
| `v8/probe.py` | friction inspection and probe → `results/friction_frozen.*` |
| `v8/v8_eval.py` | matched evaluation, walk_score, paired CIs |
| `v8/v8_train.py` | one branch: build, monitor, best_safe, resume |
| `v8/v8_preflight.py` | the checks above → `results/preflight/` |
| `v8/v8_final.py` | held-out comparison, frozen rule, videos → `runs/final/` |
| `v8/v8_video.py` | matched videos (side views, floor ruler, travel, slide, 8 joints, 0.25× first steps and return) |
| `v8/v8_progress.py` | progress |
| `v8/physical.py` | physical trial-record summary |
| `v8/integrity.py` | protected-file snapshot and verify |
| `run_v8.sh` | resumable overnight sequence |
