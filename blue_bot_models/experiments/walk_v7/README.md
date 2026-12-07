# BlueBot Walk V7: V06-B3-A retrained for the assembled robot's mass (simulation only)

**Status (2026-11-29): prepared, NOT trained.** The preflight passed (8/8) and the baseline is done. You launch training. Nothing is deployed, and powered robot tests are a separate step. The existing walkers, turning models, deploy packages and BOTH are unchanged: 1,122 protected files and BOTH's 10 match `integrity/protected_before.json`.

## What V7 is

```
a = clip( a_V05A + w(t)·d_A2 + (1 − w(t))·r_B3A + 0.5·e ,  −1, 1 )
```

- **The parent is frozen.** `a_V05A + w(t)·d_A2 + (1 − w(t))·r_B3A` is V06-B3-A 300K exactly: base V05-A 450K, startup correction V06-A2 400K, cruise residual B3-A 300K.
- **One new residual, `e`, is trained.**
  - It acts for the whole episode, startup included, so it can change the startup pitch. In V06-B3 only the cruise part after 2.5 s could change.
  - It starts as V06-B3-A's own learner network (same 147 inputs, same critic, same reward normaliser) with its output layer zeroed. Before training `e = 0`, and V7 is V06-B3-A, verified on identical inputs.
  - Its authority is ±0.5 action units (±7.2° of joint target). Applied exploration is 0.08 action units, the same as V06-B3.
- **Fixed for this first experiment:**
  - V06-B3-A's environment and reward, including the V06-A2 startup and hand-over costs;
  - the gait reference and the speed ramp (0.01 × v/0.05 m/s²; 60 % of episodes at exactly 0.070);
  - the servo and bus model, every randomization and every stop rule;
  - the PPO settings.
- **The only change is the mass model:** 1.755–1.855 kg with the measured parts placed, instead of V06's 1.66–1.76 kg.

## 1. Mass (`results/mass_report.md`)

- **Measured:** 1,665 g with no covers + front cover 74 g + back cover 67 g = **1,806 g**. LiDAR + camera + mount = 1,665 − 1,569 g (the 21 Nov weighing without them) = **96 g**.
- **MuJoCo as built:** 1,686 g, of which the torso (one lumped body) is 841.5 g and legs + feet are 844.5 g.
- **V06 trained on** a nominal 1,660–1,760 g. After per-body and torso randomization, its per-episode mass was 1,707 ± 45 g (p5 1,629, p95 1,782). Only **1.8 %** of its training episodes were at 1,806 g or more.
- **Difference:** 1,806 g is 95 g above V06's nominal centre, 46 g above its nominal maximum, and 99 g above its per-episode mean.
- **Distribution:**
  - Legs and feet keep their CAD masses; nothing measured justifies changing them. The 95 g goes to the torso: 961.5 g in both placements, 866.5 g at V06's centre.
  - The fore-aft CoM barely moves: +14.2 mm vs +14.6 mm forward. That is well inside V06's fore-aft CoM randomization (−4 to +25 mm, p5–p95).
  - The CoM rises **14 mm** (248 mm vs 234 mm), because the 96 g sits at the top of the torso.
- **V7 placements**, both at 1,806 g:
  - `v7_shell`: the CAD torso excludes the covers. The core is scaled to 724.5 g, then the 74 g cover goes on the front halves and the 67 g cover on the back halves of the two CAD shell boxes.
  - `v7_cad`: the CAD torso already includes the covers. It is scaled to 865.5 g.
  - In both, a 96 g LiDAR/camera block sits at the CAD LiDAR bracket.
- **Labelled assumptions:**
  1. LiDAR + camera + mount are one 70 × 70 × 40 mm block centred 20 mm above the bracket's top face. The camera's position is not in the CAD model; if it is on the torso front, the true CoM is a few mm further forward, which the randomization covers.
  2. The front/back cover split uses halves of the CAD shell boxes.
  3. For training masses other than 1,806 g, the difference goes to the torso core.

## 2–3. Baseline before training (`results/baseline/baseline.md`)

V7 equals V06 here. The setup:
- **Seeds:** V7_BASE, 48 seeds × 2 placements, robot start (servos hold home 1 s, gait phase 0).
- **Pairing:** every walker and mass runs on identical episodes.
- **Profiles:** native = 0 → 0.070 m/s at 0.014 m/s², 10 s; Pi = 0 → 0.025 m/s at 0.010 m/s², 5 s. They are reported separately.

| | V06 @ 1.806, native | V06 @ 1.711, native | V06 @ 1.806, Pi | V06 @ 1.711, Pi | Goal V2 @ 1.806, Pi |
|---|---|---|---|---|---|
| good forward walking | 82 % | 86 % | 85 % | 90 % | 78 % |
| walk score | 0.62 | 0.71 | 0.71 | 0.80 | 0.49 |
| simulator stops | 14 % | 11 % | 8 % | 6 % | 19 % |
| Pi-limit trips | 0 % | 2 % | 0 % | 0 % | 7 % |
| pitch, first two steps | +3.0 / −3.2° | +3.2 / −3.2° | +3.0 / −3.2° | +3.1 / −3.2° | +3.7 / −4.1° |
| swing clearance | 7.5 mm | 8.2 mm | 7.3 mm | 8.2 mm | 8.0 mm |
| shuffled swings / toe-drag share | 13 % / 12 % | 11 % / 9 % | 17 % / 9 % | 11 % / 8 % | 15 % / 10 % |
| travel / commanded | 1.07 | 1.11 | 1.60 | 1.67 | 1.44 |

**The extra 95 g makes V06 measurably worse on the same episodes, without changing its pitch.**
- Walk score −0.085 [−0.140, −0.031] native and −0.095 [−0.163, −0.027] Pi.
- Clearance −0.7 to −0.8 mm, more shuffling and drag, and 2–4 % less travel.
- Stops +2 points, with a 95 % interval that includes 0.

**Physical anchor (same IMU signal):**
- **Robot:** Goal V2's floor log of 27 Nov at 17:57:45 shows **+13.3° at 0.92 s** and then −5.4° at 1.90 s.
- **Simulation:** simulated Goal V2 at 1.806 kg shows +8.1° (p10–p90: 5.0–11.2°) at 0.57 s and no comparable backward rebound.
- **So:** the simulator under-predicts the real startup lunge, and predicts it too early.

Every physical recording is Goal V2 (`results/physical_recordings.json`): Robot_first_walk.MOV spans that log. No V06 run exists on hardware.

## Training (you launch it)

```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
nohup caffeinate -i -m -s bash experiments/walk_v7/run_v7.sh > experiments/walk_v7/runs/v7_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
```

The sequence:
1. Preflight again; training does not start if it fails.
2. `v7_train.py` with a budget of 1.5M steps.
3. `v7_post.py`: V06 vs V7 on V7_BASE (the baseline's episodes) and on the reserved V7_FINAL seeds, plus matched videos.
4. An integrity check.

Expect roughly 1.5–2 h; V06-B3-A trained 500k steps in 0.53 h on the same setup.

**Monitor:**
```bash
grep -h "\[V7" $(ls -t experiments/walk_v7/runs/v7_sequence_*.log | head -1) | tail -20     # one line per 50k checkpoint, with V06 in brackets
cat experiments/walk_v7/runs/v7_A/best_safe.json
tail -3 experiments/walk_v7/runs/v7_A/ppo_health.csv                                        # approx-KL, explained variance
pkill -f walk_v7/v7/v7_train.py                                                             # stop early (checkpoints are kept)
```

**Monitor rules** (`v7_train.py` docstring). Every 50k steps the checkpoint and V06 run on the same 64 V7_DEV episodes per profile at 1.806 kg.
- **SAFE:** stops and Pi-limit trips are no more than V06 + 0.05, the first-two-step pitch peaks are no more than 1° worse, and travel is at least 0.85 × V06's.
- **Stop now** if stops or trips exceed V06 + 0.15.
- **Stop** after two non-SAFE checkpoints in a row, on a plateau (after 500k steps, no gain above 0.01 for 300k steps), or on PPO instability.

## Files

| file | what it does |
|---|---|
| `v7/common.py` | paths; the 1.806 kg placements; the local V06A_PASSED copy; the Juan-cycle stub |
| `v7/env_v7.py` | the V7 environment |
| `v7/v7_eval.py` | metrics and matched evaluation |
| `v7/mass_report.py` | item 1 |
| `v7/v7_baseline.py` | items 2–3 before training |
| `v7/v7_video.py` | item 4: side + front views, 8 joints target vs measured, pitch, clearance and distance on one clock; 1× and 0.25× first two steps; CSV traces |
| `v7/v7_preflight.py` | the preflight |
| `v7/v7_train.py` | training |
| `v7/v7_post.py` | the post-training comparison |
| `v7/integrity.py` | protected-file snapshot and verify |

**Results:**
- `results/mass_report.*`, `results/baseline/*`, `results/preflight/preflight.json`.
- `results/video/pi_v06_goalv2/`: V06 vs Goal V2 on the Pi profile, with the real Goal V2 IMU pitch overlaid.
- `results/video/native_v06/`.

## Notes found while preparing

- **Missing Juan reference file.** `juan_imitation/out/juan_cycle.json` is not in this package or in `~/Downloads/blue_bot_rl_mac`, and V06's environment chain reads it at construction. A stub is used. The preflight shows two different stubs give bit-identical episodes, because V04Env replaces that reference with Goal V2's.
- **Small history effect in V06's environment.** It computes mass-dependent solver constants and the weight-based contact thresholds before each episode's randomization, so they use the previous episode's armature and floor tilt (about 0.1 %). Training keeps this exactly as V06 had it. Evaluation restores nominal physics before each episode, so matched comparisons don't depend on what a worker ran before (preflight check 5).
- **Sim travel exceeds the command at low speed.** In simulation, both walkers travel 1.4–1.7× the commanded distance at 0.025 m/s. The physical logs have no position measurement to compare against yet.
