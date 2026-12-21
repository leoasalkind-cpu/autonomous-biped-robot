# V125 → V126 reviews (12-17 night → 12-18)

Simulation only. Nothing is sent to the Pi.

## 22:16 launch

**User (about 22:00, going to sleep):** from V124c 16000k, train two models for 10 h:
1. one that naturally reaches 60 cm/s, with real running and not just long steps;
2. one identical but falling far less (about 1 in 1000 walks).

Check after 1 h, then every 3 h for reward improvements. Then pick the best (reliability first, real speed at least 30 cm/s) and train 4 friction models from it (1, 1.5, 2, 2.5) for 8 h.

### What I found before launching

**The screenshot is correct.** V124c 16000k is as fast as the final checkpoint and completes more runs:
- 16000k: 64/96 full runs, 4.72 m in 12 s, end speed 0.45 m/s;
- final 27756k: 55/96 full runs, 4.76 m in 12 s, end speed 0.45 m/s.

**16000k does not run; it takes long steps.** Both feet are off the ground 1.3–1.5 % of the time. The run teachers (0.42–0.58 m/s) have flight phases worth about 10–20 % of the cycle.

**Why 16000k fails** (96 starts; 32 fail):
- 22 are "broke" terminations:
  - 13 are loaded joint overspeed (a leg is pushed backwards faster than its servo moves, i.e. the leg gives way);
  - 8 are landing impacts above 3 body weights;
  - 1 is both.
- 10 are Pi tilt stops (more than 30°).
- 14 of the 32 fail in the first 2 s.

I measured joint speed as a warning signal. Completed runs already reach 1.5–2.5 × the no-load speed, so it does not separate good runs from bad ones and I did not use it as a cost.

The filtered landing impact is 2.1–2.9 body weights in completed runs (p99 2.2).

**Friction** (the user's question):
- **Current training:** V124 draws floor friction (sliding mu) uniformly between 0.5 and 1.2 every episode, with condim 3 and no torsion. That is not 0.5–3.5.
- **The earlier friction model:** `v50_8_friction_steangth`, trained 12-12 on friction-study level 8 = mu 2.09 (condim 4, torsion 0.049). After the rug tests it became the parent of V60, which led to V60.2 and V63.1.
- **The friction-study scale:** mu = 0.45 + 0.205 × level.
- **How I read "friction 1, 1.5, 2, 2.5":** as mu values. Mu 2.0 ≈ v50_8, and 3.5 would be beyond the study's maximum of 2.5.
  - As study levels they would be mu 0.66–0.96, all inside V124's existing 0.5–1.2 range.
  - The friction-study contact applies: condim 4, torsion 0.005 + 0.0055 × (mu − 0.45) / 0.205.

### Runs

Both start from v124c_16000k with its policy, VecNormalize and log_std. Each uses 5 envs; the rollout is 1843 per env, so each update still sees 9216 steps.

| Run | Top speed | Changes from V124c (`runs/<run>/reward_cfg.json`) |
|---|---|---|
| `v125_stable` | 0.53, fixed (curriculum off) | `k_fall` 30 (one-off cost when an episode ends early), `k_imp` 1.0 × (impact − 2.4 bw)+², weak right hip in 65 % of episodes (was 50 %). Speed terms and everything else unchanged. |
| `v125_run60` | 0.60, fixed | `k_speed_top` 0.08 → 0.15, `k_flight` 0.15 per tick when the reference expects flight (plan ≥ 0.42 m/s) and both feet are off the ground, `k_fall` 10, `k_imp` 0.5. Self pace, so the speed rises as fast as the robot actually goes. The 0.58 m/s run teacher is the top reference. |

**Code:**
- `imit125.py`: V124's environment plus the optional terms and the fixed-friction option. With all terms off, the evaluation matches V124's exactly on 20 starts.
- `train_v125.py`: adds `--v-top-set`, `--v-top-cap` and `--n-steps`.
- `eval_v125.py`: adds `--mu`, plus stop reasons, impacts and airborne share.
- `orchestrate_v125.py`: the stage-2 driver; a dry run passed.

**Processes:**
- PIDs: trainers 59741 (stable) and 59742 (run60); caffeinate 59743 (19 h); orchestrator 60183, which has its own caffeinate.
- Deadline: 08:16.

### After 08:16 (automatic: `orchestrate_v125.py`)

**Selection:**
- **Candidates:** every V125 checkpoint plus the parent.
- **Pass 1:** 96 healthy and 48 weak-servo starts each.
- **Pass 2:** the best 6, at 400 healthy, 200 weak, and 96 at mu 2.0.
- **Score:** 0.6 × healthy full share + 0.4 × weak full share. Only checkpoints whose median end speed is at least 0.40 m/s in simulation qualify (30 cm/s real, with a margin).
- **Manual override:** `results/stage1_pick_override.json`.

**V126:** four children of the pick:
- `v126_fric1`, `v126_fric1p5`, `v126_fric2`, `v126_fric2p5`, at mu 1.0, 1.5, 2.0 and 2.5 (±0.01).
- Each uses the pick's reward settings, with fall cost at least 30 and impact cost at least 1.0.
- 8 h, 2 envs each.

**Afterwards:**
- every V126 checkpoint at its own friction;
- the four finals at all four frictions;
- `results/stage2.done`.

**Reviews:** 23:23, 01:21, 04:19, 07:22, 08:47, 09:53, 12:51 and 15:49; wrap-up at 17:13.

### First log lines (22:19)

- **stable:** 200k steps; ramp completion 0.47 → 0.54; end speed 0.434; about 1100 steps/s.
- **run60:** 100k steps; completion 0.21 at the new top speed of 0.60 (it was about 0.49 at 0.53), as expected after the jump.

## 23:23 — 1-hour health check (no change)

**Processes:** all alive (trainers 59741 and 59742, orchestrator 60183 waiting). Both runs wrote 2000k and 4000k checkpoints. No NaN or inf in any log line. About 1100–1450 steps/s each, about 5.2 M steps per run so far (≈ 47 M by 08:16).

Training-log averages per 1 M steps (episode-weighted). "Completion" = share of ramp episodes reaching 12 s, with random friction 0.5–1.2 and the weak right hip in 65 % (stable) or 50 % (run60) of episodes.

| Run | Steps | Completion | Healthy / weak | End speed | Airborne | Broke / tilt per episode |
|---|---|---|---|---|---|---|
| V124c parent (14–18 M, its own log) | — | 0.518 | — | 0.435 | 0.014 | 0.25 / 0.23 |
| `v125_stable` | 0–1 M | 0.534 | 0.60 / 0.50 | 0.438 | 0.014 | 0.24 / 0.24 |
| `v125_stable` | 4–5 M | 0.501 | 0.58 / 0.46 | 0.430 | 0.014 | 0.27 / 0.25 |
| `v125_run60` | 0–1 M | 0.226 | 0.26 / 0.20 | 0.402 | 0.016 | 0.35 / 0.43 |
| `v125_run60` | 4–5 M | 0.437 | 0.49 / 0.38 | 0.408 | 0.015 | 0.34 / 0.25 |

**Reading:**
- **stable:** speed and gait held (end speed 0.43, landing impacts unchanged at 2.5 bw max), and completion is flat at the parent level. Training has more weak-servo episodes than the parent (65 % vs 50 %), so flat is a small gain, but there is no clear improvement yet. Too early to change the fall cost; to judge at 01:21.
- **run60:** completion is recovering steadily after the jump to 0.60 (0.23 → 0.44); tilt falls halved. But it is **not faster**: the self-pace schedule ends at 0.45 m/s and the robot at 0.41; airborne share unchanged (1.5 %). The flight bonus is tiny (0.06–0.12 per episode). `k_speed_top` pays 0.15 × v/v_top, so going from 0.45 to 0.60 adds only 0.04 per tick, which is too weak against the pose term.
- **Not broken** by either criterion (run60 completion did not collapse; stable end speed 0.43 > 0.40). No reward change.

**Plan for 01:21** (3-h review): if run60 completion has recovered to about 0.45–0.50 and the speed is still stuck at 0.45, push speed: raise `gov_lead` (0.06 → 0.10, so the reference leads the robot), `k_speed_top` 0.15 → 0.30 and `k_flight` 0.15 → 0.40. For stable, if completion is still flat, consider `k_fall` 30 → 60.

## 01:21 — 3-hour review #1 (reward changes in both runs)

**Processes:** both trainers alive at about 14.5 M steps, checkpoints 2000k–14000k, no NaN.

### Deterministic evaluation (`eval_v125.py`, self pace, same seeds as V124; `results/eval/r1_*`)

| Checkpoint | Healthy n=96 | Weak hip n=48 | Friction 2.0 n=48 | End speed (healthy) | Peak speed | Airborne | Score* |
|---|---|---|---|---|---|---|---|
| V124c 16000k (parent) | **64** (22 broke, 10 tilt) | 22 | **25** | 0.441 | 0.54 | 0.009 | 0.583 |
| stable 8000k | 52 | 18 | 22 | 0.446 | 0.57 | 0.012 | 0.475 |
| stable 14000k | 51 | 16 | 20 | 0.461 | 0.58 | 0.012 | 0.452 |
| run60 8000k | 49 | **32** | 19 | 0.428 | 0.54 | 0.012 | 0.573 |
| run60 14000k | 61 | 28 | 19 | 0.418 | 0.55 | 0.009 | **0.614** |

\*Score = the stage-1 selection score: 0.6 × healthy full share + 0.4 × weak full share. Pass 1 needs median end speed ≥ 0.40.

**Timed run to 0.60 m/s** (`r1_time060_48`, the reference is forced up to 0.60):
- run60 14000k: 20/48 full, end speed 0.449, airborne 1.1 %;
- parent: 1/48 full, end speed 0.358.

So run60 learned to survive a 0.60 reference, but it still doesn't go 0.60 and doesn't run.

**At friction 2.0** every model is faster (end speed 0.45–0.51) and tips over more (tilt is the main stop). This is the case the V126 friction runs address.

### Findings

**stable is going the wrong way.**
- **Reliability:** it is worse than the parent in all three tests. On the same 96 healthy seeds the parent completes and stable fails 23 times; the reverse happens 10 times.
- **Speed:** it got faster (end speed 0.441 → 0.461, peak 0.54 → 0.58). Falls after the first 2 s rose from 18 to 28.
- **Fall cost:** the cost of 30 did not prevent this. The run's own training log shows the same drift (completion 0.51 → 0.42 while end speed rose 0.435 → 0.46), and its action noise grew (log_std −2.95 → −2.84).
- **The parent's run did the same** from 16000k to 27756k (64 → 55 full runs).
- **Cause:** every speed term is one-sided, so going faster than the plan costs nothing. Meanwhile the self-pace plan always runs `gov_lead` = 0.06 m/s ahead of the robot's estimated speed. The base speed reward, 0.30 × exp(−(gap/0.08)²), pays 0.13 per tick less when the robot is 0.06 behind. Together these keep pulling the robot toward the 0.53 top speed. The top speed itself cannot be changed by hot reload (`v_top` is skipped), but the lead can.

**run60 is the most reliable so far, but not the fastest.**
- **Reliability:** 14000k matches the parent on healthy starts (61 vs 64, within noise) and beats it with the weak hip (28–32 vs 22). Its harder training (25 % timed ramps to 0.60) seems to make it more robust.
- **Speed:** it hasn't moved toward 0.60. Self-paced end speed is 0.418, and the plan's end speed actually fell from 0.45 to 0.415 during training.
- **Flight:** airborne share is ≈ 1 %, against the run reference's 10–20 %. The flight bonus fires only about 0.1 per episode.

### Changes (hot reload; applied at stable 15.0 M and run60 14.9 M steps)

| Run | Setting | Before | After | Reason |
|---|---|---|---|---|
| `v125_stable` | `gov_lead` | 0.06 | **0.03** | Halves the pull toward the 0.53 top speed: being 0.03 behind costs 0.04 per tick instead of 0.13. Goal: the parent's speed with fewer falls. Revert if end speed drops below 0.43. |
| `v125_run60` | `gov_lead` | 0.06 | **0.10** | The reference runs further ahead, so it reaches the run references (0.42–0.58) that have flight phases. |
| `v125_run60` | `k_flight` | 0.15 | **0.40** | Flight must pay more than the pose term costs while learning it. |
| `v125_run60` | `k_speed_top` | 0.15 | **0.25** | Stronger pull toward 0.60 itself. |

Old files: `runs/<run>/reward_cfg_before_review1.json`. run60 14000k, the current selection leader, is kept regardless. If the speed push costs reliability, selection still has it.

### Plumbing fix (because `reward_cfg.json` now changes during the run)

- **New `cfg_hist.py`:** `cfg_at(run, steps)` replays the training log's start settings plus each `cfg_reload` up to a checkpoint's step, so it returns the settings that checkpoint was actually trained with.
- **Orchestrator:** `orchestrate_v125.py` → `launch_v126` now uses `cfg_at(arm, pick steps)`, not the latest file. A run60 14000k pick would otherwise pass the new speed push to the friction models. It also writes `runs/<arm>/reward_cfg_at_<step>k.json`. Tested in TEST mode for a run60 14000k pick and a parent pick.
- **Restart:** the orchestrator was restarted with the patch. Old PID 60183 (verified) was stopped; it had done nothing yet (state empty). New PID 64157 has its own caffeinate.
- **Pi export:** the exporter reads `gov_lead` from the run's latest `reward_cfg.json`. The V126 / V125 export must use `cfg_hist.cfg_at` per checkpoint: lead 0.06 up to stable 14000k and run60 14000k, then 0.03 (stable) or 0.10 (run60).

**Next (04:19):**
- **stable:** completion back to or above the parent's and end speed ≥ 0.43?
- **run60:** airborne share and end speed rising without completion collapsing (back off if training completion < 0.25)?

## 04:19 — 3-hour review #2

**Processes:** both trainers alive at about 28.5 M steps, checkpoints to 28000k, no NaN. Orchestrator 64157 is waiting.

### Training logs since review 1 (2 M windows)

- **stable** (lead 0.03 from 15.0 M):
  - Completion recovered: 0.42 at 12–14 M → 0.49–0.52 at 20–28 M, back to the parent's training level.
  - Weak-hip completion: 0.39 → 0.47–0.51.
  - End speed: 0.455 → 0.425 in training. Action noise stopped growing (log_std −2.84 → −2.83).
- **run60** (lead 0.10, flight 0.40, top-speed 0.25 from 14.9 M):
  - End speed: 0.41 → 0.445; peak 0.45 → 0.50.
  - Airborne unchanged at 1.5 %; the flight bonus fires 0.3–0.4 per episode.
  - Completion: 0.49 → 0.43–0.47, with broke stops rising (0.31 → 0.36–0.38 per episode).

### Deterministic evaluation (same seeds; parent and review-1 rows are from `r1_*`; new rows in `r2_*`)

| Checkpoint | Healthy n=96 | Weak n=48 | Friction 2.0 n=48 | End speed | Score | Early (< 2 s) / late failures |
|---|---|---|---|---|---|---|
| V124c 16000k (parent) | 64 | 22 | 25 | 0.441 | 0.583 | 14 / 18 |
| stable 14000k (r1) | 51 | 16 | 20 | 0.461 | 0.452 | 17 / 28 |
| **stable 20000k** | 62 | 23 | **28** | 0.436 | 0.579 | 18 / 16 |
| stable 28000k | 56 | **28** | 20 | 0.444 | 0.583 | 24 / 16 |
| **run60 14000k** (r1) | 61 | 28 | 19 | 0.418 | **0.614** | 13 / 22 |
| run60 20000k | 60 | 25 | 22 | 0.437 | 0.583 | **8** / 28 |
| run60 28000k | 49 | 20 | 24 | 0.441 | 0.473 | 13 / 34 |

Timed to 0.60 m/s (`r2_time060_48`): run60 28000k completes 23/48 with end speed 0.473 (14000k: 20/48 at 0.449) and is airborne 1.2 %.

### Findings

**stable: the 01:21 change worked as intended but is not yet better than the parent.**
- **Speed:** back to the parent's (0.436–0.444 ≥ 0.43).
- **Reliability:** 20000k and 28000k score at the parent's level.
  - Falls after 2 s are down (16 vs 18 for the parent, 28 at 14000k).
  - Falls in the first 2 s have grown (18–24 vs 14). At 28000k, startup is 24 of its 40 failures (15 broke, 9 tilt).
- **Why startup matters:** every real walk starts from standing, yet only `p_ramp` = 70 % of training episodes start from standing. The other 30 % start mid-gait.

**run60: no running.**
- **Effect of the push:** 13 M steps gave +2–2.5 cm/s (self pace 0.418 → 0.441; timed 0.449 → 0.473) and no flight (airborne ≈ 1 % against the run references' 20 %: 2 × 0.05 s flight in a 0.45–0.5 s cycle). Reliability fell (61 → 49 of 96).
- **The estimator is not the limit.** A probe of the estimated speed against the true speed (8 runs, t ≥ 4 s, `est_probe.py <stems>`):
  - run60 28000k: the estimate reads 0.027 low, so the plan stays 0.073 ahead of the true speed. The parent's plan is 0.073 ahead too, so the plan really is pulling. The robot just doesn't follow beyond about 0.45 m/s.
  - The likely ceiling is the servos. The run references already use 4.33 rad/s peak joint speed, the measured real servo limit (family built at 4.3 rad/s). The simulated servos are 3.9–5.4 rad/s no-load (6.3 × 0.62–0.85) and slower under load, with a 40–95 ms bus delay, about as long as the 50 ms flight phase itself.

### Changes (hot reload)

| Run | Setting | Before | After | From step | Reason |
|---|---|---|---|---|---|
| `v125_stable` | `p_ramp` | 0.70 | **0.90** | 28.9 M | Startup is now the largest failure class (24 of 40 at 28000k), and every real walk starts from standing. More standing starts in training; RSI mid-gait starts drop from 30 % to 10 %. No speed term touched. |
| `v125_run60` | `k_flight` | 0.40 | **1.0** | 28.5 M | A last clear test of "can it really run": a flight tick now pays more than the whole pose term (0.40 × ≈ 0.77). It pays only when the reference expects flight at ≥ 0.42 m/s, so it rewards running hops, not hopping in place. |

Old files: `runs/<run>/reward_cfg_before_review2.json`. Selection still has every earlier checkpoint (the current leaders run60 14000k and 20000k and stable 20000k), so a failed push costs nothing.

**Next (07:22):**
- **run60:** airborne / flight share rising? If not, conclude that 0.60 with flight isn't reachable with these servos in simulation.
- **stable:** fewer early failures at the parent's speed?
- **Override:** decide whether the automatic pick needs a manual override before 08:16.

## 07:22 — 3-hour review #3 (last before the 08:16 selection)

**Processes:** both trainers alive (stable 44.3 M, run60 43.2 M steps, checkpoints to 44000k / 42000k), no NaN. Orchestrator 64157 alive and waiting.

### Training logs since review 2

- **stable** (p_ramp 0.90 from 28.9 M):
  - Completion rose: 0.50 → 0.54–0.58. Weak-hip completion: 0.48 → 0.50–0.54.
  - End speed in training: 0.40–0.43.
- **run60** (k_flight 1.0 from 28.5 M):
  - End speed: 0.44 → 0.477; peak 0.50 → 0.54.
  - Airborne: only 1.5 → 1.8 %. The flight bonus fires 0.7–1.1 per episode (it was 0.3), so it gets paid now and then for brief lift-offs, not for a running gait.
  - Completion is flat at about 0.44; broke stops are rising (0.36 → 0.41 per episode).

### Deterministic evaluation (`r3_*`; earlier rows from `r1_*`, `r2_*`)

| Checkpoint | Healthy n=96 | Weak n=48 | Friction 2.0 n=48 | End speed | Score |
|---|---|---|---|---|---|
| V124c 16000k (parent) | 64 | 22 | 25 | 0.441 | 0.583 |
| **stable 34000k** | **66** | **28** | **29** | 0.432 (weak 0.415) | **0.646** |
| stable 44000k | 59 | 25 | 23 | 0.444 | 0.577 |
| run60 14000k (r1) | 61 | 28 | 19 | 0.418 | 0.614 |
| run60 36000k | 56 | 24 | 26 | 0.451 | 0.550 |
| run60 42000k | 53 | 20 | 23 | 0.448 | 0.498 |

Timed to 0.60 m/s: run60 42000k ends at **0.518 m/s** (23 → 19 of 48 full), airborne 1.2 %, flight-hit 1.7 %. At 28000k it ended at 0.473; at 14000k, 0.449.

### Findings

**stable 34000k is the first checkpoint better than the parent on all three tests:**
- healthy 66 vs 64 (within noise);
- weak hip 28 vs 22;
- friction 2.0: 29 vs 25.

Its speed is 1 cm/s lower (0.432 vs 0.441). It is a candidate for the "falls less" model; 1 in 1000 is still far away (about 1 in 3 starts fail).

**run60 has the answer to the user's question.** With strong flight and speed rewards it gets faster by longer, quicker steps (forced to a 0.60 plan it now reaches 0.52), but it never runs: airborne stays at about 1 %, against 20 % in the running references. In this simulator, with the measured servo speed (about 4.3 rad/s peak) and 40–95 ms bus delay, the policy doesn't find a flight phase. Reliability also drops as it speeds up.

### Decisions

- **No reward change.** Under an hour (≈ 4 M steps) remains; stable is improving with the current settings, and another run60 change can't be judged before the end.
- **No override.** The selection rule fits:
  - it scores every checkpoint of both runs (pass 1 reproduces these numbers exactly: same seeds, deterministic);
  - it confirms the best 6 at n=400/200 plus friction 2.0;
  - it picks by reliability with an end-speed floor of 0.40 m/s in simulation.
- **About the speed floor:** with the conversion used before (V108: 25 cm/s real ≈ 33 cm/s sim, ratio about 0.75), 0.40 sim ≈ 30 cm/s real. That is the user's limit itself, not a margin above it as I wrote at launch. There is still no V124c floor speed to check the ratio. All leading candidates end at 0.42–0.45 (≈ 31–34 real), so the floor does not change the outcome. I left it rather than restart the orchestrator 50 minutes before it runs.
- **Note for V126 and the Pi export:** if stable 34000k (or any stable ≥ 16000k) is picked, V126 inherits `gov_lead` 0.03 and `p_ramp` 0.90 (`cfg_hist.cfg_at`). The Pi export must also use lead 0.03 for it.

## 08:47 — V125 finished, stage-1 selection, V126 started

**Timeline (`logs/orchestrator.log`):**
- **08:16:** both trainers stopped at their deadline. Finals: `v125_stable_48752k` and `v125_run60_47723k`.
- **08:17:** selection started.
- **08:36:** automatic pick made and V126 launched. No override was written.

### Selection

**Pass 1** (50 candidates = every checkpoint of both runs plus the parent; 96 healthy + 48 weak-hip standing starts, self pace). Best 12:

| Checkpoint | Score | Healthy /96 | Weak /48 | Median end speed |
|---|---|---|---|---|
| **v125_stable_34000k** | **0.646** | 66 | 28 | 0.444 |
| v125_run60_12000k | 0.640 | 65 | 28 | 0.407 |
| v125_run60_38000k | 0.635 | 63 | 29 | 0.444 |
| v125_run60_14000k | 0.615 | 61 | 28 | 0.427 |
| v125_run60_34000k | 0.613 | 62 | 27 | 0.443 |
| v125_run60_44000k | 0.604 | 58 | 29 | 0.425 |
| v125_stable_28000k | 0.583 | 56 | 28 | 0.456 |
| v125_run60_20000k | 0.583 | 60 | 25 | 0.441 |
| v124c_16000k (parent) | 0.583 | 64 | 22 | 0.447 |
| v125_stable_30000k | 0.581 | 57 | 27 | 0.447 |
| v125_stable_20000k | 0.579 | 62 | 23 | 0.450 |
| v125_stable_44000k | 0.577 | 59 | 25 | 0.463 |

**Score along each run (pass 1):**
- **stable:** 0.53 at 2 M → 0.44–0.47 at 8–16 M (the speed creep) → 0.50–0.58 after `gov_lead` 0.03 → the 0.65 peak at 34 M → 0.51–0.58 to the end (final 48752k 0.57).
- **run60:** 0.40 at 2 M (the jump to 0.60) → 0.64 at 12 M → 0.46–0.64 after the speed and flight push (38 M 0.64, final 47723k 0.52).

Checkpoint-to-checkpoint noise is large (±0.05 at n=96/48), so pass 2 decides.

**Pass 2** (best 6 + parent; 400 healthy, 200 weak, 96 at friction 2.0; `results/stage1_selection.md`):

| Checkpoint | Score | Healthy /400 | Weak /200 | Friction 2.0 /96 | End speed | Distance 12 s | Drift cm/m | Airborne |
|---|---|---|---|---|---|---|---|---|
| **v125_stable_34000k (pick)** | **0.627** | **274 (68.5 %)** | 108 (54 %) | **54** | 0.431 | 4.53 m | 3.2 | 0.9 % |
| v125_run60_34000k | 0.623 | 274 | 106 | 44 | 0.431 | 4.64 m | 3.2 | 1.1 % |
| v125_run60_38000k | 0.622 | 264 | 113 | 53 | 0.443 | 4.72 m | 3.7 | 1.0 % |
| v125_run60_12000k | 0.617 | 267 | 108 | 44 | 0.412 | 4.36 m | 2.8 | 0.8 % |
| v125_run60_44000k | 0.592 | 252 | 107 | 53 | 0.426 | 4.63 m | 3.5 | 0.9 % |
| v125_run60_14000k | 0.568 | 236 | 107 | 38 | 0.424 | 4.48 m | 2.8 | 0.8 % |
| v124c_16000k (parent) | 0.543 | 237 (59 %) | 94 (47 %) | 51 | 0.445 | 4.69 m | 3.2 | 1.0 % |

### Pick: `v125_stable_34000k`, and why

- **Most reliable at n=400:**
  - healthy 68.5 % full runs vs the parent's 59 % (+9 points; z ≈ 2.7, so not chance);
  - weak hip 54 % vs 47 %;
  - friction 2.0: 54/96 vs 51/96, and clearly ahead of the run60 checkpoints there (38–53).
- **Speed:** a median end speed of 0.431 m/s in sim, about 1.4 cm/s slower than the parent and above the 0.40 floor (≈ 32 cm/s real at the earlier 0.75 ratio, unverified for V124c).
- **The runner-up** `v125_run60_34000k` is effectively tied (same healthy count, 2 fewer weak) but worse at friction 2.0. Run60's later checkpoints carry the speed and flight push. The pick is the "stable" arm's model, as the user asked.
- **Honest limit:** 68.5 % full 12-s runs from standing still means about 1 start in 3 fails in simulation. The goal of 1 in 1000 is still far. About half of the failures are leg give-way or hard landings (broke 76), the rest tilt (50).

### V126 (started 08:36, deadline 16:36)

| Run | PID | Friction | Settings |
|---|---|---|---|
| v126_fric1 | 73059 | mu 1.0 (± 0.01), condim 4, torsion 0.0198 | the pick's settings at 34000k via `cfg_hist.cfg_at`: `gov_lead` 0.03, `p_ramp` 0.90, k_fall 30, k_imp 1.0 above 2.4 bw, p_weak_r 0.65, k_speed_top 0.08, top 0.53 fixed |
| v126_fric1p5 | 73060 | mu 1.5 | same |
| v126_fric2 | 73061 | mu 2.0 | same |
| v126_fric2p5 | 73062 | mu 2.5 (torsion 0.060) | same |

- **Resources:** 2 envs each, about 660–710 steps/s each (≈ 20 M steps in 8 h); caffeinate 73064 (9.5 h).
- **First lines (400k):**

| Run | Completion | End speed | Main stops |
|---|---|---|---|
| v126_fric1 | 0.66 | 0.41 | — |
| v126_fric1p5 | 0.71 | 0.45 | — |
| v126_fric2 | 0.53 | 0.43 | mostly tilt |
| v126_fric2p5 | 0.23 | 0.36 | tilt 258 of 314 stops (high grip tips it over; it has to learn this) |

**To do at the wrap-up (standing rule "test every model"):**
- **Pi bundles and commands for:**
  - V125 finals: `v125_stable_48752k` (lead 0.03) and `v125_run60_47723k` (lead 0.10);
  - the pick `v125_stable_34000k` (lead 0.03);
  - the four V126 finals (lead 0.03).
- **Lead per checkpoint:** each bundle takes `gov_lead` from `cfg_hist.cfg_at`, not from the run's latest `reward_cfg.json`.
- **Plus:** videos in the usual format, the 4 × 4 friction cross-evaluation (orchestrator stage 2), REPORT_V126.md and the Desktop folder.

## 12-18 09:53 — V126 1-hour check (no changes)

- **Processes:** all four trainers alive (PIDs 73059–73062, 1 h 17 min), orchestrator 64157 waiting, caffeinate 73064 / 64158 / 59743 alive.
- **Friction in the log:** start cfg `fric_mu` 1.0 / 1.5 / 2.0 / 2.5, `fric_condim` 4, torsion from `torsion_for_mu` (cfg None); per-line measured `fric_mu` matches each arm within ± 0.001.
- **Inherited settings verified:** `gov_lead` 0.03, `p_ramp` 0.90, k_fall 30 in every arm.
- **Checkpoints:** `*_2000k` written in all four; the next at 4000k.
- **Speed:** 630–705 steps/s per arm (≈ 19–20 M steps by 16:36).

Training lines are from the stochastic policy and windows of about 220–260 episodes, so they are noisy (± 0.05). Values are averages of the last three 100k lines.

| Run | Steps | Completion (ramp) | Healthy / weak | End speed (sim) | Airborne | Stops in last window |
|---|---|---|---|---|---|---|
| parent `v125_stable` 33–35 M (mu 0.5–1.2, mean of its 33–35 M lines) | — | 0.57 | 0.62 / 0.55 | 0.406 | — | broke ≈ tilt |
| v126_fric1 | 3.2 M | 0.62 | 0.61 / 0.63 | 0.443 | 0.010 | broke 50, tilt 33 |
| v126_fric1p5 | 3.1 M | 0.69 | 0.73 / 0.68 | 0.474 | 0.002 | tilt 49, broke 22 |
| v126_fric2 | 3.0 M | 0.57 | 0.61 / 0.55 | 0.472 | 0.002 | tilt 65, broke 34 |
| v126_fric2p5 | 2.9 M | 0.53 | 0.56 / 0.51 | 0.354 | 0.001 | tilt 88, broke 38 |

- **fric2p5** recovered from 0.21 to about 0.55 completion (tilt stops 287 → 88 per window), but its end speed is about 0.35 m/s, below the 0.40 sim floor (the schedule follows the robot; it slowed down to stay up). Watch at 12:51.
- **fric1** peaked at 0.70–0.71 around 1.6 M; it is now 0.59–0.67 while its end speed crept from 0.41 to 0.45 and broke stops rose (28 → 50–60). This is within noise so far; if it keeps falling at 12:51, consider a smaller `gov_lead` or a slightly larger k_fall (hot reload only).
- **fric1p5** is the best so far (0.67–0.80, end 0.46–0.47).
- **fric2** improved from 0.52 to about 0.60, end about 0.47.
- **Nothing broken, so no hot reload.** Next review 12:51 (evaluate the 4000k–8000k checkpoints at each arm's own mu).

## 12-18 12:51 — V126 review (3 h): one change, friction 1.0 only

All four trainers alive (PIDs 73059–73062, 4 h 15 min); checkpoints to 10000k (fric2p5 to 8000k).

**Evaluation** (`eval_v125.py --pace self`, same seeds, each arm's newest checkpoint vs the parent `v125_stable_34000k` at that arm's own friction; `results/eval/r4_<arm>_h96|w48.json`):

| Friction | Checkpoint | Healthy full (of 96) | Weak full (of 48) | Falls in first 2 s (healthy) | Stops broke / tilt | End speed med (sim) | Drift med |
|---|---|---|---|---|---|---|---|
| 1.0 | parent | 64 | 28 | 20 | 15 / 17 | 0.453 | 3.1 cm/m |
| 1.0 | `v126_fric1_10000k` | 62 | 29 | 13 | **32** / 2 | **0.495** | 3.5 cm/m |
| 1.5 | parent | 66 | 29 | 22 | 4 / 26 | 0.482 | 2.8 cm/m |
| 1.5 | `v126_fric1p5_10000k` | **75** | 30 | 7 | 9 / 12 | 0.510 | 3.5 cm/m |
| 2.0 | parent | 54 | 26 | 30 | 12 / 30 | 0.466 | 2.8 cm/m |
| 2.0 | `v126_fric2_10000k` | **78** | **40** | 4 | 7 / 11 | 0.488 | 3.5 cm/m |
| 2.5 | parent | 15 | 8 | 61 | 10 / 71 | 0.387 | 6.1 cm/m |
| 2.5 | `v126_fric2p5_8000k` | **78** | **41** | 2 | 3 / 15 | **0.395** | 6.0 cm/m |

("broke" = the base environment's fall termination (body collapse); "tilt" = the Pi floor-tilt rule.)

**Can the rewards be improved?**

- **Falls, friction 1.0: yes, change made.** `v126_fric1` gained nothing over the parent at its own friction (62 vs 64 healthy, 29 vs 28 weak). It got faster (end 0.495 vs 0.453 m/s) and its collapse stops doubled (32 vs 15). Its training lines show the same: completion peaked at 0.72 at 8 M, then fell to 0.66 while the end speed crept from 0.44 to 0.47 and collapses rose. The one term that keeps paying for speed above the plan is `k_speed_top` × v / v_top (the other speed terms are capped at the plan, and `gov_lead` 0.03 keeps the plan just ahead of the robot). **`k_speed_top` 0.08 → 0.04, from about 10.8 M** (backup `runs/v126_fric1/reward_cfg_before_review4.json`). Speed margin: 0.495 is 9.5 cm/s above the 0.40 floor. The other arms keep 0.08: they also got 2–3 cm/s faster but gained reliability.
- **Falls, friction 1.5 / 2.0 / 2.5: no change.** All three beat the parent clearly at their own friction (+9, +24 and +63 healthy full runs; startup falls 22 → 7, 30 → 4, 61 → 2). Changing a run that is improving risks the gain.
- **Speed ≥ 0.40 sim, friction 2.5: no change yet.** `v126_fric2p5_8000k` ends at a median 0.395 (healthy) / 0.384 (weak), just under the floor. Its training end speed is rising on its own: per-million averages 0.345 (5–6 M) → 0.349 → 0.359 → 0.385 → 0.401 (9–9.6 M); the latest line (9.7 M) 0.419, with completion still 0.69–0.78. Pushing speed now would trade away the reliability it just learned. If it is still under 0.40 at 15:49, the stage-2 evaluation picks the checkpoint, and the report flags it.
- **Drift: no change.** The drift at friction 2.5 (median 25.7 cm at 4.2 m, 6.0 cm/m) is not a one-sided crab: the mean lateral end position is +1.0 cm and the nose ends straight (median 2.5°). The parent has the same spread at friction 2.5 (6.1 cm/m), so it comes from the high-grip floor (foot-placement scatter), not from training. The other arms are at 3.5 cm/m per metre walked (they walk farther: 5.1–5.4 m vs the parent's 4.8–4.9 m). The lateral-distance cost saturates at 20 cm (`y_cap` 16 × `y_sc` 0.05); raising the cap would add a cost that grows through the whole episode once the robot is off line, and could cost reliability. Real drift is dominated by the weak right hip; the Pi heading trim remains the tool for it.

Next: 15:49 review (fric1 effect of `k_speed_top` 0.04; fric2p5 speed), 16:36 training ends, stage-2 evaluation, 17:13 wrap-up.

## 12-18 15:49 — V126 review #2: no reward change; evaluation lead corrected; wrap-up tools ready

All four trainers alive (PIDs 73059–73062, 7 h 13 min; deadline 16:36), orchestrator 64157 waiting. Newest checkpoints: fric1 18000k, fric1p5 / fric2 / fric2p5 16000k. fric1's `k_speed_top` 0.04 reload confirmed in its log (`cfg_reload` at 10.8 M).

### Found: every evaluation so far ran the speed plan at lead 0.06, not the trained lead

`eval_v125.py` built the environment from the `imit124` defaults and never set the governor, so the plan ran **0.06 m/s ahead** of the robot's own speed estimate (the V124c default). But `v125_stable` trained at **0.03** from 15.0 M, `v125_run60` at **0.10** from 14.9 M, and all of V126 at **0.03**. The Pi export uses the trained lead (`cfg_hist`). So the stage-1 selection and the 01:21–12:51 reviews measured each checkpoint with a plan 3 cm/s more eager than the one it trained with (and that the Pi will run). The servo settings (speed scale, bus delay) were the same as training; only the governor differed.

- **Fix (before stage 2):** `eval_v125.py --gov own` (now the default) runs each checkpoint with the governor settings it was trained with (`trained_gov()`: `cfg_hist.cfg_at` for runs logged here, else the run's `reward_cfg.json`, else the `imit124` default — V124c trained at the default 0.06). `--gov default` reproduces the old behaviour; the lead used is stored per checkpoint. Backup: `results/eval_v125_before_gov_own_1551.py`. The orchestrator's stage 2 (a fresh subprocess per evaluation) uses the fixed file, so **the stage-2 results are at the trained lead**. Older result files are unchanged (their tags say which lead).
- **Effect** (same seeds; `r5_*` at 0.06 vs `r5g_*` at the trained lead; healthy of 96 / weak of 48, median end speed):

| Friction | Checkpoint | At 0.06 | At trained lead (0.03) |
|---|---|---|---|
| 1.0 | parent `v125_stable_34000k` | 64 / 28, 0.453 | 64 / 28, **0.401** |
| 1.0 | `v126_fric1_10000k` | 62 / 29, 0.495 | 67 / 29, 0.480 |
| 1.0 | `v126_fric1_18000k` | 62 / 32, 0.491 | 64 / 32, 0.460 |
| 1.5 | parent | 66 / 29, 0.482 | 61 / 31, 0.439 |
| 1.5 | `v126_fric1p5_10000k` | 75 / 30, 0.510 | 74 / 34, 0.496 |
| 1.5 | `v126_fric1p5_16000k` | 72 / 36, 0.530 | **77 / 36**, 0.512 |
| 2.0 | parent | 54 / 26, 0.466 | 53 / 22, 0.413 |
| 2.0 | `v126_fric2_10000k` | 78 / 40, 0.488 | 75 / 36, 0.478 |
| 2.0 | `v126_fric2_16000k` | 77 / 38, 0.504 | **79 / 39**, 0.497 |
| 2.5 | parent | 15 / 8, 0.387 | 22 / 13, 0.358 |
| 2.5 | `v126_fric2p5_8000k` | 78 / 41, 0.395 | **83 / 41, 0.352** |
| 2.5 | `v126_fric2p5_16000k` | 62 / 31, 0.482 | 68 / 33, 0.465 |

Reliability moves within noise (± 5 of 96); **speed drops 1–5 cm/s at the trained lead, most for the parent** (0.40–0.44 at mu 1.0–2.0 instead of 0.45–0.48). The V126 children stay above the 0.40 floor except fric2p5's early checkpoints. A recheck of stage 1 at the trained leads (pick / run60_34000k / V124c at n 400 + 200, both V125 finals at n 96 + 48) is running: `results/eval/s1g_*`.

### Can the rewards be improved? No change (47 min of training left)

- **fric1 (`k_speed_top` 0.04 since 10.8 M):** at the trained lead its end speed fell from 0.480 (10000k) to 0.460 (18000k) with reliability unchanged within noise (67 → 64 healthy, 29 → 32 weak). The cut slowed the creep but bought no reliability; nothing further to change in the time left.
- **fric1p5 / fric2:** the newest checkpoints are their best so far (77 / 36 and 79 / 39 vs the parent's 61 / 31 and 53 / 22). No change.
- **fric2p5:** a real trade-off between its checkpoints. 8000k is the most reliable (83 / 41) but too slow (0.35 m/s, under the 0.40 floor); 16000k is above the floor (0.465) but less reliable (68 / 33). The speed came from its own training, not from a reward change (`k_speed_top` 0.08 in all arms except fric1). With ~1.5 M steps left, a reward change cannot be evaluated before the end; the stage-2 evaluation of all its checkpoints at the trained lead decides which one passes the floor with the best reliability (likely 10000k–14000k). Both ends get bundles.
- **Drift:** fric2 16000k and fric2p5 16000k drift more than earlier checkpoints (4.4 and 6.9 cm/m vs 3.7 and 4.2); speed-linked again. Reported, not changed.

### Wrap-up tools (ready, tested; nothing sent to the Pi)

- **`video_v126.py`:** `video_v124.py` on `imit125`, `--model STEM PACE MU LABEL ROLE` (MU = fixed friction or `rand`), trained governor lead per column. Smoke test passed (pick at mu 2.0: 5.0 m in 12 s, lead 0.03; test video removed).
- **`pi_v126/export_v126.py`:** `export_v124.py` on `imit125`; `run_family.json` takes the run settings from `cfg_hist.cfg_at(run, checkpoint steps)` (so `gov_lead` is the trained one) and records the trained friction and reward weights in `source`. The Pi code is unchanged: the V124 launcher `ppo_run_v124.py` with `family_ref.py` / `speed_gov.py` reads `gov_lead` from `run_family.json`.
- **`pi_v126/test_v126_vs_sim.py`:** the V124 parity test on `imit125` with the walker's own governor settings, plus a check that `run_family.json`'s speed plan equals the trained one. **`v125_stable_34000k`: 7/7 PASS** (observation 2.7e-15, action vs SB3 3.2e-7, plan / period / speed estimate exact, both paces; knees 85°).
- **`pi_v126/build_package_v126.py` + `install_v126.sh`:** add-only. The V124 launcher and modules are added if missing, left alone if identical, refused if different; the walkers must be new. **Installer dry run** (fake HOME = `experiments/heading_trim_20261210/work` + the 12-17 Pi snapshot): fresh tree → added + `SELF-TEST PASS`; second install → refused; tree with V124 already installed → "already installed (identical)" + `SELF-TEST PASS`. Test builds go to the scratchpad (`V126_PKG_DIR`); nothing is on the Desktop yet.
- **`wrapup_v126.py`:** after `results/stage2.done`: per-arm best by the stage-1 rule at the trained lead + finals + the cross-friction table → `results/stage2_selection.md/.json`; exports the pick, both V125 finals, every V126 final and per-arm best; parity-tests each (refuses to package on any FAIL); builds the Desktop package.

### Stage-1 recheck at the trained leads (16:02; random friction 0.5–1.2 as in stage 1; `results/eval/s1g_*`)

| Checkpoint | Trained lead | Healthy (of 400) | Weak (of 200) | Score | End speed healthy / weak | Stage 1 at lead 0.06 |
|---|---|---|---|---|---|---|
| **pick `v125_stable_34000k`** | 0.03 | **273** | 103 | **0.615** | **0.391** / 0.367 | 274 / 108, 0.431 |
| `v125_run60_34000k` (runner-up) | 0.10 | 245 | 94 | 0.555 | 0.455 / 0.449 | 274 / 106, 0.431 |
| parent `v124c_16000k` | 0.06 | 237 | 94 | 0.543 | 0.445 / 0.433 | same (trained at 0.06) |

| V125 final (n 96 / 48) | Trained lead | Healthy | Weak | End speed healthy / weak |
|---|---|---|---|---|
| `v125_stable_final_48752k` | 0.03 | 58 | 30 | 0.439 / 0.411 |
| `v125_run60_final_47723k` | 0.10 | 54 | 20 | 0.504 / 0.492 |

- **The pick is still the most reliable** (273 vs the parent's 237 of 400; runner-up 245 at its own lead 0.10), so the reliability ranking holds.
- **But at its trained lead the pick ends at 0.391 m/s** (healthy, random friction), 1 cm/s under the 0.40 sim floor. It passed stage 1 only because stage 1 measured it at lead 0.06. At the old 0.75 sim → real ratio, 0.391 ≈ 29 cm/s real, just under the user's 30 cm/s.
- **The V126 friction children do meet the floor** at their trained lead (0.46–0.51 m/s at their own friction, except fric2p5's early checkpoints), so the V126 result is not affected; the stage-2 selection (at the trained lead) applies the floor correctly.
- `v125_run60_34000k` at its own lead 0.10 is clearly less reliable than stage 1 showed (245 vs 274): the faster plan it trained with costs falls.
- In the report and the commands, the V125 pick is labelled "most reliable, ~0.39 sim (just under the floor)"; the V125 finals as measured above.

## 12-18 17:13 — Wrap-up: stage 2, selection, package, videos (no training changes)

Training ended 16:36 (all four `*_train.done`); the orchestrator's stage 2 finished 16:50 (`results/stage2.done`), at each checkpoint's trained lead. Nothing sent to the Pi.

**Per-arm selection** (`wrapup_v126.py`, rule as stage 1; `results/stage2_selection.md`): fric1 → `8000k` (79/96, 34/48, 0.46), fric1p5 → `final_19285k` (80, 39, 0.51), fric2 → `8000k` (79, 40, 0.50), fric2p5 → `10000k` (76, 35, 0.41; `8000k` 83/41 is below the 0.40 floor at 0.35). Three arms peaked at 8–10 M and lost 10–12 full runs by the final.

**Extra evaluations added at 17:15** (`results/run_xmu_1715.sh`; tags `xmu_extra_mu*_n96`, `xmu_pkg_mu*_weak_n48`): the per-arm bests and the V125 finals at all four frictions (healthy), and all ten packaged walkers with the weak hip at all four frictions. Reason: the finals-only 4 × 4 matrix showed strong specialisation (e.g. `fric2p5_final` 12/96 at mu 1.0), so the first walker for an unknown floor must be chosen on the whole matrix. Result (`results/tables_v126.md`): the mid-run bests generalise much better than the finals (sums /384: `fric2p5_10000k` 259, `fric2_8000k` 237, `fric1_8000k` 236, parent 200, finals 174–209). The weak hip costs 0–10 % of runs except `run60_final` (31 %).

**Friction mismatch signs** (`results/friction_signs_v126.py`, 24 starts per case): a floor less grippy than trained → early collapses (median 0.9–1.3 s, 0 tilt stops); more grippy → tilt stops at 2–3 s with 9–12° roll. Loaded-foot sliding is similar in all cases, so it is not visible slip.

**Recommendation:** `v126_fric2_8000k` first (best worst case, 38/96; middle of the bracket), then `fric1_8000k` if it collapses early, or `fric2p5_10000k` if it tips after 2–3 s; then `fric1p5_final`.

**Parity test change:** `pi_v126/test_v126_vs_sim.py` now runs the closed loop at the walker's trained friction (`--mu` to override; V125 walkers at the nominal 1.0). Before, randomization off kept the sim at mu 1.0, so the mu 2.5 walkers fell in 25 ticks. Backup: `results/test_v126_vs_sim_before_fric_1735.py`. All 10 walkers: 7/7 PASS (`results/parity_v126_mu/`; the earlier mu-1.0 run, also 10/10 PASS, is in `results/parity_v126/`).

**Package:** 10 walkers (pick, both V125 finals, 4 V126 finals, 3 per-arm bests), V124 Pi code byte for byte. Installer dry run: fresh tree 10/10 PASS, repeat refused, on top of V124 identical ×3 + 10/10 PASS, modified launcher refused. Desktop `BlueBot_V126_friction_20261218/`: zip `3cddd771…` + sha256, `COMMANDS_V126.md`, `REPORT_V126.md`, `tables_v126.md`, 5 videos (`v126_mu{1.0,1.5,2.0,2.5}.mp4`, `v125_finals.mp4`; seed 12618).

**Goals not reached** (stated in the report): no running gait (airborne ~1 %), and best reliability 83–88 % full runs on the walker's own friction, not 1 fall in 1000.
