# V131: three strategies against "one wrong step and it goes flying" (12-19 night), plan and reviews

Everything is simulation on the Mac. Nothing goes to the Pi.

## Request (user, 12-19 ~20:00)
> Start planning on the 3 different strategies we can implement in three new models which we will train in parallel in tonight's 9 hour training session. Take the new model if it is more balanced. Think of three different ways we can improve its reliability in the real world so it does not make one wrong step and go flying, and apply them to separate reward functions. Then have each of the three models be trained on one of the three reward functions, and tomorrow we will see which strategy did the best on the real rug.

## What the probes showed (20:30–21:00; scratchpad v131/probe48, probe48b, probe32c, calib131)

### Soft floors are the main threat
Every current walker fails on a soft, sinking floor contact. The values are estimates in simulator units, from the 12-09 surface campaign.

| Floor | `v127_a_16000k` | `v130_a_14000k` | `v130_b_14000k` |
|---|---|---|---|
| Hard floor, mu 1.5 | 39/48 | 38/48 | 41/48 |
| Soft rug (solref 0.05 s, solimp width 4 mm), mu 1.6 | 13/48 | 12/48 | 15/48 |
| Soft rug + 3 mm pile | 13/48 | 5/48 | 17/48 |
| Thick rug (0.06 s, 6 mm, 6 mm pile), mu 2.0 | **0/48** | **0/48** | **0/48** |

- **The decomposition shows softness is the cause** (parent, n 32):
  - softness alone 13/32;
  - half the softness 27/32 (same as hard, 26/32);
  - a 3 mm pile alone 27/32;
  - mu 2.0 alone 27/32.
- **The falls are tip-overs** (Pi tilt stop). Toe catches are rare: the swing foot still clears about 20 mm on the rug.

### Fall precursors
- **Capture point:** the extrapolated centre of mass (XCoM = CoM + v / sqrt(g / h)) sits 0.01–0.14 m ahead of the stance sole and at least 2.6 cm inside it in 98 % of normal-walking ticks. It is outside that band in:
  - 15–23 % of ticks 0.6–1.2 s before a stop;
  - 29–34 % in the last 0.6 s, mostly behind the stance foot.
- **Tilt error versus the teacher lean:**
  - median 5.9° 0.6–1.2 s before a stop, 11.7° in the last 0.6 s;
  - normal walking p95 9.5°, p99 12°.
- **Foot centre of pressure is not a precursor:** the box contacts put it near the sole edge all the time. Not used.
- **Simulator bug found and avoided:** MuJoCo's `subtree_com` is wrong whenever body masses are randomised, because `body_subtreemass` stays at the nominal value. The error is about 25 cm at 1.6 m from the origin. V131 computes the centre of mass from the body masses directly.

## Plan

### Parent (automatic, `start_v131.py`)
- **Rule:** the V130 walker if it is more balanced than `v127_a_16000k` on V130's fresh-seed confirmation:
  - disturbance test at least +10 of 192;
  - normal walking no worse than −10 of 288;
  - weak hip no worse than −4 of 48;
  - end speed at least 0.40 m/s sim.
- **Otherwise:** `v127_a_16000k`.
- Written to `results/parent_choice.md` at about 22:55.

### Shared world (all three runs, so the rug test compares strategies, not worlds)
- **V130 world:**
  - disturbances in 70 % of episodes (push / trip / slip / sag), adaptive strength;
  - 0.8 s recovery freedom;
  - weak right hip in 65 % of episodes;
  - matched servo delay and speed;
  - fall cost 30.
- **New: soft floor in 60 % of episodes.**
  - Softness s ~ U(0, level): solref 0.02 → 0.06 s, solimp width 1 → 6 mm, pile 0 → 6 mm.
  - The level starts at 0.3 and adapts per environment (+0.05 when at least 60 % of undisturbed soft-floor runs finish, −0.05 under 40 %).
- **Friction band** 0.9–2.2 (was 0.9–1.8), covering the V126 bracket for the real rug.
- **Exploration as in V130:** entropy bonus 0.001, log_std cap −1.8. The V130 parent keeps its noise; a V127 parent gets +0.4.
- **V130 B's back-to-walk bonus is off.** It showed no effect.

### The three strategies (one reward each; settings in `runs/v131_<arm>/reward_cfg.json`)

| Run | Strategy | Reward change | Idea |
|---|---|---|---|
| `v131_steps` | **Catch steps** (capture point) | `k_cap` 0.3: per tick in single support, a cost when the XCoM leaves the normal band relative to the stance foot (more than 3 cm outside costs 0.3 per tick, capped at 1.2) | Keep the body within one step of being caught. To bring the XCoM back into the band at the next single support, the swing foot has to land where it catches the body. |
| `v131_calm` | **Stay away from the edge** (risk-averse) | `k_edge` 0.4 (single-tick cap 4): barrier on tilt error > 10°, roll > 13°, roll/pitch rate > 3.2 rad/s. `k_warn` 5: one-off cost for each near miss (tilt error > 18° or roll > 20°), even if it survives. Fall cost 30 → 50. | Punish getting close to a fall, not only the fall, so it learns a gait with margin and recovers before the point of no return. |
| `v131_smooth` | **Motions the real servos can follow** (gentle) | `k_rate` 0.04 on the change of servo targets per tick (scale 0.06 rad), `k_acc` 0.02 on joint acceleration (scale 75 rad/s²), single-tick cap 4, impact cost from 1.9 body weights (was 2.4) | Real joints lag 105–130 ms and miss their targets by up to 45° (12-17 logs), and lunges are policy-made (12-12 analysis). A smoother policy depends less on servo details, so it transfers better. |

Calibration (parent, deterministic, k = 1; `calib131.py`):

| Measure | Normal walking (full runs, hard floor) | Runs that end in a stop |
|---|---|---|
| Capture-point cost per tick | 0.012 (4 % of single-support ticks out of band) | 0.15–0.35 |
| Edge cost per tick | 0.03 | 0.19–0.44 |
| Near misses per run | 0.04 | 0.7–0.9 |
| Servo target change (rms) | 0.067 rad per tick | – |
| Joint acceleration (rms) | 75 rad/s² | – |

### Weights after the smoke test (21:05)
- **What the smoke showed:** 50k steps per arm with k = 1 and caps of 9 gave training costs per tick of capture 0.10–0.38, edge 0.17–0.18 and smooth 0.06, against about 0.75 of walking reward. Disturbances and action noise push the training cost about 10× above clean walking.
- **Rescaled** so that each strategy costs roughly 10 % of the reward and no strategy swamps walking: `k_cap` 0.3, `k_edge` 0.4, single-tick caps 4.
- **To be confirmed at the 1-hour check.**
- **Smoke runs:** `v131_smoke_{steps,calm,smooth}` (kept). Every field is logged; the morning evaluation was tested on them with n 4.

### Training
- **Schedule:** 3 runs × 3 environments, 9 h each, from about 22:55 to about 07:55.
- **Checkpoints and logging:** checkpoints every 2M steps; log every 100k steps (`logs/train_<run>.log`); hot reload of `reward_cfg.json`.

### Morning evaluation (`orchestrate_v131.py`, automatic)
- **What is evaluated:** the parent, every 4M checkpoint and each final.
- **Tests (n 96 each):**
  - hard floor at mu 1.0 / 1.5 / 2.0;
  - soft floors: soft_mild @ 1.5, rug_soft @ 1.6, rug_thick @ 2.0;
  - weak hip (n 48);
  - disturbance test.
- **Score:** 0.25 hard + 0.35 soft floors + 0.10 weak + 0.30 disturbance test, with end speed at least 0.40.
- **Confirmation on fresh seeds (13M):** parent + best + final per run.

### Wrap-up (about 08:30)
- **Pi bundles:** best and final of each run (6 walkers), with parity and an installer dry run.
- **Desktop folder:** a rug test order with one command per block, plus videos in the usual format.

## Files
- `imit131.py`: environment = V130 + soft floor + the three strategy terms, all off by default.
- `train_v131.py`: = train_v130, plus exploration settings applied at the start and new log fields.
- `eval_v131.py`: = eval_v130 + `--rug`.
- `cfg_hist.py`: also searches the V130 logs.
- `start_v131.py`: waits, chooses the parent, writes the configs, launches.
- `orchestrate_v131.py`: morning evaluation.

## 21:02 — launcher started
- `start_v131.py` PID 13622 waits for `../v130_20261219/results/final.done` (falls back to `v127_a_16000k` at 00:30), then chooses the parent and launches.
- **Session crons:**
  - 23:07: launch check;
  - 00:04: 1-hour check;
  - 02:13: review #1;
  - 05:07: review #2, plus prepare pi_v131 and video_v131;
  - 08:03: end of training;
  - 08:41: wrap-up.

## 23:07 — launch check
### Parent: `v130_b_20000k` (`results/parent_choice.md`, chosen 22:55:29)
Three V130 walkers passed the balance gate on V130's fresh-seed confirmation. The rule then took the best 0.4 clean + 0.2 weak + 0.4 disturbance score:

| Walker | Clean (of 288) | Weak (of 48) | Disturbance test (of 192) | End speed | Score |
|---|---|---|---|---|---|
| `v127_a_16000k` (old parent) | 244 | 44 | 73 | 0.469 | 0.674 |
| `v130_a_24000k` | 252 | 46 | **91** | 0.476 | 0.731 |
| `v130_a_final_27644k` | 246 | 45 | 88 | 0.488 | – |
| **`v130_b_20000k`** | **266** | **47** | 86 | 0.415 | **0.744** |
| `v130_b_final_27464k` | 242 | 42 | 92 | 0.388 (below 0.40, gate failed) | – |

- **Why `v130_b_20000k`:** the most reliable in normal walking (+22 of 288) and with the weak hip, and +13 of 192 on the disturbance test.
- **Trade-off:** `v130_a_24000k` recovers slightly better (+18) and is faster (0.476 vs 0.415).

### Launch (22:55:29)
- **Processes:** trainers `v131_steps` 16071, `v131_calm` 16072, `v131_smooth` 16073 (3 envs each, deadline 07:55); caffeinate 16074 (9.75 h); orchestrator 16075 → replaced by **16414** (below). All alive at 23:07, about 940 steps/s each.
- **Settings verified per run:**
  - init `v130_b_20000k`, no log_std bump (the parent is at −1.805);
  - entropy bonus 0.001;
  - log_std cap −1.8 applied at the start (log_std −1.797 to −1.802 at 0.6M);
  - every run: rug_p 0.6, mu 0.9–2.2, k_back 0, lead 0.03, k_speed_top 0.08, pert_p 0.7;
  - steps: k_cap 0.3 (cap 4);
  - calm: k_edge 0.4 (cap 4), k_warn 5, k_fall 50;
  - smooth: k_rate 0.04 (scale 0.06), k_acc 0.02 (scale 75), cap 4, imp_free 1.9.
- **First 0.6M steps:**

  | Run | Strategy cost per tick | Soft-floor level | Hard clean | Rug clean | End speed |
  |---|---|---|---|---|---|
  | steps | capture 0.059 | 0.51 | 0.86 | 0.67 | 0.41 |
  | calm | edge 0.078 | 0.51 | 0.96 | 0.64 | 0.39 |
  | smooth | smooth 0.067 | 0.51 | 0.62 | 0.61 | 0.40 |

  - The costs are balanced as intended.
  - The soft-floor level rose 0.3 → 0.5 within 0.6M steps: the walkers cope with the milder soft floors.

### Speed risk and the orchestrator fix
- **The risk:** the parent's end speed is 0.415 m/s sim and the training end speed is 0.39–0.41, right at the ranking's 0.40 floor. If every checkpoint of a run slowed below it, the old orchestrator would have named no best for that strategy.
- **The fix (23:07):** `orchestrate_v131.py` now names the best by score anyway, flagged "below the speed floor". Backup: `results/orchestrate_v131_before_floor_fallback_2310.py`.
- **The restart:** the waiting orchestrator 16075 (verified command line, idle until the trainers finish) was stopped and restarted as **16414**. `runs/orchestrator.pid` and `results/launch.json` are updated.
- **Watch at 00:04:**
  - if training end speed drifts below about 0.38 in all runs, raise k_speed_top the same in all three (backup first);
  - if it drifts in only one run, that is part of that strategy's result.

## 00:04 — 1-hour check (no change)

### Health
- **Processes:** trainers 16071 / 16072 / 16073, caffeinate 16074 and orchestrator 16414 all alive.
- **Steps:** 3.7M steps each at 860–935 steps/s (about 700 during the V130 video rendering at 23:28).
- **Checkpoints, reloads, errors:** 2000k written for all three; no reloads, no errors.

### Training log (mean per window; the parent `v130_b` at 20–24M for comparison: clean 0.71, disturbed 0.23, level 0.77, survived 0.73, trips 0.70, end speed 0.40)

| Run | Steps | Hard clean | Rug clean | Disturbed | Rug level | Mean softness drawn | Pert level | Survived | End speed | Own cost per tick |
|---|---|---|---|---|---|---|---|---|---|---|
| steps | 0–1M | 0.69 | 0.67 | 0.28 | 0.45 | 0.23 | 0.71 | 0.77 | 0.41 | capture 0.056 |
| steps | 3–4M | 0.68 | 0.52 | 0.21 | 0.88 | 0.44 | 0.77 | 0.73 | 0.43 | capture 0.046 |
| calm | 0–1M | 0.75 | 0.72 | 0.29 | 0.47 | 0.24 | 0.70 | 0.77 | 0.40 | edge 0.068 |
| calm | 3–4M | 0.71 | 0.63 | 0.23 | 0.97 | 0.48 | 0.77 | 0.74 | 0.40 | edge 0.064 |
| smooth | 0–1M | 0.69 | 0.73 | 0.30 | 0.46 | 0.23 | 0.69 | 0.77 | 0.40 | smooth 0.067 |
| smooth | 3–4M | 0.71 | 0.70 | 0.23 | **1.00** | 0.50 | 0.78 | 0.74 | **0.37** | smooth 0.063 |

Shared diagnostics, 3–4M (each strategy's own measure in bold):

| Run | Capture point out of band (single-support share) | Near misses per episode | Target change rms (rad/tick) | Joint accel rms (rad/s²) |
|---|---|---|---|---|
| steps | **0.152** (from 0.173) | 0.55 | 0.067 | 75.2 |
| calm | 0.163 | **0.55** | 0.066 | 74.2 |
| smooth | 0.190 | 0.53 | **0.064** | **71.1** (from 73.7) |

### Reading
- **The soft floor is being learned fast.** The rug level went 0.3 → 0.9–1.0 in 3.7M steps: undisturbed soft-floor runs keep finishing at 52–70 % while the average softness drawn rises to about 0.45–0.50, between soft_mild and rug_soft. Smooth already trains on the full range up to the thick rug.
- **Disturbance handling is held:** level 0.77, 73–74 % survived, disturbed completion 0.21–0.23, all at the parent's values. Hard-floor completion 0.68–0.71 also matches the parent's 0.71.
- **The costs are as intended:** 0.046–0.072 per tick, each about 6–9 % of the walking reward. None dominates.
- **Two strategies are already moving their own measure:**
  - steps: the capture point is out of band in 15 % of single-support ticks, down from 17 %, while calm is 16 % and smooth rose to 19 %;
  - smooth: joint acceleration −5 %, target change −3 % vs the other arms.
- **Calm's near-miss count is not lower yet** (0.55, the same as the others). The rising softness raises near misses in every arm, so this needs the eval at 02:13.
- **Speed:** steps 0.43, calm 0.40, smooth **0.37** (falling from 0.40). The smooth arm's slower gait is a direct effect of its strategy (gentler commands), not a failure. With the floor fallback (23:07), its best is still named in the morning.
- **log_std** held at the −1.80 cap in all three.

### Decision: no change
- **Nothing is broken:** no cost dominates, completion is not collapsing, the rug level is rising (not stuck), and there are no errors.
- **Watch at 02:13 (fresh-seed eval of the newest checkpoints vs the parent):**
  - if smooth's evaluated end speed is below about 0.35 m/s sim, raise its k_speed_top (backup first);
  - if calm's near misses and disturbance test do not improve vs the other arms, consider k_warn 5 → 10.

## 02:13 — review #1 (one shared change: more slick hard-floor training)

### Health
- **Processes:** trainers 16071 / 16072 / 16073, caffeinate 16074 and orchestrator 16414 all alive.
- **Steps:** 10.8M at 02:13 (11.4M at 02:26), 900–940 steps/s, checkpoints every 2M up to 8000k.
- **Errors:** none in any log.

### Training log (mean per window, 9–11M vs 3–4M)
| Run | Hard clean | Rug clean | Disturbed | Rug level | Pert level | Survived | End speed | Own cost per tick | Own measure |
|---|---|---|---|---|---|---|---|---|---|
| steps | 0.68 (0.67) | 0.63 (0.53) | 0.23 | 1.00 | 0.73 | 0.74 | 0.40 (0.43) | capture 0.046 | capture out of band 0.164 (others 0.174 / 0.196) |
| calm | 0.73 (0.71) | 0.66 (0.62) | 0.22 | 1.00 | **0.81** | 0.73 | 0.39 (0.40) | edge 0.061 | near misses **0.52** (others 0.56 / 0.56) |
| smooth | 0.70 (0.71) | 0.61 (0.69) | 0.23 | 0.98 | 0.76 | 0.73 | **0.37** (0.36) | smooth 0.061 | joint accel **68.8** (others 74.7 / 74.7), −8 % |

The rug level has been at its maximum (1.0, thick rug at the top of the range) since about 4M in all three. log_std held at the −1.80 cap.

### Fresh-seed tests (seed0 13,000,000, n 96 each, trained lead, self pace; results/eval/r1_*)
| Walker | Hard mu 1.0 / 1.5 / 2.0 | Hard total (288) | Rug soft @1.6 | Rug thick @2.0 (first-2 s falls) | Disturbance test | Disturbances survived | Trips survived | End speed hard (mean) |
|---|---|---|---|---|---|---|---|---|
| parent `v130_b_20000k` | 89 / 92 / 85 | 266 | 55 | 11 (33) | 40 | 150/203 (74 %) | 41/68 (60 %) | 0.417 |
| `v131_steps_8000k` | **56** / 83 / 91 | 230 | 69 | 11 (13) | 37 | 146/199 (73 %) | 38/68 (56 %) | 0.451 |
| `v131_calm_8000k` | **67** / 87 / 92 | 246 | **83** | 15 (17) | 47 | 171/220 (78 %) | 51/73 (70 %) | 0.441 |
| `v131_smooth_8000k` | **73** / 91 / 93 | 257 | 76 | **27** (24) | **57** | **193/229 (84 %)** | **60/76 (79 %)** | **0.374** |

Hard mu 1.0 at 4000k (r1b_*): steps 75, calm 70, smooth 77, so the low-friction loss grows with training (steps 75 → 56).

### Reading
- **Soft floors: a large gain for all three strategies.**
  - Rug soft: +14 / +28 / +21 of 96 (steps / calm / smooth).
  - Rug thick is still mostly failing (11–27 of 96), but early falls are down (13–24 vs 33) and smooth more than doubles the parent there.
- **Disturbances:** smooth is clearly best (+17 of 96; 79 % of trips caught vs 60 %), calm is better (+7), steps is level (−3).
- **Hard floor at high friction:** all three match or beat the parent (mu 2.0: 91–93 vs 85; mu 1.5 within 1–9).
- **Hard floor at low friction (mu 1.0) is the problem:**
  - finishes drop to 56 / 67 / 73 vs 89, almost all through the breakage stop;
  - 80 % of these stops are a foot impact above 3 body weights, with loaded joints at 2–3× servo no-load speed: the foot slips, the leg gives way, the next footfall lands hard.
- **Cause: the training world, not the strategies.**
  - 60 % soft-floor episodes plus friction 0.9–2.2 left only about 6 % of episodes on slick hard floors (mu ≤ 1.1), vs about 22 % in the parent's V130 world (all hard, 0.9–1.8).
  - All three arms lose it, and it grows with training.
  - The training-log hard-clean completion hides it because the high-friction gains offset it.
- **Smooth is the most balanced so far but the slowest (0.374 m/s sim):**
  - above the 0.35 rule threshold, so no speed change;
  - below the 0.40 ranking floor, so the 23:10 fallback names its best with a flag.
- **Calm is gaining** (rug soft +28, disturbances +7, near misses now lowest), so k_warn stays at 5.
- **Steps is the weakest strategy so far:**
  - it is the fastest walker and gained on soft floors, but not on disturbances, and its capture-point measure moved little;
  - its strategy settings are kept as planned for a fair comparison.

### Change (02:25, hot reload, all three arms identically; backups runs/v131_<arm>/reward_cfg_before_r1_0225.json)
- **rug_p 0.6 → 0.4 and fric_mu_range [0.9, 2.2] → [0.9, 2.0]:** slick hard-floor episodes (mu ≤ 1.1) rise from about 6 % to about 11 %, and hard floors at mu ≤ 1.2 from about 9 % to 16 %.
- **What stays the same:**
  - soft floors still get 40 % of episodes, at the maximum rug level (set_cfg keeps the level);
  - the thick-rug test friction (2.0) stays inside the band;
  - no strategy weight is changed.
- **Applied** at 11,400,228 steps in all three logs (cfg_reload, no errors).

### Watch at 05:07 (review #2)
- **Hard floor mu 1.0** of the newest checkpoints vs 89:
  - if it is still under about 75 of 96 and not recovering from 8000k, go further: rug_p 0.3, or a shared impact cost k_imp 1 → 2;
  - if rug soft holds and mu 1.0 recovers, keep the change.
- **Rug soft / rug thick** must not fall back toward the parent after the reduced soft-floor share.
- **Smooth hard-floor speed:** if it is below 0.35, raise its k_speed_top.
- The ranking already scores hard clean as the mean of mu 1.0 / 1.5 / 2.0, so a remaining low-friction loss is penalised in the morning pick.

## 05:07 — review #2 (no change) + wrap-up tools

### Health
- **Processes:** trainers 16071 / 16072 / 16073, caffeinate 16074 and orchestrator 16414 all alive.
- **Steps:** 20.3M at 05:07, 910–935 steps/s, checkpoints every 2M up to 20000k.
- **Logs:** no errors; the only event is the 02:25 reload (applied at 11.4M).

### Training log (mean per window; the reload is at 11.4M)
| Run | Steps | Hard clean | Rug clean | Disturbed | Rug level | Pert level | Survived | End speed | Own measure |
|---|---|---|---|---|---|---|---|---|---|
| steps | 9–11.4M | 0.68 | 0.63 | 0.23 | 1.00 | 0.74 | 0.74 | 0.40 | capture out of band 0.163 |
| steps | 20–20.3M | 0.66 | 0.67 | 0.24 | 1.00 | 0.74 | 0.74 | **0.38** | 0.152 (others 0.186 / 0.197) |
| calm | 9–11.4M | 0.71 | 0.65 | 0.22 | 1.00 | 0.81 | 0.72 | 0.39 | near misses 0.52 |
| calm | 20–20.3M | 0.70 | 0.65 | 0.23 | 1.00 | 0.78 | 0.73 | **0.37** | 0.49 (others 0.50 / 0.55) |
| smooth | 9–11.4M | 0.69 | 0.61 | 0.23 | 0.99 | 0.76 | 0.74 | 0.37 | joint accel 68.9 |
| smooth | 20–20.3M | 0.68 | 0.67 | 0.23 | 1.00 | 0.79 | 0.74 | **0.355** | 69.0 (others 74.4 / 74.2) |

After the reload:
- the rug level stayed at its maximum and rug-clean completion held or rose (0.63–0.68);
- disturbance survival held at 73–74 %;
- training end speed is drifting down in all three (about −0.02 since 11M).

### Fresh-seed tests (seed0 13,000,000, n 96 each; results/eval/r2_*; parent rows = r1, same seeds)
| Walker | Hard mu 1.0 / 1.5 / 2.0 | Hard total (288) | Rug soft @1.6 | Rug thick @2.0 (first-2 s falls) | Disturbance test (trips) | End speed hard (mean) |
|---|---|---|---|---|---|---|
| parent `v130_b_20000k` | 89 / 92 / 85 | 266 | 55 | 11 (33) | 40 (41/68) | 0.417 |
| steps 8000k → **20000k** | 56 / 83 / 91 → **78 / 89 / 93** | 230 → **260** | 69 → 65 | 11 → 9 (13 → 30) | 37 → 39 (46/75) | 0.451 → 0.406 |
| calm 8000k → **20000k** | 67 / 87 / 92 → **72 / 86 / 94** | 246 → 252 | 83 → 77 | 15 → **5** (17 → 42) | 47 → 43 (47/73) | 0.441 → **0.398** |
| smooth 8000k → **20000k** | 73 / 91 / 93 → **75 / 85 / 91** | 257 → 251 | 76 → 71 | 27 → **30** (24 → 32) | 57 → **44** (47/73) | 0.374 → **0.370** |

Hard mu 1.0 at 16000k (r2b_*): steps 71, calm 71, smooth 79.

### Reading
- **The 02:25 change did what it was meant to on slick hard floors.**
  - Steps: 56 → 78 at mu 1.0, and its hard total is back near the parent's (260 vs 266).
  - Calm and smooth: smaller gains (+5 / +2 at mu 1.0, both about 72–79 across 16–20M), still under the parent's 89.
- **Soft floors: all three still clearly beat the parent on the soft rug** (+10 to +22 of 96).
- **The thick rug:** only smooth stays well ahead (30 vs 11). Steps and calm lost their earlier startup gain there (first-2 s falls 30–42 vs 33).
- **Disturbances:** all three are now at about the parent's level (39–44 vs 40). Smooth's 8000k lead (57) did not hold at 20000k.
  - The training survival is flat at 73–74 % throughout, so part of the 8000k lead may have been seed luck.
- **Speed:** steps 0.406, calm 0.398, smooth 0.370 (hard-floor mean), drifting down. Smooth is above the 0.35 rule threshold, so there is no speed change.
- **Approximate morning score** (0.25 hard + 0.35 rugs + 0.30 disturbance, using rug soft and thick only, no weak hip):

  | Run | 8000k | 20000k |
  |---|---|---|
  | steps | 0.46 | 0.48 |
  | calm | 0.54 | 0.50 |
  | smooth | 0.59 | 0.54 |
  | parent | 0.48 | |

  The change helped steps and cost calm and smooth a little. The morning ranking evaluates **every 4M checkpoint** (4000k, 8000k, … final) with all three soft floors, the hard floor at three frictions, the weak hip and the disturbance test, so the pre-change checkpoints stay candidates.

### Decision: no change
- **Going further toward hard floors** (rug_p 0.3 or a shared impact cost, the 02:13 fallback for mu 1.0 < 75) would cost the soft-floor ability that the real-rug test is about. Calm is at 72 and smooth at 75 at mu 1.0, against a target of about 75.
- **Reverting** would bring back the slick-floor breakage, and with about 2.3 h left neither change could be confirmed before the end.
- The ranking already chooses among checkpoints from both phases.
- **Speed floor (0.40, ranking):**
  - steps passes;
  - calm 20000k is just under, so the ranking picks among its faster checkpoints;
  - smooth has never reached 0.40, so its best is named with the below_speed_floor flag (23:10 fallback).
  - The finals are bundled in any case (test every model).

### Wrap-up tools (built and dry-run; nothing sent to the Pi)
- **pi_v131/** (copy of ../v130_20261219/pi_v130 with V131 names):
  - `export_v131.py`: imit131 and V131 cfg_hist. The source records the trained soft-floor band and strategy weights. The cfg_hist replay checked: 8000k → rug_p 0.6 / mu 0.9–2.2; 12000k+ → 0.4 / 0.9–2.0.
  - `test_v131_vs_sim.py`: imit131 + eval_v131, hard floor (rug_p 0, rug_fixed None), default mu 1.35.
  - `build_package_v131.py`: ROOT bluebot_v131_rug_20261220, Desktop BlueBot_V131_rug_20261220, env V131_PKG_DIR.
  - `install_v131.sh`: add-only, self-test logs /tmp/v131_selftest_*.
- **Dry run on the three smoke checkpoints (scratchpad v131_dry):**
  - export OK;
  - parity **7/7 PASS** for all three at mu 1.35 (obs ≤ 2.6e-15);
  - package built to scratch (zip sha256 check OK);
  - installer:
    - home without the launcher: launcher + modules added, 3/3 SELF-TEST PASS;
    - home with V124–V130 installed: identical, left alone, 3/3 PASS;
    - home with a modified launcher: REFUSED;
    - repeat install: REFUSED.
  - The smoke walkers were moved out of pi_v131/pi/artifacts/walkers (now empty) to the scratch folder.
- **video_v131.py:** copy of video_v130 on imit131 + eval_v131, with `--rug hard|soft_mild|rug_soft|rug_pile3|rug_thick|JSON` for every column. Labels name the floor; the per-column json records it. Test render: see below.
- **video_v131.py test render** (05:16, one column, `v131_smooth_20000k` on rug_soft, seed 13M): finished 3.83 m. The layout is as usual (behind / front / side / map / stats + slow-motion launch, 37 s) and the label reads "on rug_soft". The test files were moved to scratchpad v131_dry; there is no videos/ folder in the project yet.

## 08:03 — end of training + a ranking fix
- **Trainers:** all three ended cleanly at 07:55 after 9.0 h:
  - finals `v131_steps_final_29430k`, `v131_calm_final_29408k`, `v131_smooth_final_29556k`;
  - checkpoints every 2M (4,000,002 … 28,000,014 stored steps);
  - no errors, about 920 sps to the end.
- **Last 3 h of training logs (20M → 29.4M), windowed means:** a plateau; nothing new after 20M.

  | Run | Hard clean 17–20M → 26–29M | Rug clean | Disturbances survived | Trip | Training end speed | Own measure |
  |---|---|---|---|---|---|---|
  | steps | 0.68 → 0.69 | 0.63 → 0.64 | 73 % → 73 % | 72 → 71 % | 0.389 → 0.373 | capture out of band 15.8 → 15.8 % |
  | calm | 0.69 → 0.67 | 0.65 → 0.60 | 73 % → 73 % | 70 → 71 % | 0.395 → 0.391 | edge cost 0.059 → 0.054, near misses 0.50 → 0.46 per ep |
  | smooth | 0.66 → 0.68 | 0.68 → 0.66 | 73 % → 73 % | 71 → 73 % | 0.363 → 0.357 | joint accel rms 69 (steps / calm 75) |

  - rug level at its maximum (≈ 1.0) in all three since about 6M;
  - disturbance level 0.76–0.80; log_std at the −1.8 cap;
  - impact p99 2.06–2.12 bw.
- **Ranking bug found and fixed:**
  - What happened: `orchestrate_v131.py` (PID 16414) ranked only the parent and the three finals (`rk_*: 4 checkpoints`). Its filter `steps % 4_000_000 == 0` never matches with 3 envs per run (the state stores 4,000,002 etc.; V130's 4 envs gave exact multiples).
  - Its outputs are kept as they are: `final_selection.md/.json`, and `confirm_fresh.md/.json` (still running, final.done about 08:09).
  - First-pass numbers (ranking seeds, finals only):
    - steps final 0.587 = parent 0.587;
    - calm final 0.604;
    - smooth final 0.655, the best but below the speed floor (0.331).
    - The parent on these seeds: rug soft 41/96, thick 2/96.
- **Corrected ranking:** `orchestrate_v131_all.py` (new file; PID 27922 in runs/orchestrator_all.pid; caffeinate -w 27924 tied to it).
  - Waits for final.done.
  - Ranks the 21 checkpoints 4000k … 28000k (tags `rka_*`, the same tests / seeds / score; parent and finals reused from `rk_*`).
  - Fresh-seed confirmation of any new best (`cfa_*`).
  - Outputs: `results/final_selection_all.md/.json`, `confirm_fresh_all.md/.json`, `final_all.done`.
  - Estimate: rka about 30 min (until about 08:40), cfa until about 08:47.
- **The 08:41 wrap-up must use the `_all` files** (wait for final_all.done). The first caffeinate (16074) expires about 08:40; the new one runs until 27922 exits.
- **08:08:** the first orchestrator finished (final.done). Its fresh-seed check of the finals (`confirm_fresh.md`, 13M):

  | Walker | Hard mu 1.0 / 1.5 / 2.0 | Soft mild / rug soft / rug thick | Weak | Disturbance (192) | Speed | Score |
  |---|---|---|---|---|---|---|
  | parent | 89 / 92 / 85 | 89 / 55 / 11 | 47 | 86 | 0.415 | 0.652 |
  | steps final | 73 / 87 / 89 | 86 / 68 / 8 | 44 | 96 | 0.404 | 0.655 |
  | calm final | 68 / 83 / 93 | 88 / 71 / 3 | 44 | 101 | 0.428 | 0.658 |
  | smooth final | 71 / 86 / 88 | 89 / 73 / **42** | 44 | 78 | 0.333 | 0.674 |

  - All three finals: soft rug +13 to +18, slick hard floor −16 to −21.
  - Only smooth handles the thick rug (42 vs 11), but it is the slowest and the weakest on disturbances.
  - Calm is the fastest and the best on disturbances.
- The corrected ranking started rka at 08:08:17 (21 checkpoints).

## 08:41 — wrap-up (done 08:50)
- **Corrected ranking** (orchestrate_v131_all, done 08:41:50; `results/final_selection_all.md`, `confirm_fresh_all.md`). Bests on the ranking seeds:
  - steps **24000k** (0.648; 28000k scored 0.662 but missed the 0.40 speed floor);
  - calm **8000k** (0.647);
  - smooth **4000k** (0.709, below_speed_floor flag).
  - Fresh-seed scores: 0.665 / 0.660 / 0.707 vs parent 0.652.
- **Combined tables** (`results/tables_v131.py` → `tables_v131.md/.json`; ranking + fresh). Soft totals are of 576, hard of 576, disturbance of 288:

  | Walker | Soft | Hard | Disturbance | Speed |
  |---|---|---|---|---|
  | parent | 282 | 515 | 128 | 0.412 |
  | smooth_4000k | **397** | **516** | **146** | 0.358 |
  | calm_8000k | 367 | 474 | 136 | 0.446 |
  | steps_24000k | 335 | 494 | **146** | 0.434 |
  | smooth final | 380 (thick rug 64 of 192 vs 13) | | | |

  - All V131 walkers are weaker at mu 1.0: 123–154 vs 170 of 192.
- **Pi bundles** (pi_v131, nothing sent to the Pi), six walkers = each arm's best + final:
  - export with cfg_hist (4000k / 8000k carry rug_p 0.6, mu 0.9–2.2);
  - parity 7/7 PASS ×6 at mu 1.35, hard floor (pi_v131/parity/);
  - installer dry run (scratchpad v131_final_dry):
    - no launcher → added, 6/6 SELF-TEST PASS;
    - V124–V130 home → identical, 6/6 PASS, and the parent check finds v130_b_20000k;
    - modified launcher → REFUSED;
    - repeat install → REFUSED.
- **Desktop `BlueBot_V131_rug_20261220`:**
  - zip **25e0a8fd…** + sha256;
  - COMMANDS_V131 (one command per block; parent check; voltage check before each round; rehearsal gate; rug order rounds 1–3: P-St-C-Sm / Sm-C-St-P / C-P-Sm-St, finals rounds 4–6);
  - REPORT_V131, tables_v131, videos.
  - The zip contents are identical to the dry-run zip (only the WALKERS / SHA256SUMS timestamps differ).
- **Videos** (`videos/`, seed 13M; columns parent · steps 24000k · calm 8000k · smooth 4000k):
  - v131_hard (mu 1.5): all four finish;
  - v131_rug_soft (mu 1.6): the parent tips at 11.4 s, all three bests finish.
- **Processes:** none left (trainers, orchestrators and videos ended; my caffeinate 29469 killed by verified PID; 16074 / 27924 had already exited).
