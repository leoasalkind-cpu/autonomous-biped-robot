# V127: recover from a wrong step (12-18 21:25 → 12-19 07:25), reviews

Everything is simulation on the Mac. Nothing goes to the Pi.

## Request (user, 12-18 ~21:00)
> Pick 2 of the friction models (mu 1, 1.5, 2) and make them learn what to do when they feel they are going to fall, so that on the real floor one wrong step does not send them flying and they rebalance. Now that we reached 40 cm/s, focus on the physical robot actually walking without falling. 10 h training; check after 1 h, then every 3 h. Idea: nudges in random directions; other ideas welcome.

## Plan (21:00–21:25)

### Parents
The two most reliable V126 walkers across mu 1.0–2.0 (`../v125_20261217/results/tables_v126.md`):

| Parent | Full runs (of 96), healthy: mu 1.0 / 1.5 / 2.0 | Weak hip (of 48) | End speed |
|---|---|---|---|
| `v126_fric1_8000k` | 79 / 78 / 60 | 34 / 35 / 26 | 0.46–0.49 |
| `v126_fric2_8000k` | 45 / 75 / 79 | 19 / 35 / 40 | 0.47–0.50 |

The finals were rejected as parents: each is a specialist that loses half its runs away from its own friction.

### Environment (`imit127.py`)
V126's environment, with the actor observation unchanged, so the V124 Pi launcher runs it.

1. **Disturbances in 70 % of episodes.** The first comes at 0.6–2.5 s (during the startup), then one every 1.5–3 s. Four kinds:
   - **push (45 %):** the torso's horizontal velocity jumps by up to 0.40 m/s in a random direction (all 360°), plus a roll/pitch rate kick of up to 1.5 rad/s;
   - **trip (35 %):** a toe catch. A backward force of up to 0.8 body weights acts on the swing foot for 60–120 ms;
   - **slip (10 %):** floor and sole friction drop by up to 90 % for 0.2–0.5 s;
   - **sag (10 %):** one leg's servo gains drop by up to 90 % for 0.15–0.35 s. This stands in for a bus or brown-out glitch.
2. **Adaptive strength.** Strength = level × U(0.5, 1). The level is set per environment and starts at 0.3. After every 24 disturbances it moves by 0.05: up if at least 85 % were survived (no stop within 2 s), down if fewer than 60 %. It is kept within 0.1–1.0.
3. **Recovery freedom.** For 0.8 s after a disturbance, the imitation terms pose, velocity and contact count only 30 %. A catch step that leaves the reference pose is then not punished. Balance costs, the fall cost (30), the impact cost and the Pi stops are unchanged.
4. **Friction band.** Each episode draws its friction uniformly: run A 0.9–1.8, run B 1.3–2.2. V126 trained on one fixed value, which made specialists.

### Everything else
Inherited from the parent at 8000k (`cfg_hist`): lead 0.03, startup share 0.9, weak right hip in 65 % of episodes, fall cost 30, impact cost 1.0 above 2.4 bw, speed-top 0.08, top speed 0.53 (fixed).

### Calibration (21:15–21:20, parents, mu 1.5, one disturbance at 4 s, 48 starts; `results/eval/calib_*`)
Share of disturbances survived:

| Kind | Strength 0.5 | 0.75 | 1.0 |
|---|---|---|---|
| push | 71 % | 49 % | 27 % |
| trip | 71 % | 39–54 % | 32–34 % |
| slip (old settings) | 88–100 % | 98 % | 93–95 % |
| sag (old settings) | 90–100 % | 90–100 % | 85–93 % |

- Pushes and trips are the real threats.
- Slips and sags were made longer and harder, and given a smaller share of the training mix.
- **The fixed test** (`eval_v127.py --pert std`, same seeds and push directions for every checkpoint): push 0.6 (0.24 m/s) at 3 s, trip 0.7 at 6 s, then slip 1.0 or sag 1.0 (alternating by seed) at 9 s.

### Runs (21:25, 10 h, 4 environments each, lr 1.5e-4)

| Run | Parent | Friction band | PID |
|---|---|---|---|
| `v127_a` | `v126_fric1_8000k` | 0.9–1.8 | 90496 |
| `v127_b` | `v126_fric2_8000k` | 1.3–2.2 | 90498 |

- caffeinate: PID 90500.
- **Orchestrator** `orchestrate_v127.py` (PID 90539): waits for both runs. It then evaluates every 4M checkpoint, the finals and the parents:
  - clean, n 96, at mu 1.0, 1.5 and 2.0;
  - weak hip, n 48, at mu 1.5;
  - the fixed disturbance test, n 96, at mu 1.5.
- **Score** = 0.4 clean + 0.2 weak + 0.4 disturbance test, among checkpoints with an end speed of at least 0.40 sim. The result goes to `results/final_selection.md` and `final.done`.
- **Smoke test** (`v127_smoke`, 38k steps, 2 environments): every disturbance kind fires and is undone (gains, friction and force all back to normal), the curriculum level moves, and the log fields work.
- **Crons:** 22:27 (1 h), 01:26, 04:26, 07:35 (end), 08:20 (wrap-up).

### Parent baseline on the fixed disturbance test (21:28; `results/eval/base_pert_mu1.5_n96`; mu 1.5, n 96, healthy)

| Parent | Full 12 s runs | Disturbances survived | Push (0.6) | Trip (0.7) | Slip (1.0) | Sag (1.0) | End speed |
|---|---|---|---|---|---|---|---|
| `v126_fric1_8000k` | 28/96 | 118/174 (68 %) | 58/86 (67 %) | 32/58 (55 %) | 16/16 | 12/14 | 0.485 |
| `v126_fric2_8000k` | 22/96 | 100/157 (64 %) | 52/83 (63 %) | 26/48 (54 %) | 11/12 | 11/14 | 0.499 |

Without disturbances, the same parents complete 78/96 and 75/96 at mu 1.5. The test therefore removes about 50 full runs, mostly by pushes and trips.

## 22:27 — 1-hour health check (no change)

### Health
- **Processes:** 90496 (`v127_a`) and 90498 (`v127_b`) are alive, each with its 4 env workers. caffeinate 90500 and the orchestrator 90539 (waiting) are alive too.
- **Speed:** 1,140–1,400 steps/s per run (about 1,250 on average), so roughly 45M steps each by 07:25.
- **Checkpoints:** 2000k and 4000k written for both runs.
- **No reloads, no errors.**
- **Friction drawn per episode** (100k-step means): A 1.32–1.38 (band 0.9–1.8, centre 1.35); B 1.72–1.78 (band 1.3–2.2, centre 1.75). As intended.

### Training log, mean per window

| Run | Steps | Clean ramp completion | Disturbed ramp completion | Level | Disturbances survived | Push | Trip | End speed |
|---|---|---|---|---|---|---|---|---|
| A | 0–1M | 0.73 | 0.29 | 0.67 | 0.76 | 0.73 | 0.72 | 0.44 |
| A | 1–3M | 0.68 | 0.22 | 0.72 | 0.73 | 0.68 | 0.69 | 0.44 |
| A | 3–5M | 0.68 | 0.22 | 0.71 | 0.73 | 0.68 | 0.71 | 0.46 |
| B | 0–1M | 0.72 | 0.28 | 0.65 | 0.76 | 0.69 | 0.76 | 0.47 |
| B | 1–3M | 0.71 | 0.24 | 0.70 | 0.74 | 0.67 | 0.73 | 0.47 |
| B | 3–5M | 0.72 | 0.22 | 0.72 | 0.72 | 0.66 | 0.72 | 0.47 |

For reference, the parents' own training at 6–8M (fixed mu 1.0 / 2.0, no disturbances): ramp completion 0.72 / 0.75, end speed 0.44 / 0.47.

### Reading
- **The level climbed fast and then settled.** It went 0.30 → about 0.70 within 0.5M steps, then stayed at 0.70–0.75. At that level about 72 % of disturbances are survived, which is inside the 60–85 % band, so it no longer moves.
- **That level is close to the fixed test.** Strength 0.7 × U(0.5, 1) gives pushes of 0.14–0.28 m/s, against the test's 0.24 m/s.
- **Disturbed episodes mostly end early** (22–29 % complete), because each one has 3–5 disturbances.
- **Survival at a constant level has not improved yet** (0.73 → 0.73 for A, 0.74 → 0.72 for B). That is expected after about 4.6M steps of a new task.
- **Clean completion is at or slightly under the parents' training level** (A 0.68 vs 0.72; B 0.72 vs 0.75), on a harder friction band. **Speed is unchanged.**

### Decision
No change. Nothing is broken, and the curriculum is behaving as designed.

### Test for the 01:26 review
Evaluate the newest checkpoints on the fixed test and on clean walking at mu 1.0 and 2.0, against the parents.
- **If** recovery has not improved **and** clean reliability has dropped, then narrow the curriculum band (`lvl_down` 0.60 → 0.75, so the level settles where about 75–85 % are survived), **or** lower `pert_p` to 0.5.

## 01:26 — Review #1 (3 h, about 18.5M steps): no recovery gain → settings changed by hot reload

### Health
All four processes are alive (90496, 90498, 90500, 90539). Checkpoints every 2M up to 18000k. No errors. Friction draws are still centred (A 1.35, B 1.75).

### Training log (mean per window)

| Run | Steps | Clean completion | Disturbed completion | Level | Survived | Push | Trip | Slip | Sag | End speed |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0–1M | 0.73 | 0.29 | 0.66 | 0.77 | 0.73 | 0.73 | 0.92 | 0.90 | 0.44 |
| A | 5–8M | 0.68 | 0.23 | 0.72 | 0.74 | 0.69 | 0.70 | 0.91 | 0.89 | 0.44 |
| A | 11–14M | 0.73 | 0.24 | 0.74 | 0.74 | 0.70 | 0.68 | 0.92 | 0.89 | 0.45 |
| A | 17–18.5M | 0.70 | 0.23 | 0.73 | 0.73 | 0.70 | 0.68 | 0.90 | 0.89 | 0.44 |
| B | 0–1M | 0.72 | 0.29 | 0.65 | 0.76 | 0.70 | 0.76 | 0.90 | 0.90 | 0.47 |
| B | 5–8M | 0.70 | 0.24 | 0.70 | 0.74 | 0.67 | 0.72 | 0.90 | 0.90 | 0.46 |
| B | 11–14M | 0.71 | 0.23 | 0.70 | 0.73 | 0.66 | 0.73 | 0.90 | 0.89 | 0.47 |
| B | 17–18.6M | 0.71 | 0.24 | 0.70 | 0.73 | 0.67 | 0.71 | 0.90 | 0.90 | 0.49 |

The level and the survival rate have both been flat since 1M steps. If the policy were learning to recover, survival would rise and push the level up. Stops are unchanged too (about 1/3 'broke', 2/3 Pi tilt).

### Fixed disturbance test (mu 1.5, n 96, same seeds and push angles; `results/eval/r1_pert_*`)

| Checkpoint | Full 12 s | Survived | Push 0.6 | Trip 0.7 | Slip | Sag | Falls in first 2 s | Median end speed |
|---|---|---|---|---|---|---|---|---|
| `v126_fric1_8000k` (parent A) | 28 | 118/174 (68 %) | 58/86 (67 %) | 32/58 (55 %) | 16/16 | 12/14 | 8 | 0.503 |
| `v127_a_8000k` | 26 | 119/178 (67 %) | 59/88 (67 %) | 32/58 (55 %) | 12/12 | 16/20 | 5 | 0.503 |
| `v127_a_12000k` | 34 | 131/183 (72 %) | 59/87 (68 %) | 37/59 (63 %) | 22/22 | 13/15 | 7 | 0.472 |
| `v127_a_18000k` | 27 | 118/173 (68 %) | 60/85 (71 %) | 31/58 (53 %) | 14/15 | 13/15 | 10 | 0.474 |
| `v126_fric2_8000k` (parent B) | 22 | 100/157 (64 %) | 52/83 (63 %) | 26/48 (54 %) | 11/12 | 11/14 | 11 | 0.503 |
| `v127_b_8000k` | 25 | 96/148 (65 %) | 44/78 (56 %) | 26/44 (59 %) | 14/14 | 12/12 | 12 | 0.491 |
| `v127_b_12000k` | 26 | 108/164 (66 %) | 54/82 (66 %) | 28/54 (52 %) | 10/11 | 16/17 | 8 | 0.490 |
| `v127_b_18000k` | 20 | 91/152 (60 %) | 51/83 (61 %) | 20/49 (41 %) | 8/8 | 12/12 | 10 | 0.513 |

The binomial noise on "full of 96" at about 30 % is ±4.5. Every row is within noise of its parent; A at 12M (+6) is the only hint of a gain.

### Clean walking (n 96; parents from `../v125_20261217/results/eval/xmu_extra_mu*_n96`, same seeds, checked identical in eval_v127)

| Checkpoint | Full at mu 1.0 | Full at mu 2.0 | Falls in first 2 s (1.0 / 2.0) | Median end speed (1.0 / 2.0) |
|---|---|---|---|---|
| parent A `fric1_8000k` | 79 | 60 | 6 / 10 | 0.457 / 0.490 |
| `v127_a_18000k` | **68** | 62 | **16** / 3 | 0.448 / 0.473 |
| parent B `fric2_8000k` | 45 | 79 | 21 / 5 | 0.466 / 0.501 |
| `v127_b_18000k` | 43 | **73** | 27 / 9 | 0.489 / 0.509 |

### Reading
- **No recovery gain after 18M steps** on either run, either in training or on the fixed test.
- **Clean reliability is down** at each run's strongest friction: A −11 at mu 1.0 (mostly startup falls, 6 → 16), B −6 at mu 2.0.
- **Speed is fine** (0.45–0.51 median, floor 0.40).
- So the 22:27 rule applies.

Likely causes:
1. **Too much hard disturbance.** At level 0.7, 3–5 disturbances per episode, survival 73 %, and only 23 % of disturbed episodes finish. The failures sit at the strong end, where recovery may not be physically possible with these servos, so they give little to learn from. Meanwhile 70 % of episodes have no clean stretch long enough to practise the normal walk, which is wearing it down.
2. **Weak dense recovery signal.** After a push the only big signal is the one-off fall cost (30). The pitch cost (k_tilt 2 on pitch error beyond 8°) is about 0.06 per tick at 18°, small next to the imitation reward.
3. **Low exploration** (log_std −2.52, std 0.08, entropy coefficient 0). This cannot change without a restart. Noted for the next experiment, not changed tonight.

### Change (hot reload at about 18.6M; backups `runs/v127_{a,b}/reward_cfg_before_r1_0135.json`)

| Setting | Before | After, both runs | Why |
|---|---|---|---|
| `pert_p` | 0.70 | **0.50** | more clean episodes, to protect the normal walk (and startup) |
| `pert_gap` | 1.5–3.0 s | **2.5–4.0 s** | about 3 disturbances per episode instead of about 5, with time to get back to the fast walk between them |
| `lvl_down` / `lvl_up` | 0.60 / 0.85 | **0.75 / 0.90** | the level settles where 75–90 % are survived (expected about 0.55–0.6): recoverable "wrong step" disturbances, where the margin cases teach something |
| `k_tilt` | 2.0 | **5.0, run B only** | a stronger per-tick pitch-recovery signal, mainly active after disturbances (clean pitch error rarely exceeds 8°). B has the weaker recovery (trip 41 %), so it is the hedge. A stays on the pre-registered change only. |

Expected cost: training survival at the new level will be higher and the fixed test's push (0.6) sits at the top of the new training range, so test survival may not jump. **The 04:26 review compares the 22M/24M checkpoints against these 18M numbers and the parents.** If B's k_tilt shows slower speed or worse clean walking than A's trend, revert it from the backup.

**Reload confirmed** (cfg_reload events in the training logs): A at 18.9M, B at 19.0M (with k_tilt 5.0), no errors. Both trainers are still running.

## 04:26 — Review #2 (6 h, about 32.4M steps): still no recovery gain; B's k_tilt reverted; wrap-up tools ready

### Health
All four processes are alive (90496, 90498, 90500, 90539). Checkpoints every 2M up to 32000k. The 01:35 reload was applied (A at 18.9M, B at 19.0M). No errors.

### Training log after the 19M reload (mean per window)

| Run | Steps | Clean completion | Disturbed completion | Level | Survived | Push | Trip | End speed | Weak-hip completion |
|---|---|---|---|---|---|---|---|---|---|
| A | 17–19M (before) | 0.69 | 0.23 | 0.73 | 0.73 | 0.70 | 0.68 | 0.44 | 0.36 |
| A | 21–24M | 0.64 | 0.41 | 0.55 | 0.81 | 0.79 | 0.79 | 0.47 | 0.51 |
| A | 27–30M | 0.69 | 0.42 | 0.60 | 0.81 | 0.78 | 0.79 | 0.45 | 0.54 |
| A | 30–32.3M | 0.73 | 0.42 | 0.63 | 0.81 | 0.77 | 0.79 | 0.45 | 0.56 |
| B | 17–19M (before) | 0.71 | 0.24 | 0.71 | 0.73 | 0.67 | 0.72 | 0.49 | 0.38 |
| B | 21–24M | 0.71 | 0.42 | 0.61 | 0.81 | 0.76 | 0.80 | 0.49 | 0.55 |
| B | 27–30M | 0.68 | 0.41 | 0.58 | 0.81 | 0.76 | 0.82 | 0.50 | 0.53 |
| B | 30–32.5M | 0.68 | 0.42 | 0.59 | 0.82 | 0.77 | 0.83 | 0.50 | 0.53 |

As designed, the level dropped to about 0.6, where 81 % of disturbances are survived, and twice as many disturbed episodes finish. At that constant level, survival has been flat since 21M again: no sign of learning.

### Fixed disturbance test (mu 1.5, n 96; `results/eval/r2_pert_mu1.5_n96`)

| Checkpoint | Full 12 s | Survived | Push 0.6 | Trip 0.7 |
|---|---|---|---|---|
| parent A `fric1_8000k` | 28 | 118/174 (68 %) | 58/86 | 32/58 |
| `v127_a_18000k` | 27 | 118/173 (68 %) | 60/85 | 31/58 |
| `v127_a_24000k` | 32 | 125/180 (69 %) | 56/88 | 36/56 |
| `v127_a_32000k` | 27 | 116/173 (67 %) | 56/85 | 32/56 |
| parent B `fric2_8000k` | 22 | 100/157 (64 %) | 52/83 | 26/48 |
| `v127_b_18000k` | 20 | 91/152 (60 %) | 51/83 | 20/49 |
| `v127_b_24000k` (k_tilt 5) | **12** | 67/135 (50 %) | 42/80 | 13/42 |
| `v127_b_32000k` (k_tilt 5) | 19 | 100/158 (63 %) | 51/81 | 28/49 |

### Mild disturbance test, new diagnostic (push 0.4 at 3 s, trip 0.5 at 6 s; mu 1.5, n 96; `results/eval/r2_mild_mu1.5_n96`)
This checks whether small "one wrong step" disturbances, the size the runs now train on, are handled better.

| Checkpoint | Full 12 s | Push 0.4 | Trip 0.5 |
|---|---|---|---|
| parent A | 65 | 77/86 | 66/77 |
| `v127_a_18000k` | 60 | 74/85 | 62/73 |
| `v127_a_32000k` | 59 | 73/85 | 60/72 |
| parent B | 51 | 67/83 | 51/66 |
| `v127_b_18000k` | 49 | 68/83 | 55/67 |
| `v127_b_32000k` | 51 | 64/81 | 54/63 |

No gain at the small size either.

### Clean walking (n 96; `results/eval/r2_clean_mu*_n96`)

| Checkpoint | mu 1.0 | mu 2.0 | Sum | Median end speed (1.0 / 2.0) |
|---|---|---|---|---|
| parent A `fric1_8000k` | 79 | 60 | 139 | 0.46 / 0.49 |
| `v127_a_18000k` | 68 | 62 | 130 | 0.45 / 0.47 |
| `v127_a_24000k` | 60 | 60 | 120 | 0.48 / 0.47 |
| `v127_a_32000k` | 69 | **76** | **145** | 0.46 / 0.45 |
| parent B `fric2_8000k` | 45 | 79 | 124 | 0.47 / 0.50 |
| `v127_b_18000k` | 43 | 73 | 116 | 0.49 / 0.51 |
| `v127_b_24000k` (k_tilt 5) | 33 | 71 | 104 | 0.48 / 0.50 |
| `v127_b_32000k` (k_tilt 5) | **31** | 70 | 101 | 0.49 / 0.53 |

### Reading
- **Recovery has not improved on either run after 32M steps:**
  - not on the fixed test;
  - not on the milder test;
  - not in training survival at a constant level, before or after the 19M change.
- **A's gain is friction range, not recovery.** `v127_a_32000k` is the best clean walker of the two families across mu 1.0–2.0 (145 vs parent 139; mu 2.0 +16). mu 1.0 is still −10. Its disturbance results match the parent.
- **B's stronger pitch cost (k_tilt 5) hurt.** Clean mu 1.0 fell 43 → 31 with more collapse stops, and the fixed test dropped to 12 at 24M. Speed is unchanged (median 0.48–0.53).
- **Why it does not learn (best reading):** the policy explores very little (log_std −2.52, std 0.08, entropy coefficient 0), and recovery is bounded by the real-servo limits kept in the simulator: latency 40–95 ms, speed scale 0.62–0.85, and the Pi step and tilt stops. The parents already survive about 90 % of small pushes and about 67 % of 0.24 m/s pushes. What is left needs a different reaction (a fast catch step) that this fine-tune does not find by small changes.

### Change (hot reload; backup `runs/v127_b/reward_cfg_before_r2_0440.json`)
- **B:** `k_tilt` 5.0 → **2.0** (as decided at 01:26). B now runs the same settings as A.
- **A:** unchanged. Its clean walking is improving, and no further disturbance change is backed by evidence.
- No other change: the remaining 3 h will not fix the exploration limit by reloading settings.

### For the next experiment (not tonight)
- Restart from the best walker with a log_std bump (for example +0.5) and a small entropy bonus, so new reactions can be found.
- Or add an explicit recovery reward: a bonus for being back within the pitch and roll band 1 s after a disturbance.
- Or use a teacher with privileged push information.
- Also test whether the Pi step stop (HARD_STEP 0.24) is what blocks catch steps. Report only; the safety limits stay as they are.

### Wrap-up tools (built and tested; nothing sent to the Pi)
- **`pi_v127/export_v127.py`:**
  - = export_v126 on imit127;
  - V127 `cfg_hist` loaded by file path, so each checkpoint's own settings are used (B 32M correctly shows k_tilt 5.0);
  - `source` records the friction band and the disturbance settings.
- **`pi_v127/test_v127_vs_sim.py`:**
  - = test_v126 on imit127 + eval_v127, at the centre of the walker's friction band (A 1.35, B 1.75), no disturbances;
  - dry run on `v127_a_32000k` and `v127_b_32000k`: **7/7 PASS each**.
- **`pi_v127/build_package_v127.py` + `install_v127.sh`:**
  - new names (`bluebot_v127_recovery_20261219`, Desktop folder `BlueBot_V127_recovery_20261219`, env `V127_PKG_DIR` for test builds);
  - add-only, V127 walkers only (the V126 parents are already in the V126 package, so no name clash).
  - Dry run into scratch fake Pi homes (fresh, and with V124 + V126 installed): copies verified, both self-tests PASS on the simulated bus, a second install REFUSED (add-only).
  - The dry-run exports are parked in `pi_v127/dryrun_0430/`, so the walker folder is empty for the wrap-up.
- **`video_v127.py`:**
  - = video_v126 on imit127 + eval_v127, plus `--pert std|JSON` and `--pert-cols i,j`;
  - disturbed columns name the disturbances in their label, and the per-column json has `pert_events` and `pert_ok`;
  - smoke test `videos/v127_smoke_0440.mp4` (A 32M clean vs disturbed, seed 12000003): the clean run finishes 4.9 m; the disturbed run survives the push at 3.0 s and stops on Pi tilt at 6.2 s after the trip.

**Revert confirmed:** B cfg_reload at 32.8M with k_tilt 2.0. Both trainers are still running.

## 07:35 — End of training (both runs 10.0 h) and final evaluation running

### Training finished
| Run | Final checkpoint | Steps | Reloads |
|---|---|---|---|
| `v127_a` | `v127_a_final_46019k` | 46.0M | 18.9M (pert_p 0.5, gap 2.5–4, level band 75–90 %) |
| `v127_b` | `v127_b_final_46336k` | 46.3M | 19.0M (same + k_tilt 5), 32.8M (k_tilt back to 2) |

`results/v127_{a,b}_train.done` were written at 07:25. The trainer PIDs 90496 and 90498 have exited normally ("end" event at 10.0 h). Checkpoints are every 2M plus the finals. All are kept.

### Last 3 h of training (mean per window)

| Run | Steps | Clean completion | Disturbed completion | Level | Survived | Push | Trip | End speed | Weak-hip completion |
|---|---|---|---|---|---|---|---|---|---|
| A | 27–30M | 0.69 | 0.42 | 0.60 | 0.81 | 0.78 | 0.79 | 0.45 | 0.54 |
| A | 33–36M | 0.73 | 0.43 | 0.61 | 0.82 | 0.79 | 0.79 | 0.45 | 0.58 |
| A | 39–42M | 0.74 | 0.41 | 0.63 | 0.81 | 0.77 | 0.78 | 0.47 | 0.56 |
| A | 42–46M | **0.75** | 0.42 | 0.63 | 0.81 | 0.78 | 0.78 | 0.47 | 0.58 |
| B | 30–33M (k_tilt 5) | 0.67 | 0.41 | 0.58 | 0.82 | 0.76 | 0.83 | 0.50 | 0.53 |
| B | 33–36M | 0.67 | 0.41 | 0.58 | 0.81 | 0.76 | 0.82 | 0.51 | 0.52 |
| B | 39–42M | 0.72 | 0.43 | 0.62 | 0.82 | 0.76 | 0.83 | 0.49 | 0.56 |
| B | 42–46M | **0.72** | 0.41 | 0.63 | 0.81 | 0.76 | 0.81 | 0.50 | 0.55 |

Reading:
- **Clean completion improved in the last 3 h:** A 0.69 → 0.75 (above the parent's own training 0.72); B 0.67 → 0.72 once k_tilt was back at 2.
- **Recovery improved a little at training strength:** at the same 81 % survival the level crept up 0.60 → 0.63 on both runs (about 5 % stronger disturbances handled).
- That is small. Whether it shows on the fixed test is for the final evaluation.

### Final evaluation (orchestrator PID 90539)
- **Started 07:26:** 26 checkpoints (2 parents + every 4M checkpoint 4M–44M + the final, per run).
- **Order:** clean mu 1.0 (done 07:30), clean mu 1.5 (done 07:34), clean mu 2.0 (running), then weak hip mu 1.5 n 48, then the fixed disturbance test mu 1.5 n 96. About 4.5 min per clean pass, so `results/final.done` is expected about 07:50.
- **caffeinate:** the original (PID 90500, `-t 37800`) runs out about 07:55. A second one, `caffeinate -i -m -s -w 90539` (PID 1474), keeps the Mac awake until the orchestrator exits.

## 07:44 — Final selection (`results/final_selection.md` / `.json`, `results/final.done`)
The orchestrator ran 07:26–07:44 with no errors and exited. The extra caffeinate ended with it.

Score = 0.4 × clean (mean of mu 1.0 / 1.5 / 2.0) + 0.2 × weak + 0.4 × fixed disturbance test; end speed ≥ 0.40.

| Walker | Clean mu 1.0 / 1.5 / 2.0 (sum) | Weak (48) | Disturbance test full (96) | Survived | Push / trip | End speed | Drift cm/m | Score |
|---|---|---|---|---|---|---|---|---|
| parent `v126_fric1_8000k` | 79 / 78 / 60 (217) | 35 | 28 | 118/174 (68 %) | 58/86 · 32/58 | 0.476 | 3.2 | 0.564 |
| **`v127_a_16000k` (best A)** | 71 / 84 / 73 (**228**) | **40** | **40** | **146/194 (75 %)** | **65/88 · 41/65** | 0.464 | 3.4 | **0.650** |
| `v127_a_40000k` | 78 / 83 / 68 (229) | 41 | 29 | 125/186 (67 %) | 64/92 · 32/62 | 0.477 | 3.9 | 0.610 |
| `v127_a_final_46019k` | 72 / 85 / 66 (223) | 43 | 27 | 116/177 (66 %) | 58/90 · 31/57 | 0.471 | 4.2 | 0.601 |
| parent `v126_fric2_8000k` | 45 / 75 / 79 (199) | 35 | 22 | 100/157 (64 %) | 52/83 · 26/48 | 0.489 | 3.6 | 0.514 |
| **`v127_b_40000k` (best B)** | 48 / 76 / **85** (209) | 35 | 26 | 111/167 (66 %) | 55/83 · 30/54 | 0.513 | **2.6** | **0.544** |
| `v127_b_final_46336k` | 28 / 65 / 82 (175) | 34 | 19 | 93/153 (61 %) | 53/81 · 21/52 | 0.505 | 2.4 | 0.464 |

### Reading
- **`v127_a_16000k` is the first checkpoint with a clear recovery gain:**
  - disturbance test 40 vs parent 28 (+12);
  - push 74 % vs 67 %, trip 63 % vs 55 %;
  - also better on clean walking (228 vs 217) and on the weak hip (40 vs 35).
  - It was trained before the 19M change, in the original hard setting. The reviews had tested 12M (34) and 18M (27), not 16M.
  - **Caveat:** it is the maximum of 12 checkpoints on the same 96 seeds. The noise is ±4.5, so the expected best-of-12 by luck alone is about 35. 40 is above that, but a **fresh-seed re-test** is needed before trusting the +12. Do it in the wrap-up: parent vs 16M vs 40M vs final on new seeds.
- **A's later checkpoints** (40M, final) keep the clean and weak-hip gains (223–229, 41–43) but the disturbance test is back at the parent's level (27–29).
- **`v127_b_40000k`:**
  - best clean at mu 2.0 of all walkers (85) and the straightest (2.6 cm/m), with clean sum 209 vs parent 199;
  - disturbance test 26 vs 22, within noise.
  - B's final lost mu 1.0 (28) and the test (19), so it is not recommended.
- **Bundles for the wrap-up** (test every model): `v127_a_16000k`, `v127_a_final_46019k`, `v127_b_40000k`, `v127_b_final_46336k`. Optional: `v127_a_40000k` (best clean sum).

## 08:28–10:20 — Wrap-up (sim + export only; nothing sent to the Pi)

### Fresh-seed re-test (seeds 13,000,000 + 101 k; `eval_v127.py --seed0`, added 08:30, default unchanged, backup `results/eval_v127_before_seed0_0830.py`)
Tables: `results/tables_v127.md` / `.json` (script `results/tables_v127.py`).

| Walker | Clean mu 1.0 / 1.5 / 2.0 (sum of 288) | Weak (48) | Disturbance test full (of 192) | Survived | Push / trip |
|---|---|---|---|---|---|
| parent `v126_fric1_8000k` | 73 / 84 / 64 (221) | 36 | 64 | 71 % | 69 % / 61 % |
| `v127_a_16000k` | 79 / 89 / 76 (**244**) | **44** | **73** | 73 % | 74 % / 59 % |
| `v127_a_40000k` | 74 / 86 / 74 (234) | 44 | 61 | 68 % | 69 % / 54 % |
| `v127_a_final_46019k` | 80 / 91 / 75 (**246**) | 43 | 70 | 72 % | 74 % / 56 % |
| parent `v126_fric2_8000k` | 52 / 81 / 85 (218) | 40 | 50 | 68 % | 74 % / 49 % |
| `v127_b_40000k` | 42 / 81 / 83 (206) | 34 | 57 | 68 % | 70 % / 54 % |
| `v127_b_final_46336k` | 31 / 69 / 86 (186) | 39 | 42 | 63 % | 65 % / 48 % |

- **The +12 of `v127_a_16000k` on the ranking seeds shrinks to +9 of 192 on fresh seeds.** Most of it was the best-of-12 selection effect. Pooled over 288 starts: 113 vs 92 full, push survival 74 % vs 68 %.
- **The A walkers' clean and weak-hip gains hold on fresh seeds:** +23 to +25 of 288 clean, +7 to +8 of 48 weak. These are the solid result.
- **B does not beat its parent on fresh seeds.**

### Pi bundles (`pi_v127`)
- **Exported:** `v127_a_16000k`, `v127_a_40000k`, `v127_a_final_46019k`, `v127_b_40000k`, `v127_b_final_46336k`.
- **Parity at the band centre** (A mu 1.35, B mu 1.75): **7/7 PASS** for all five (`results/parity_v127/`).
- **Installer dry run** (scratch fake Pi homes):
  - fresh, and with V124 + V126 installed: 5/5 self-tests PASS;
  - a home with a modified launcher: REFUSED;
  - a second install: REFUSED.
- **Desktop folder `BlueBot_V127_recovery_20261219`:**
  - zip `bluebot_v127_recovery_20261219.zip` (sha256 1f024675…; contents identical to the dry-run zip) with its `.sha256`;
  - `COMMANDS_V127.md`, `REPORT_V127.md`, `tables_v127.md`;
  - `videos/` (4 mp4).

### Videos (`videos/`, seed 13,000,000, mu 1.5)
- `v127_A_clean`, `v127_A_disturbed`, `v127_B_clean`, `v127_B_disturbed`: parent · best · final.
- A disturbed: the parent and 16000k survive push, trip and slip; the final is tipped by the push.
- B disturbed: all three fall.

### Recommendation (REPORT_V127.md)
1. **`v127_a_16000k` first.**
2. **`v127_a_final_46019k` second.**
3. **The parent `v126_fric1_8000k` as the same-day comparison.**
4. **`v127_b_40000k` only if the A walkers tip after 2–3 s** (grippier floor).
5. The rest for completeness.

Next for recovery: restart with more exploration (log_std bump + entropy bonus), an explicit back-upright reward, or a teacher with privileged push information.
