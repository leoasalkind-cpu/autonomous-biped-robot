# V130: "more stable no matter what happens" (12-19 16:38 → 22:38), reviews

Everything is simulation on the Mac. Nothing goes to the Pi.

## Request (user, 12-19 ~16:30)
> The battery needs more time to charge. In the meantime run another model where you can try to make it more stable no matter what happens. Call it V130 and take it from the best so far of the new ones.

## Parent
**`v127_a_16000k`.** It is the best of the new walkers in simulation (V127 report and fresh-seed re-test):

| Measure | Parent `v126_fric1_8000k` | `v127_a_16000k` |
|---|---|---|
| Clean walking, mu 1.0 / 1.5 / 2.0 (of 288) | 221 | 244 |
| Weak hip (of 48) | 36 | 44 |
| Fixed disturbance test (of 192) | 64 | 73 |

It is not yet floor-tested: the Pi's servo bus had no power and then no USB link today.

## What V127 taught us
- Recovery from pushes and trips barely improved in 40M steps. Survival at a fixed strength stayed flat.
- **Best explanation:** the policy no longer explores (log_std −2.52, std 0.08, entropy bonus 0). The only recovery signal was "did not fall".
- A global pitch cost (k_tilt 5) hurt normal walking.
- Easier and sparser disturbances (V127 after 19M) kept normal walking but did not help recovery, so V130 uses V127's original settings as at 16M.

## The two runs (6 h each, 4 environments, lr 1.5e-4, from `v127_a_16000k`)
Both runs:
- **Settings:** the V127 settings at 16M (`cfg_hist` v127_a @ 16M):
  - disturbances in 70 % of episodes (push 45 % / trip 35 % / slip 10 % / sag 10 %), one every 1.5–3 s;
  - adaptive strength, aiming at 60–85 % survived;
  - 0.8 s of recovery freedom;
  - friction band mu 0.9–1.8;
  - weak right hip in 65 % of episodes;
  - fall cost 30, lead 0.03, top speed 0.53.
- **Exploration (new):** log_std +0.4 at the start (−2.57 → −2.17, std 0.08 → 0.11), entropy bonus 0.001, log_std capped at −1.8 (std 0.17). The cap and the bonus are hot-reloadable (`ppo_log_std_max`, `ppo_ent_coef`).

| Run | Extra | PID |
|---|---|---|
| `v130_a` | exploration only (the clean test of "is exploration the blocker?") | 7639 |
| `v130_b` | exploration + **back-to-walk reward** | 7640 |

The back-to-walk reward (`imit130.py`) has two parts:
- **One-off bonus `k_back` = 2:** paid 1 s after each disturbance if the robot is back in band. The band is judged on the mean over the last 0.3 s:
  - lean within 10° of the reference;
  - roll within 10°;
  - roll/pitch rate ≤ 2.4 rad/s;
  - speed ≥ 60 % of the plan.
- **Dense term `k_up_rec` = 0.1 per tick:** during the 0.8 s recovery window, × exp(−(tilt/10°)²), where tilt = lean error + roll.

**Calibration (16:55):** single instants failed about 75 % of the time even in undisturbed walking, so the check uses 0.3 s means. With these thresholds, undisturbed walking passes 93 % (86 % during the startup). Run A records the same check with reward 0, for comparison.

- **Smoke tests:** `v130_smoke` (strict thresholds) and `v130_smoke2` (calibrated thresholds), 50k steps each. All fields work.
- **caffeinate:** PID 7641, 7.5 h.
- **Orchestrator** `orchestrate_v130.py` (PID 7642) waits for both runs, then:
  - **Ranking:** evaluates the parent, every 4M checkpoint and both finals on clean walking (mu 1.0 / 1.5 / 2.0, n 96), weak hip (n 48) and the fixed disturbance test (n 96). Score = 0.4 clean + 0.2 weak + 0.4 disturbance test, end speed ≥ 0.40. Output: `results/final_selection.md`.
  - **Confirmation on fresh seeds** (13,000,000): parent vs each run's best and final, with the disturbance test at n 192. Output: `results/confirm_fresh.md`, then `results/final.done`.

### 16:45 — first reload
- Both runs: `ppo_log_std_max` −1.8 and `ppo_ent_coef` 0.001 loaded (the cap is only read on reload).
- Run A's back-check thresholds aligned with B's (statistic only; A's reward stays 0).
- Both reloaded at 300k. Backups: `runs/v130_{a,b}/reward_cfg_before_1645.json`.

### Startup (first 200k steps)
- About 1,250 steps/s per run, so about 27M steps each by 22:38.
- The level climbs 0.37 → 0.57 as in V127.
- Back-in-band share: B 0.85–0.93; A 0.53 (old strict thresholds before the reload).

### Scheduled checks (session crons)
- 17:41: 1 h health check.
- 19:43: review #1 (fresh-seed eval of the newest checkpoints vs the parent).
- 21:43: review #2 (and prepare pi_v130 + video_v130).
- 22:47: end of training.
- 23:27: wrap-up (bundles, Desktop `BlueBot_V130_stable_20261219`, videos, report).

## 17:41 — 1-hour health check (no change)

### Health
- **Processes:** all four alive (7639, 7640, 7641, 7642; the orchestrator is waiting).
- **Speed:** 1,270–1,380 steps/s per run (A 5.1M, B 4.9M steps).
- **Checkpoints:** 2000k and 4000k written for both runs.
- **Reloads:** only the planned one at 300k. No errors.

### Training log vs V127's first hours (same parent family, same disturbance settings; mean per window)

| Run | Steps | Clean completion | Disturbed completion | Level | Survived | Push | Trip | Back in band | End speed | Weak hip | log_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V127 A | 4–6M | 0.66 | 0.22 | 0.72 | 0.73 | 0.69 | 0.70 | – | 0.45 | 0.35 | −2.76 |
| V130 A | 0–1M | 0.67 | 0.30 | 0.65 | 0.77 | 0.74 | 0.75 | 0.75 | 0.44 | 0.39 | −2.16 |
| V130 A | 4–6M | 0.72 | 0.22 | **0.74** | 0.73 | 0.70 | 0.68 | 0.87 | 0.45 | 0.37 | −2.08 |
| V130 B | 0–1M | 0.68 | 0.31 | 0.65 | 0.77 | 0.73 | 0.77 | 0.87 | 0.44 | 0.39 | −2.16 |
| V130 B | 4–6M | 0.66 | 0.22 | 0.72 | 0.73 | 0.69 | 0.67 | 0.86 | 0.45 | 0.34 | −2.07 |

### Reading
- **Same pattern as V127's first hour.** The level climbed to about 0.72–0.74, where 73 % of disturbances are survived, and stays there.
- **A's level is slightly ahead** (0.74 vs V127's 0.72 at the same step). This is within the noise of 1 h.
- **Normal walking held up despite the extra exploration:** A 0.72, B 0.66 (V127 0.66). Speed is unchanged (0.45).
- **log_std is rising** −2.16 → −2.08 under the entropy bonus. At this pace it reaches the −1.8 cap in about 15M steps (~3 h).
- **"Back in band" at 1 s after a disturbance is the same in both runs (0.86–0.87).** B's bonus has not changed behaviour yet; expected after 1 h.

### Decision
No change. Nothing is broken; it is too early to judge recovery. At 19:43, the newest checkpoints go on the fresh-seed tests against `v127_a_16000k`.

## 19:43 — review #1 (no change)

### Health
- **Processes:** all four alive (7639, 7640, 7641, 7642; the orchestrator is waiting).
- **Steps:** A 14.7M, B 14.4M at 1,240–1,380 steps/s. Checkpoints up to 14000k.
- **Reloads and errors:** no reload since 300k, no errors.

### Fresh-seed tests (seed0 13,000,000, n 96, self pace, trained lead; `results/eval/r1_*`, `r1b_*`)
The parent was re-run through `eval_v130.py` and reproduces its V127 fresh numbers exactly (37/96, 144/195, 79, 76), so the rows compare like for like.

| Walker | Disturbance test: full runs (of 96) | Disturbances survived | Push | Trip | Clean mu 1.0 | Clean mu 2.0 | Clean total (of 192) | End speed |
|---|---|---|---|---|---|---|---|---|
| parent `v127_a_16000k` | 37 | 144/195 (74 %) | 68/90 (76 %) | 39/66 (59 %) | 79 | 76 | 155 | 0.46 |
| `v130_a_10000k` | 42 | 161/213 (76 %) | 72/94 | 47/72 (65 %) | 82 | 83 | **165** | 0.46–0.48 |
| `v130_a_12000k` | 45 | 162/208 (78 %) | 71/92 | 46/70 (66 %) | 78 | 82 | 160 | 0.45 |
| `v130_a_14000k` | **47** | **173/217 (80 %)** | **76/94 (81 %)** | **50/74 (68 %)** | 77 | 73 | 150 | 0.45–0.47 |
| `v130_b_10000k` | 39 | 153/205 (75 %) | 72/91 | 42/72 (58 %) | 66 | 75 | 141 | 0.45–0.48 |
| `v130_b_12000k` | 39 | 154/207 (74 %) | 69/93 | 45/69 (65 %) | 80 | 74 | 154 | 0.43–0.45 |
| `v130_b_14000k` | 45 | 162/209 (78 %) | 71/92 | 46/71 (65 %) | 74 | **90** | **164** | 0.45 |

Noise level: with 96 runs, one figure moves by about ±5 between seed sets.

### Training log (mean per window; V127 A at the same steps for comparison)

| Run | Steps | Clean completion | Level | Survived | Push | Trip | Back in band | End speed | log_std |
|---|---|---|---|---|---|---|---|---|---|
| V127 A | 12–14.7M | 0.73 | 0.76 | 0.73 | 0.70 | 0.67 | – | 0.44 | −2.61 |
| V130 A | 8–10M | 0.66 | 0.74 | 0.74 | 0.69 | 0.72 | 0.87 | 0.43 | −2.00 |
| V130 A | 12–14.7M | 0.63 (last 1M 0.60) | 0.72 (last 1M 0.68) | 0.73 | 0.69 | 0.70 | 0.88 | 0.43 | −1.91 |
| V130 B | 8–10M | 0.72 | 0.78 | 0.73 | 0.69 | 0.68 | 0.87 | 0.43 | −1.97 |
| V130 B | 12–14.7M | 0.71 | 0.75 | 0.73 | 0.69 | 0.69 | 0.87 | 0.43 | −1.88 |

### Reading
- **Recovery is improving, which V127 never did.** Run A (exploration only) rises steadily on the disturbance test: 37 → 42 → 45 → 47 full runs of 96 at 10 / 12 / 14M. Trips survived go from 59 % to 68 %, pushes from 76 % to 81 %. V127's whole 40M-step run gained only about +5 of 96 on this test.
- **Run B catches up at 14M** (45 of 96). Its back-to-walk bonus shows no extra effect so far: the back-in-band share is the same as A's (0.87 vs 0.88), and A recovers at least as well. So the exploration is what helps.
- **Normal walking is not clearly lost yet**, but A is trending down:
  - deterministic clean total 165 → 160 → 150 of 192 (parent 155);
  - training clean completion 0.71 → 0.60 as its noise grows.
  - B holds (164 at 14M; mu 2.0 is 90 of 96, the best yet; mu 1.0 is 74 vs 79).
- **Speed is unchanged:** 0.43–0.48 sim, above the 0.40 floor.
- **log_std:** A −1.89, B −1.86. The −1.8 cap (std 0.165) will bind within about 1 h, which stops the noise growing further.

### Decision: no change
- **Recovery is moving in the intended direction in both runs**, and normal walking and speed are still within noise of the parent.
- **A reload now would muddy the A/B comparison**, and the log_std cap already limits how far the noise can rise.
- **Watch at 21:43:** if A's deterministic clean total drops more than about 10 below the parent (under 145 of 192) while recovery stops rising, freeze A's noise (lower `ppo_log_std_max` to its current value and set `ppo_ent_coef` 0, backup first).
- **The orchestrator ranks every 4M checkpoint** (12M, 16M, 20M, 24M, final). The odd 2M checkpoints (for example `v130_a_14000k`, the best on the disturbance test today) can be added at the wrap-up if the 4M picks look worse.

## 21:43 — review #2 (no change); wrap-up tools ready

### Health
- **Processes:** all alive (7639, 7640, 7641, 7642).
- **Steps:** A 23.4M, B 23.2M at 1,220–1,320 steps/s. Checkpoints up to 22000k.
- **Reloads and errors:** no reload since 300k, no errors.
- **log_std** has reached the −1.80 cap in both runs.

### Fresh-seed tests (seed0 13,000,000, n 96; `results/eval/r2_*`, earlier rows from `r1_*` / `r1b_*`)

| Walker | Disturbance test full (of 96) | Trips survived | Clean mu 1.0 | Clean mu 2.0 | Clean total (of 192) | End speed |
|---|---|---|---|---|---|---|
| parent `v127_a_16000k` | 37 | 59 % | 79 | 76 | 155 | 0.46 |
| `v130_a_10000k` / 12M / 14M | 42 / 45 / 47 | 65 / 66 / 68 % | 82 / 78 / 77 | 83 / 82 / 73 | 165 / 160 / 150 | 0.45–0.48 |
| `v130_a_18000k` | 40 | 63 % | 74 | 80 | 154 | 0.43–0.45 |
| `v130_a_22000k` | **48** | **71 %** | 80 | 73 | 153 | 0.46–0.48 |
| `v130_b_10000k` / 12M / 14M | 39 / 39 / 45 | 58 / 65 / 65 % | 66 / 80 / 74 | 75 / 74 / 90 | 141 / 154 / 164 | 0.43–0.48 |
| `v130_b_18000k` | 44 | 66 % | 81 | 88 | **169** | 0.41–0.43 |
| `v130_b_22000k` | 45 | 64 % | 80 | 84 | 164 | 0.43–0.44 |

### Training log (mean per 4M window)

| Run | Steps | Clean completion | Level | Survived | Back in band | End speed | log_std |
|---|---|---|---|---|---|---|---|
| V130 A | 12–16M | 0.63 | 0.72 | 0.74 | 0.88 | 0.43 | −1.89 |
| V130 A | 20–24M | 0.65 | 0.73 | 0.73 | 0.88 | 0.44 | −1.80 |
| V130 B | 12–16M | 0.70 | 0.75 | 0.73 | 0.86 | 0.43 | −1.86 |
| V130 B | 20–24M | 0.72 | 0.77 | 0.73 | 0.86 | **0.40** | −1.80 |

(V127's later windows are not comparable: its settings changed at 19M.)

### Reading
- **The recovery gain holds but has levelled off.** Both runs finish 40–48 disturbance tests of 96 against the parent's 37 (+7 to +11). The noise is about ±5, so after 14M the rise has stopped.
- **Run A is the best at recovering:** 48 of 96 at 22M, with 71 % of trips survived (parent 59 %). Its clean walking stays at the parent's level (153–154 of 192 vs 155), so the 19:43 rule (freeze A's noise below 145) is not triggered.
- **Run B is now the best all-rounder:** clean 164–169 of 192 (+9 to +14), mu 2.0 84–88 of 96, disturbance test 44–45.
  - **But it is slower:** 0.41–0.44 m/s sim in the tests, and its training end speed has drifted from 0.45 to 0.40, right at the floor.
- **Exploration capped without harm:** the noise is at the cap (std 0.165) and nothing destabilised.

### Decision: no change
- **50 minutes of training remain**, too little for a reload to matter.
- **The orchestrator's ranking applies the 0.40 m/s floor**, so a B checkpoint that slows further is not picked.
- **V131's parent rule** (at least +10 of 192 on the fresh-seed disturbance test) will decide between A, B and the V127 parent at about 22:55.

### Wrap-up tools (built and tested)
- **`pi_v130/`** = copy of `pi_v127` on imit130 + V130 `cfg_hist`:
  - `export_v130.py` (source adds k_back / k_up_rec / ppo_* settings);
  - `test_v130_vs_sim.py` (band centre mu 1.35);
  - `build_package_v130.py` (ROOT `bluebot_v130_stable_20261219`, Desktop `BlueBot_V130_stable_20261219`, env `V130_PKG_DIR`);
  - `install_v130.sh` (add-only).
- **Dry run on `v130_a_22000k` / `v130_b_22000k`:**
  - parity 7/7 PASS for both at mu 1.35;
  - installer in fake Pi homes:
    - fresh home: installed, 2/2 self-tests PASS;
    - home with V124–V127 installed: installed, 2/2 PASS;
    - modified launcher: REFUSED;
    - second install: REFUSED.
  - The dry-run exports are parked in `pi_v130/dryrun_2150`; the walker folder is empty for the wrap-up.
- **`video_v130.py`** = `video_v127.py` on imit130 + eval_v130 (same layout, `--pert std`, `--pert-cols`). Import checked.

## 22:47 — end of training
- **Both trainers ended normally at 22:38** after 6.0 h: finals `v130_a_final_27644k` and `v130_b_final_27464k`; `results/v130_{a,b}_train.done` written.
- **Orchestrator 7642 started the final evaluation at 22:38:** 15 checkpoints (parent + 6 × 4M + final per run), about 3 min per test.
  - Done by 22:47: clean mu 1.0 / 1.5 / 2.0. Weak hip running.
  - Next: the disturbance test, then the fresh-seed confirmation.
  - `final.done` expected about 23:00.
- **caffeinate 7641 runs until about 00:08**, after the orchestrator ends, so no extra caffeinate is needed. V131 starts its own caffeinate.
- **V131 launcher 13622 is still waiting for `final.done`.**

### Last hours of the training logs (4M windows)

| Run | Steps | Clean completion | Level | Survived | Trips survived | End speed | log_std |
|---|---|---|---|---|---|---|---|
| A | 20–24M | 0.65 | 0.73 | 0.73 | 0.69 | 0.44 | −1.80 |
| A | 24–27.6M | 0.67 | **0.76** | 0.73 | 0.70 | 0.44 | −1.80 |
| B | 20–24M | 0.71 | 0.77 | 0.73 | 0.70 | 0.40 | −1.80 |
| B | 24–27.5M | 0.69 | 0.77 | 0.73 | 0.70 | **0.39** | −1.80 |

- **A:** the disturbance strength crept up (0.73 → 0.76) at the same 73 % survival, a small late recovery gain. Clean walking and speed are steady.
- **B:** the speed kept falling (0.39 in training). Its final may miss the 0.40 m/s floor in the ranking. B's mid-run checkpoints (14–18M) were its best in the fresh-seed tests.

## 23:27–23:35 — wrap-up DONE
- **Final evaluation:** `results/final.done` at 22:55.
  - Ranking (`final_selection.md`): best A = `v130_a_24000k` (score 0.685), best B = `v130_b_20000k` (0.692; `v130_b_24000k` scored 0.701 but is under the 0.40 m/s floor).
  - Fresh-seed confirmation: `confirm_fresh.md`.
- **Tables (`results/tables_v130.md`, ranking + fresh combined):**
  - normal walking (of 576): parent 472, b_20000k 515, a_24000k 496, finals 486 / 473;
  - disturbance test (of 288): 113 vs 128–131;
  - trips survived 61 % vs 64–66 %;
  - startup falls 35 vs 15–28.
  - **Honest reading:** the recovery gain shows on the fresh seeds (73 → 86–92 of 192) and barely on the ranking seeds (40 → 31–45 of 96). Combined it is +15 to +18 of 288. The mid-run reviews (fresh seeds only) overstated it.
  - The back-to-walk bonus did not help recovery. Run B's gain is normal-walking reliability, at lower speed (0.415; final 0.388).
- **Bundles:** `v130_a_24000k`, `v130_a_final_27644k`, `v130_b_20000k`, `v130_b_final_27464k`.
  - Parity 7/7 PASS at mu 1.35 for all four.
  - Installer dry run on the Desktop zip (`scratchpad/v130_final_dry`):
    - home without the launcher: added, 4/4 self-tests PASS;
    - home with V124 / V126 / V127: identical, 4/4 PASS;
    - modified launcher: REFUSED;
    - repeat: REFUSED.
- **Videos (seed 13,000,000, mu 1.5):** `v130_A_clean`, `v130_A_disturbed`, `v130_B_clean`, `v130_B_disturbed` (frames checked: usual layout + slow-motion launch). This start favours the parent: `v130_a_24000k` startup break at 2.1 s, both bests tip after the push.
- **Desktop `BlueBot_V130_stable_20261219`:** zip e410c45e…, sha256, COMMANDS_V130.md (servo link + about 12 V check, rehearsal gate, one command per block), REPORT_V130.md, tables_v130.md, 4 videos.
- **Floor order:** `v130_b_20000k` → `v130_a_24000k` → parent `v127_a_16000k` → finals.
- **V131 contention:** V131 ran at about 700 steps/s during rendering (about 940 otherwise); all V131 processes are alive.
