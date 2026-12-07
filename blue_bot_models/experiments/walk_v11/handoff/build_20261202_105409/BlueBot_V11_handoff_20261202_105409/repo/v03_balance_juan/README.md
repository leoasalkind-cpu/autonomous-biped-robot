# V03 Balance-Aware Juan - pilot (prepared, NOT trained)

Version: **V03-pilot-1** (2026-11-22).

Code lives in `v03_balance_juan/`. The pilot runs go to `runs_v2/v03_<arm>_pilot/`, using the same layout as every existing run (see "Versioning" below).

All diagnoses are **evaluation only**: no policy was updated.

## 1. Root cause (evidence: `results/diag_*.json`, `runs_v2/ss10m_juan500k/review/final_rows.json`)

| # | Finding | Evidence | Status |
|---|---|---|---|
| R1 | **Juan-family walking failures are hard foot impacts.** A 'broke' termination is a filtered impact above 3 body weights (BW). It caused 23 of Juan 500K's 57 failures and 29 of the new 400K's 55. Goal V2 had 0 of 35. Under stiff/slow servos, 7 of Juan 500K's 9 failures were impacts, mostly after 6 s. Every 'broke' is an impact: none came from joint overspeed or leg collision. | locked final set; `diag_failures.py` (20 seeds × 4 cells) | measured (sim) |
| R2 | **Juan lands harder.** Median touchdown impact: 1.76 BW (Juan) vs 1.50 BW (Goal V2). With stiff/slow servos, touchdowns above 2.5 BW rise to 7.5% vs 0.4%, and the sole hits the ground faster (288 vs 262 mm/s). Juan's double support is 41 ms per transition (Goal V2: 53 ms), shorter than the 65–110 ms servo delay. | `diag_mechanism.py` | measured (sim) |
| R3 | **The stiff/slow test lies outside the training distribution.** Stiffness is drawn independently for each servo, so the episode-average stiffness never exceeded 1.00× in 400 training resets (95th percentile 0.95×), and "stiff and slow together" never occurred. The test applies a correlated ×1.15 stiffness with 80 ms dead time. | `preflight` of SS10M, sampling study | measured |
| R4 | **No proportional balance feedback at startup.** For a 1° torso pitch, both policies change their action by only 0.09°. For a 20°/s pitch rate they change it by about 0.9°. With a 60 ms observation history and a random ±2.5° IMU mounting offset, absolute pitch cannot be separated from a real lean, so ignoring it is rational. The result is a fixed, pre-emptive lunge. It is the same in both policies, so it is architectural, not a matter of reward or training time. | `diag_mechanism.py` | measured (sim) |
| R5 | **Reference tweaks alone do not fix it.** Deeper crouch (11 / 12.8 mm) or longer double support (swing fraction 0.40 / 0.38) give no gain under stiff/slow servos (peak impact about 2.8 BW, same unsafe rate) and slow the walk. | `diag_crouch.py`, `diag_swing.py` | zero-shot only (untrained) |
| R6 | **Goal V2's and Juan's failure types differ.** Goal V2 fails mainly at startup (19 of 35 failures within 2 s; tilt). Juan 500K fails mainly while walking (43 of 57 after 2 s; impacts and heading). | locked final set | measured |

**Conclusion.** Reward changes alone are unlikely to be enough:
- the stiff/slow failures come from missing training data (R3);
- the startup lunge comes from missing observability (R4);
- the existing reward already penalises impacts above 1.5 BW (weight 2) and terminates at 3 BW.

The pilot therefore tests a training-distribution change and an observation change, and includes a control arm that isolates the observation change.

## 2. Training changes (`v03_env.py`, `v03_surgery.py`)

- **Actuator robustness (all arms).**
  - Stiffness: an episode-wide, correlated factor of 0.85–1.30× on top of the per-servo spread.
  - Stiff-and-slow corner: 30% of training episodes use stiffness 1.05–1.30× with 55–70 ms bus dead time. Backfall episodes keep their fitted values, so the effective share is about 20–25%.
  - Dead time never exceeds 70 ms, which is consistent with the measured 70–100 ms effective delay. The 80 ms evaluation cell stays a pure stress test.
- **Balance-aware startup (all arms).**
  - CoM −35..+25 mm and ankle lean ±2°.
  - A ±12°/s initial pitch-rate kick in 50% of episodes.
  - Goal SU startup terms with the sagittal caps, plus the foot-edge term, ramped in over 150k steps.
  - No V3.1 or pace (speed) terms in the pilot.
- **Attitude observation (arms `att_*`).** Three new actor inputs after the original 106:
  - pitch change since the start, in degrees ÷ 5;
  - roll change since the start, in degrees ÷ 5;
  - a startup timer, min(t, 2 s) ÷ 2.

  The random IMU offset cancels out (verified). They are added with **zero weights**, so the actions are identical at initialisation (verified: 0.0 action difference, exact mirror symmetry). On the robot, the start attitude is the mean IMU gravity during the pre-PPO hold. The deployed controller would need these three inputs; that is not implemented, since nothing is deployed.
- **Not changed.** Juan reference (9 mm crouch, timing), Goal V2 reward and stop rules (15° tilt, 3 BW impact), joint limits, −19.8° ankle floor, conservative PPO (lr 3e-5, clip 0.1, target KL 0.01, init std 0.08, 40,960-step critic warm-up), and the PPO-health stop.
- **Separate startup controller: not now.** Juan's dominant failure is walking impacts (R6), which a startup controller would not touch. A controller switch would also add a hand-over transient on hardware. If the attitude arm fixes walking but not startup, a separately trained startup controller is the next step.
- **Recurrent policy: not now.** It cannot start from the existing weights, and the Pi's NumPy actor would need a recurrent implementation. The attitude inputs supply the missing long-horizon information (start attitude) explicitly.

## 3. Pilot arms (identical environment, budget and seeds)

| arm | observation | initialisation | answers |
|---|---|---|---|
| `att_j500` | 140 (attitude) | Juan 500K | main candidate: faster gait + robustness |
| `att_v2` | 140 (attitude) | Goal V2 weights (on the Juan reference) | does the safer starting point help? |
| `base_j500` | 137 (original) | Juan 500K | control: is the distribution / reward change alone enough? |

Settings for every arm:
- **Budget:** 500k new steps each (the allowed range is 50k–1M).
- **Checkpoints:** every 50k, each with its VecNormalize, curriculum and config files.
- **Guard:** at every checkpoint, on the `V03_QUICK` seeds, against Juan 500K and Goal V2. The run stops after two consecutive checkpoints with all-cell unsafe above the baselines + 0.25, forward progress below 0.6× Juan 500K, or 1 m success below Juan 500K − 0.4; or on a NaN or a PPO-health failure.
- **Seed sets** (`v03_eval.py`):
  - `V03_QUICK` 2.10M: the guard;
  - `V03_GATE` 2.50M: checkpoint selection;
  - `V03_FINAL` 2.60M: **locked**, used once after training;
  - 2.20M / 2.30M: retired (used to test the review script on untrained mock runs).

  None of these overlaps the SS10M sets or the earlier final sets.
- **13 cells:** measured shell / CAD mass, CoM +15 / +22 / −15 mm, stiff_slow, stiff_only, slow_only, low friction, lean forward / backward, backfall, and the stand-walk-stop sequence.

**Advance to speed optimisation** (`v03_eval.advance_decision`, on the locked set; never relaxed to pass) requires all of:
- all-cell unsafe ≤ Juan 500K − 0.05 **and** ≤ Goal V2 + 0.03;
- stiff/slow unsafe ≤ Juan 500K − 0.15 **and** ≤ Goal V2 + 0.10;
- startup (≤ 2 s) failures ≤ the best baseline + 0.01;
- time to 1 m ≤ Juan 500K + 1.0 s;
- forward progress ≥ 0.9× Juan 500K.

## 4. What was verified without training

- **`v03_preflight.py`: 18 checks, all pass.**
  - Sources, processes, disk, and new run directories.
  - Environment chain and the unchanged safety constants.
  - Randomization: average stiffness 95th percentile 1.12×, maximum 1.26×, 36% of episodes at ≥ 0.95×; the corner is present; dead time stays within 70 ms; kicks; CoM and mass ranges.
  - Attitude inputs: zero at the start, they follow a real rotation, and they cancel the IMU offset.
  - Surgery: identical actions and values, exact mirror symmetry, zero but trainable new weights.
  - Evaluator end to end: the untrained extended model reproduces Juan 500K exactly in all 13 cells.
  - Guard and advance rules.
- **`v03_train.py --dry-run`, all three arms: DRY RUN OK.** This builds the real environments, surgery, VecNormalize and PPO object, then stops before `model.learn`.
- **`v03_post.py`** was tested end to end on untrained mock runs.

## 5. Commands (run them yourself; nothing here starts automatically)

All from `cd ~/Downloads/blue_bot_rl_mac`.

```bash
# A. preflight (no training, ~20 s) and dry runs (no training, ~1 min)
.venv/bin/python v03_balance_juan/v03_preflight.py --out /tmp/v03_preflight
for arm in att_j500 att_v2 base_j500; do .venv/bin/python v03_balance_juan/v03_train.py --arm $arm --run-dir /tmp/v03_dry_$arm --dry-run | tail -1; done

# B. the three pilots, ONE AT A TIME (about 6-10 min each at 500k steps on this Mac)
.venv/bin/python v03_balance_juan/v03_train.py --arm att_j500  --run-dir runs_v2/v03_att_j500_pilot  --timesteps 500000 | tee runs_v2/v03_att_j500_pilot.log
.venv/bin/python v03_balance_juan/v03_train.py --arm att_v2    --run-dir runs_v2/v03_att_v2_pilot    --timesteps 500000 | tee runs_v2/v03_att_v2_pilot.log
.venv/bin/python v03_balance_juan/v03_train.py --arm base_j500 --run-dir runs_v2/v03_base_j500_pilot --timesteps 500000 | tee runs_v2/v03_base_j500_pilot.log

# or all three in sequence, surviving a closed terminal and keeping the Mac awake:
nohup caffeinate -i -m -s /bin/bash -c 'for arm in att_j500 att_v2 base_j500; do .venv/bin/python v03_balance_juan/v03_train.py --arm $arm --run-dir runs_v2/v03_${arm}_pilot --timesteps 500000; done; .venv/bin/python v03_balance_juan/v03_post.py runs_v2/v03_att_j500_pilot runs_v2/v03_att_v2_pilot runs_v2/v03_base_j500_pilot' > runs_v2/v03_pilots.log 2>&1 &
echo $! > runs_v2/v03_pilots.pid

# C. progress (guard line per 50k checkpoint) / stop a run
grep -h "V03 guard\|STOPPING\|saved" runs_v2/v03_*pilot*.log | tail -20
pkill -f "v03_train.py --arm"

# D. comparison + locked final evaluation (no training, ~15 min) -> v03_balance_juan/results/pilot_review_<time>/REVIEW.md
.venv/bin/python v03_balance_juan/v03_post.py runs_v2/v03_att_j500_pilot runs_v2/v03_att_v2_pilot runs_v2/v03_base_j500_pilot

# E. watch the best pilot checkpoint against Goal V2 / Juan 500K (no training)
.venv/bin/python ss10m_exp/ss_video.py runs_v2/v03_att_j500_pilot checkpoint_XXXk --out comparisons/v03_att_j500_video   # base-arch runs only
```

**Note on E.** The current video tool loads policies through Goal V2's 137-input environment, so it works for the `base_j500` arm. The attitude arms need the 140-input loader. I'll add that to the video tool once you have a pilot you want to watch.

## Versioning

Each pilot directory follows the existing `runs_v2/` convention:
- `config_v2.json`, `command_<time>.json`, `run_info_<time>.json` (arm, architecture, initialisation, source checkpoint, PPO settings, V03 parameters, observation size);
- `checkpoints/checkpoint_<k>k{.zip,_vecnormalize.pkl,_curriculum.json,_config.json}`;
- `metrics.csv`, `ppo_health.csv`, `v03_state.json`, `DONE.json`.

Protected runs (Goal V2, Juan 50M, the JI pilots, SS10M) are refused as run directories, and an existing non-empty run directory is never overwritten.
