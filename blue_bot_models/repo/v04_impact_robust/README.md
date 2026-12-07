# V04 Impact-Aware Robust Walking (prepared, NOT trained)

Version **V04-1** (2026-11-22). Registry entry: `model_registry/V04_impact_robust.json`.

All analysis below is **evaluation only**: no policy was updated. Simulation only; nothing is deployed.

## 1. V03 analysis

Source: `v03_balance_juan/results/pilot_review_20261122_012546`, locked V03_FINAL set: 390 episodes per policy, identical seeds. Numbers are in `results/v03_analysis.json`.

| | Goal V2 | Juan 500K | att_j500 (300k) | att_v2 (500k) | base_j500 (50k) |
|---|---|---|---|---|---|
| all-cell unsafe | **0.131** | 0.213 | 0.244 | 0.185 | 0.208 |
| stiff/slow unsafe (30 episodes) | **0.133** | 0.400 | 0.533 | 0.367 | 0.333 |
| 3 BW impact stops ('broke') | **1** | 40 | 53 | 37 | 42 |
| late (> 2 s) unsafe | **0.059** | 0.141 | 0.167 | 0.126 | 0.131 |
| startup (≤ 2 s) unsafe | 0.072 | 0.072 | 0.077 | **0.059** | 0.077 |
| time to 1 m (s) | 17.3 | 14.8 | 14.9 | 14.7 | 15.0 |

**Paired differences in all-cell unsafe** (same episodes, 95% CI):

| arm | vs Goal V2 | vs Juan 500K |
|---|---|---|
| att_j500 | +0.113 ± 0.037 | +0.031 ± 0.028 |
| att_v2 | +0.054 ± 0.032 | −0.028 ± 0.030 |
| base_j500 | +0.077 ± 0.035 | −0.005 ± 0.020 |

**Findings:**
- **Full-walk unsafe.** No arm significantly reduced it compared with Juan 500K; att_j500 made it worse. Every arm is significantly less safe than Goal V2. att_v2 has the best selection score, but it is still +0.054 less safe than Goal V2, so it is *not* safe.
- **Stiff/slow servos.** No arm improved significantly; the stiff/slow cell has only 30 episodes, giving CIs of about ±0.15. att_j500 got worse (+0.13 vs Juan 500K, CI excludes 0).
- **Hard foot landings are still the dominant problem.** 3 BW impact stops are 37–53 of each Juan-gait arm's 72–95 failures, and 35–51 of their late failures. Goal V2 had 1.

  att_v2 (Goal V2 *weights* on the Juan *gait*) picked up 37 impact stops. **The impacts come with the Juan gait, not with the starting weights.**
- **The three attitude inputs did nothing.** Their weights grew to only about 1% of a normal input's (column norm 0.01–0.02 vs 1.52). Their normaliser variance stayed near 1.0, because the extended normaliser started with the parent's huge sample count. Startup pitch is unchanged: forward pitch 5.50° vs 5.47°.
- **Why the selection gates failed.**
  - The attitude arm's only lever stayed unused.
  - Training was startup-heavy: 40% of episodes were 4 s startup episodes, and only 34% of training steps came after 6 s, which is where Juan's impact stops occur.
  - The existing impact penalty is not a discriminator (§2).
  - The in-training guard used 2 seeds per cell. Per-cell unsafe could only be 0, 0.5 or 1, so checkpoint scores moved on single episodes. That is why base_j500's "best" was its 50k checkpoint, and att_j500 was flagged (no candidate safer than Juan 500K on V03_GATE).
- **The "Mean of empty slice" warning is harmless.** It comes from the per-cell `np.nanmean` over two fields that are NaN by design: `stand_drift_mm` outside the sequence cell, and `time_to_1m_s` inside it. No aggregate, guard, selection or gate value uses them; I checked every NaN in `review.json`. V04's summary silences exactly that message.

## 2. Touchdown study: what separates good from bad landings

The study script is `diag_touchdown.py`.
- **Data:** 9,302 touchdowns (Goal V2, Juan 500K, V03 att_v2; nominal, stiff/slow and slow), plus 18,111 more and all 36 3 BW stops from 240 longer Juan-family episodes.
- **Method:** forces are read at physics rate through a read-only wrapper.
- **Label:** a "hard" touchdown has a 5 ms filtered peak above 2.5 BW, the precursor of the 3 BW stop. Hard touchdowns are 20× more frequent than stops.

**Mechanism.** All 36 stops happened **on the landing foot, 12–38 ms after touchdown, while the trailing foot was already unloading** (below 0.3 BW; fully unloaded in 11 of them). The body's weight transfers onto a foot that is still in its impact transient.

| signal (computed at each touchdown) | AUC hard vs good | evidence | used? |
|---|---|---|---|
| double support (trailing-foot release time) | 0.71 | Juan 500K: DS < 30 ms → 13.2% hard; DS ≥ 40 ms → 2.2% (same policy) | **yes, `transfer`** |
| filtered peak 2.0–3.0 BW (near miss) | (label) | charges only 18% of good touchdowns, mostly lightly | **yes, `hard`** |
| existing penalty threshold, 1.5 BW | — | fires on **68% of good touchdowns** (79% of Juan's): a tax, not a discriminator | unchanged, not increased |
| sole descent speed | 0.61 | relative risk ≈ 2.5 above 400 mm/s; weak | yes, small weight |
| CoM vertical speed | 0.64 / 0.53 as a cost | weak once double support is known | monitored only |
| load already on the new foot at release | 0.54 | always ≈ 1.1 BW (mid-transient) | no |
| foot placement relative to CoM | 0.52 | none | no (delay robustness comes from training conditions instead) |
| sole tilt at contact | 0.37 (flatter = harder) | an edge-landing penalty would *increase* impacts | no walking-phase edge term |
| pitch rate at touchdown | 0.61 | modest | bounded late-pitch term |

Details are in `results/diag_touchdown*.json` and `results/cost_calibration.txt`.

## 3. V04 objective and training conditions (`v04_env.py`, `touchdown.py`)

**Per-touchdown costs.** They are measured at physics rate by the same `TouchdownMonitor` the evaluator uses, and subtracted when the 80 ms window closes:

| cost | formula | 2.5 BW / 20 ms / −450 mm/s | typical touchdown |
|---|---|---|---|
| `hard` | 10 × ramp((peak − 2.0)/1.0)² | 2.5 | 0 |
| `transfer` | 4 × ramp((40 − DS ms)/40) | 2.0 | 0 |
| `descent` | 1 × ramp((\|vz\| − 350)/200) | 0.5 | 0 |

- **Scale.** A near-miss touchdown costs about as much as a 3 BW stop is expected to cost: P(stop | hard touchdown) ≈ 5%, and a stop loses about 300 reward units.
- **Bounded penalties inside Goal V2's `exp(−Σ)`:**
  - `v04_pitch`: after 2 s, above Goal V2's healthy p99 (|pitch| > 7°, |rate| > 40°/s), capped at 0.05;
  - `v04_slip`: stance slip above 15 mm/s, capped at 0.03.
- **Ramp:** the V04 level goes from 0.25 to 1 over the first 100k steps. The SU startup terms go from 0 to 1 over 150k steps, as in V03.
- **Training mix:** short startup episodes cut from 40% to 15%.
- **Kept unchanged:**
  - all Goal V2 reward terms, including the existing impact penalty;
  - the stops (15° tilt, 3 BW with a 5 ms filter), joint limits and the −19.8° ankle floor;
  - the servo model, torque limits, friction and measured mass;
  - V03's correlated stiff/slow actuator randomization (stiffness up to 1.30×; 30% stiff-and-slow corner at 55–70 ms);
  - CoM −35..+25 mm, ankle lean, pitch kicks.
- **Dropped:** V03's attitude inputs. Both parents keep their identical 137-input interface, so **no migration** is needed (checked).

**Anti-exploit design:**
- A typical touchdown of either parent costs 0, so there is no incentive to take fewer steps.
- Double support beyond 40 ms earns nothing, so there is no incentive to shuffle.
- The step reward still requires ≥ 60 ms airtime and ≥ 5 mm clearance, so dragging feet doesn't pay.
- Preflight: standing still earns 1.7 per step, walking 2.8–3.1. V04 costs are 0.4–1.2% of the stepping reward on the parents.
- Guards stop a run that loses forward progress or cadence.

## 4. Arms (identical except for the parent and the gait)

| arm | parent (weights + VecNormalize + curriculum) | gait | run directory |
|---|---|---|---|
| **A_v2** | `runs_v2/walk_v2_goal2_5m/best_goal_policy` | Goal V2 `SteppingReference` (12.8 mm crouch), bit-identical to Goal V2's | `runs_v2/v04_A_v2` |
| **B_j500** | `runs_v2/juan_50m_measured/checkpoints/checkpoint_500k` | `JuanReference` (9 mm crouch) | `runs_v2/v04_B_j500` |

Settings shared by both arms:
- **Base config:** the Juan run's config (measured mass, hardware model v3); the parents' curricula are identical.
- **Budget:** 500k steps per arm; checkpoints and development evaluation every 50k.
- **PPO:** lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, init std 0.08, 40,960-step critic warm-up, PPO-health stop.

**Guard** (at each 50k checkpoint, on V04_DEV with 6 seeds × 13 cells). A checkpoint is BAD if any of these hold:
- unsafe > parent + 0.15;
- forward progress < 0.6× parent;
- cadence < 0.6× parent;
- hard landings per touchdown > parent + 0.03;
- any NaN metric.

Two BAD checkpoints in a row, or a PPO-health failure, stop the run.

## 5. Evaluation and promotion (`v04_eval.py`, `v04_post.py`)

**Metrics:**
- unsafe rate for all cells, stress cells, stiff/slow (correlated ×1.15 + 80 ms), stiff only, slow only, startup and late;
- 3 BW stop rate, hard landings per touchdown, and peak force median / p90 / p99 / max;
- double-support median and share below 30 ms;
- startup stops and pitch, first-step success;
- slip, edge contact;
- speed, step length, cadence;
- 1 m success and time to 1 m.

**Seeds (all new):**
- `V04_DEV` 3.10M (during training);
- `V04_SELECT` 3.30M (16 per cell);
- `V04_FINAL` 3.60M (**locked**, 40 per cell = 520 episodes per policy).

The selection is written to `results/FINAL_LOCK.json` *before* the final set is evaluated, and a second run is refused.

**V05 gate** (`advance_decision`; fixed thresholds, never relaxed). All conditions must hold:
- **Not substantially less safe than Goal V2:**
  - unsafe ≤ Goal V2 + 0.02, and paired CI upper bound ≤ +0.04;
  - stiff/slow unsafe ≤ Goal V2 + 0.05.
- **Clear improvement over Juan 500K:**
  - significantly safer (paired CI upper bound < 0);
  - stiff/slow unsafe ≤ Juan 500K − 0.15.
- **Impacts:** 3 BW stops ≤ 2% of episodes, and hard landings ≤ 1.0% of touchdowns.
- **Startup and late failures:** each ≤ the best baseline + 0.01.
- **Still walks:**
  - forward progress ≥ 0.9× Goal V2;
  - 1 m success and first-step success each ≥ Goal V2 − 0.05;
  - cadence ≥ 0.8× parent.

## 6. Verified without training

- **`v04_preflight.py`: all 26 checks pass.** It covers:
  - parents and compatibility;
  - processes, disk, new run directories, final lock unused, protected directories refused;
  - references (difference 0.0) and unchanged safety constants;
  - the monitor being read-only: bit-identical physics vs V03Env, and identical reward at V04 level 0;
  - monitor and cost calibration;
  - randomization;
  - walking beating standing still;
  - checkpoint and VecNormalize round trip;
  - the evaluator end to end;
  - guard and gate rules;
  - a `v04_post.py --selftest` on mock runs (development seeds only);
  - monitor overhead: +10% per step.
- **`v04_train.py --dry-run`: both arms OK.** They build the real environments and parent policy, then stop before `learn`; actions equal the parent's exactly.

## 7. Commands

All from `cd ~/Downloads/blue_bot_rl_mac`. Nothing starts automatically.

```bash
# preflight + dry runs (no training, ~3 min)
.venv/bin/python v04_impact_robust/v04_preflight.py --out /tmp/v04_preflight_$(date +%H%M%S)
for arm in A_v2 B_j500; do .venv/bin/python v04_impact_robust/v04_train.py --arm $arm --run-dir /tmp/v04_dry_$arm --dry-run | tail -1; done

# everything: preflight -> A -> B -> selection + locked final + reports + video, Mac kept awake, survives closing the terminal
nohup caffeinate -i -m -s bash v04_impact_robust/run_v04.sh > runs_v2/v04_sequence.log 2>&1 &
echo $! > runs_v2/v04_sequence.pid

# progress / stop
tail -f runs_v2/v04_sequence.log
grep -h "V04 dev\|STOPPING\|saved\|\[V04\]" runs_v2/v04_sequence.log | tail -30
pkill -f run_v04.sh; pkill -f "v04_train.py --arm"

# post-training only (if you trained the arms separately)
.venv/bin/python v04_impact_robust/v04_post.py runs_v2/v04_A_v2 runs_v2/v04_B_j500 --video
.venv/bin/python v04_impact_robust/v04_video.py --case stiff_slow       # optional second video under stiff/slow servos
```

**Reports:**
- `v04_impact_robust/results/review_<time>/REVIEW.md` and `review.json`, plus `final_rows.json`, `select_rows.json` and `impact_hist.png`;
- `results/LATEST_REVIEW.txt` holds the path;
- the video goes to `<review>/video/walk_1m.mp4` and `startup_0.25x.mp4`;
- the registry entry is updated with the results.
