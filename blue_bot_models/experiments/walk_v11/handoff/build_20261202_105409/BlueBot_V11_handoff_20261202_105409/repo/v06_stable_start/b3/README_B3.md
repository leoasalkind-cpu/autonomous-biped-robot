# V06-B3: postmortem of V06-B2 and three independent 0.070 m/s mastery experiments

**Status: prepared, NOT trained.**
- Best promoted model: V06-A2 400K.
- V06-B2 (`runs_v2/v06_B2_speed`) stopped at 350K and was not promoted.

Everything here is simulation-only. Nothing on the Pi was changed.

## 1. V06-B2 postmortem

The full tables are in `results/pm_b2_tables.md` and the plot is `results/pm_b2_matched.png`.
- Evaluation only, on fresh seeds V06B3_PM (8.0M+).
- Legacy start: 16 seeds × 12 goal cells = 192 episodes, 32 s.
- Robot start: 10 × 12, with unstandable starts excluded.
- Every comparison is paired against V06-A2 at the **same** command.

Headline numbers (legacy start, 192 paired episodes vs V06-A2 commanded to the same 0.070 m/s; full detail in `results/pm_b2.md`):

| checkpoint | cruise gain [m/s] | unsafe | stiff/slow (n 48) |
|---|---|---|---|
| 100K | +0.0010 | **+0.026 [+0.004, +0.049]** | +0.083 |
| 150K | +0.0010 | +0.016 [-0.007, +0.038] | +0.063 |
| 200K | **+0.0019** | +0.005 [-0.018, +0.028] | +0.021 |
| 250K / 300K / 350K | +0.0022 / +0.0015 / +0.0020 | **+0.031 / +0.031 / +0.037** (significant) | **+0.104** (significant) |

- **Mechanism.** All extra failures were late failures. Touchdown metrics were unchanged (descent ≈ 200 mm/s, DS ≈ 44 ms, hard/td ≈ 0.001, 0 three-body-weight stops in 192). The residual was ≈ 0.01 action units: it raised knee amplitude and cadence (joint speed +1.5 %), i.e. aggressive timing that costs in stiff/slow servos.
- **PPO.** Healthy throughout.
- **The run was stopped by one event in 48 episodes**, and the stage timer missed the only healthy at-target checkpoint by ~7K steps.
- **C starts from 150K**, not the proposed 100K, because 100K had significantly more late failures than V06-A2 at the same command.

## 2. What changes in training, and why

| finding | change (all experiments unless noted) |
|---|---|
| Only ~1 in 7 training episodes ran within 2.5 mm/s of the 0.070 target: V05Env draws 30 % at 0.05 and the rest uniform up to the cap | target-focused speeds: 60 % exactly 0.070, 25 % 0.065–0.070, 15 % 0.05–0.065 rehearsal |
| One 3 BW stop in 48 episodes stopped the run (margin 0.02); stiff/slow "warnings" were 2 vs 1 failures in 12 episodes | larger fixed screening sets (96 legacy + 72 robot episodes); counts and paired CIs; a WARN is re-tested on 240 independent episodes before anything happens |
| The guard compared against V06-A2 at 0.065, so it charged the policy for the command itself (V06-A2 commanded to 0.070 has the same stiff/slow rate) | two references on the same seeds: V06-A2 at 0.065 (today's robot) for safety, and V06-A2 at 0.070 (the command alone) for "did it learn anything" |
| Stage 0.070 never passed: the only healthy at-target checkpoint was 7K steps short of the timer; later ones carried the speed-driven WARN | mastery is decided on measured performance only (no timer), on two independent large evaluation blocks |
| A single unlucky checkpoint ended the run; the best checkpoint was not protected | confirmed regressions roll back to the best safe checkpoint (at most 2 roll-backs); best_safe.json; nothing is deleted |
| PPO was stable throughout (approx-KL ≈ 0.002, explained variance 0.92–0.97, std 0.080 → 0.079) | PPO settings unchanged (lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, 8 × 1024 rollout, batch 1024, std 0.08); there was no evidence for changing them |

## 3. Experiments

All three use the same composite, rewards, curriculum, PPO, evaluation sets and decision rules. They differ only as listed.

| | start | difference beyond the start | hypothesis |
|---|---|---|---|
| **A** | V06-B2 200K (actor, critic, reward normaliser; std reset to 0.08) | none | B2-200K's faster gait is useful; robustness training keeps it safe |
| **B** | V06-A2 400K (zero residual, critic from V05-A, 41K critic warm-up) | none | a fresh start under B3 conditions beats continuing B2 |
| **C** | V06-B2 150K | **failure-prioritised actuator randomisation**: the correlated stiff-and-slow corner (same physical ranges: kp × 1.05–1.30, 55–70 ms) is practised in proportion to where failures occur (0.30 → up to 0.60) | targeted practice of the condition where failures concentrate gives a better stability / speed trade-off |

## 4. Decision rules

The exact rules are in `b3_criteria.py`; that file's docstring is the specification.

- **Screen** every 50K steps.
- **Confirm** on a WARN.
- **Severe** → stop immediately.
- **Confirmed BAD** → roll back to the best safe checkpoint.
- **Mastered** = all mastery criteria M1–M10 pass on both independent mastery blocks, at checkpoints at least 50K apart.
- **Plateau** = no new best-safe score (> 0.10) for 300K steps after the initial 500K.
- **Budget** = initial 500K, extended in 250K chunks up to 3M while the best-safe score is still improving or a mastery pass awaits confirmation.

## 5. Commands (from `cd ~/Downloads/blue_bot_rl_mac`)

```bash
.venv/bin/python v06_stable_start/b3/b3_preflight.py --out runs_v2/v06b3_preflight_$(date +%Y%m%d_%H%M%S)
nohup caffeinate -i -m -s bash v06_stable_start/b3/run_v06b3.sh > runs_v2/v06b3_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
grep -h "V06B3" $(ls -t runs_v2/v06b3_sequence_*.log | head -1) | tail -40
```
