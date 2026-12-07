# V06-B2 postmortem (evaluation only)

**Data**
- Training records: `runs_v2/v06_B2_speed`, covering metrics.csv, v06b_state.json, ppo_health.csv and tensorboard.
- Fresh evaluation: `pm_b2.py` and `pm_b2_extra.py` on seeds V06B3_PM (8.0M+, never used before).
  - Legacy start: 16 seeds × 12 goal cells = **192 episodes**, 32 s.
  - Robot start: 10 × 12 = **102 standable episodes**, 32 s.
  - Every checkpoint is paired against V06-A2 at the **same** command (0.065 / 0.070 / 0.075).

**Outputs**
- Tables: `pm_b2_tables.md`.
- Plot: `pm_b2_matched.png`.
- Raw data: `pm_b2.json`, `pm_b2_extra.json`.
- Notation: values are mean [95 % CI]; n = number of paired episodes.

## Measured

### 1. What it learned between 50K and 200K: a little speed, through faster timing

Legacy start, cruise gain vs V06-A2 at 0.070 (n 178):

| 50K | 100K | 150K | 200K | 250K | 300K | 350K |
|---|---|---|---|---|---|---|
| +0.0001 | +0.0010 | +0.0010 | **+0.0019** [+0.0017, +0.0022] | +0.0022 | +0.0015 | +0.0020 m/s |

- That is about +2.7 % at 200K. The robot start agrees (+0.0015 at 200K, n 102).
- The deterministic residual is minuscule: mean |ρ| grows from 0.004 (100K) to 0.007 (200K) to 0.009 (350K) action units, i.e. 0.06–0.13° of joint target.
  - The training log's 0.05–0.06 was mostly the exploration noise (std 0.08).
- It correlates **positively with V05-A's knee action (+0.37 to +0.40)** and **negatively with its ankle action (−0.34 to −0.47)**: slightly larger knee swing (knee range 13.77° → 14.06°) and damped ankle.
- Cadence rose 3.192 → 3.221 steps/s (legacy) and 3.337 → 3.36–3.39 (robot).
- p99 joint speed rose 0.7255 → 0.7362 of no-load. Torque was unchanged (0.42 of stall).
- **This is more aggressive timing, not better mechanics.** Step length, touchdown speed and double support did not improve.

### 2. Why safety deteriorated after 200K: late failures, concentrated in the stiff/slow conditions

Legacy start at 0.070, paired vs V06-A2 at 0.070. Every extra failure is a late failure; startup failures are identical (0.052) for every checkpoint.

| checkpoint | unsafe (n 192) | stiff/slow cells (n 48) |
|---|---|---|
| 50K | +0.016 [−0.011, +0.043] | +0.083 [+0.004, +0.162] |
| 100K | **+0.026 [+0.004, +0.049]** | +0.083 [+0.004, +0.162] |
| 150K | +0.016 [−0.007, +0.038] | +0.063 [−0.007, +0.132] |
| 200K | +0.005 [−0.018, +0.028] | +0.021 [−0.050, +0.092] |
| 250K | **+0.031 [+0.003, +0.060]** | **+0.104 [+0.017, +0.192]** |
| 300K | **+0.031 [+0.003, +0.060]** | **+0.104 [+0.017, +0.192]** |
| 350K | **+0.037 [+0.010, +0.063]** | **+0.104 [+0.017, +0.192]** |

- **250–350K are three consecutive checkpoints with the same significant increase: a genuine regression.**
- On the robot start no checkpoint differs significantly from V06-A2 (n 102).
- At 0.065, unsafe drifts 0.125 → 0.141 by 350K (not significant).

### 3. Touchdowns and contact did not change

Legacy start at 0.070:

| metric | V06-A2 | 350K |
|---|---|---|
| median descent speed before contact | 200.5 mm/s | 201.1 mm/s |
| p90 descent speed | 255 mm/s | 255 mm/s |
| median double support | 43.5 ms | 44.0 ms |
| touchdowns with double support < 30 ms | 0.109 | 0.099 |
| trailing foot released < 30 ms | 0.098 | 0.094 |
| hard landings (> 2.5 BW) per touchdown | 0.0014 | 0.0010 |
| peak force p99 | 2.22 BW | 2.20 BW |

- Three-body-weight stops: **0 of 192** legacy episodes for every checkpoint; 1 of 102 robot episodes for 300K.

### 4. The "hard-landing failures" were one episode

- The run was stopped by "3BW stops 0.021 vs 0.000 (margin 0.02)": **1 episode out of 48** development episodes.
- In 192 fresh episodes the rate is 0 for every checkpoint.
- The stiff/slow warnings (150K, 250K) were 0.167 vs 0.083, i.e. **2 vs 1 failures in 12 episodes**.
- V06-A2 commanded to 0.070 scored the same 0.167 on those seeds. The guard compared against V06-A2 at 0.065, so it charged the policy for the command.

### 5. Why stage 0.070 never passed

- The stage began at the first rollout boundary after 50K (≈ 57K). The rule needed 50K ramp + 100K at target.
- 200K, the only healthy checkpoint, had ≈ 143K < 150K and failed on the timer.
- 250K carried the (speed-driven) stiff/slow WARN.
- 300K and 350K were BAD on the single 3 BW event.
- In hindsight the guard stopped the right checkpoints (250–350K really did regress) for the wrong reason (noise).

### 6. PPO health

- approx-KL 0.0018–0.0024 (target 0.01).
- Clip fraction 0.063–0.092.
- Explained variance 0.92–0.97.
- Std 0.080 → 0.079.
- Value loss 0.016–0.036.
- No instability, no entropy collapse.
- Episode reward rose 1,843 → 3,260 by 180K, then 2,770–3,010.

### 7. Training distribution

- V05Env drew each goal episode's speed as 30 % at 0.05 and the rest uniform 0.05–cap.
- With the cap at 0.070, only ≈ 1 in 7 episodes ran within 2.5 mm/s of the target.
- Corner (stiff-and-slow) episodes at the target speed: ≈ 0.30 × 0.14 ≈ 4 % of training.

## Interpretation (hypotheses, consistent with the data above)

- **H1.** The reward bought speed through cadence and knee amplitude. It is cheap in nominal servos and costly in stiff/slow servos (slower tracking, larger phase lag), and it appears as late failures.
  - Supported by: late failures concentrate in stiff/slow cells; joint speed rises; touchdown metrics are unchanged.
  - Not proven: the cell-level samples are small (48).
- **H2.** Continued training after 200K kept pushing in the same direction (cruise flat, residual growing) without a signal that the stiff/slow cost outweighed the speed reward. Corner episodes at the target speed were only ≈ 4 % of training.
- **H3. No evidence for** PPO instability, insufficient exploration, reward hacking of contact terms, or catastrophic forgetting.
  - The 0.065 rehearsal speed degraded only marginally.
  - The decline is better described as **objective/distribution mismatch plus noisy gating**.
- **Multiple comparisons.** Seven checkpoints were compared against one baseline sample, so isolated "significant" stiff/slow differences of ±0.08 (e.g. 50K, which learned nothing) are within the noise of 48 episodes. The consecutive 250–350K pattern is the robust finding.

## Consequences for V06-B3

1. Train at the target: 60 % exactly 0.070, 25 % 0.065–0.070, 15 % rehearsal.
2. Experiment C practises the stiff/slow corner where failures occur.
3. Gate on large fixed screening sets with counts and paired CIs, against both V06-A2 at 0.065 and V06-A2 at the same command. A WARN is re-tested on independent seeds.
4. Decide mastery on measured performance, twice, on independent blocks (no timer).
5. Keep and roll back to the best safe checkpoint.
6. Leave PPO unchanged: it was healthy, and no data point links the regression to the optimiser.
7. Start points:
   - A = 200K: the best measured checkpoint.
   - B = V06-A2: the best safe policy.
   - C = **150K**, not the proposed 100K: 100K had significantly more late failures than V06-A2 at the same command, while 150K had a measurable speed gain and no significant safety change.
