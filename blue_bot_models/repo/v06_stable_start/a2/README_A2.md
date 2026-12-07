# V06-A2: eliminate the remaining startup lunge

**Status: prepared, NOT trained.**
- V06-A (`runs_v2/v06_A_startup`, selected checkpoint 350K) failed its gate on two startup targets:
  - surge only −12.7 % (−50 % was required);
  - peak forward pitch only −1.52° (−2.0° was required).
- Every safety and walking condition passed.
- V06-B speed training stays locked.

Nothing from V06-A or earlier was modified, except two backward-compatible changes so a module can carry its own correction gain:
- an optional fifth element of the composite spec;
- a `k` argument in `v06_startup` and its callers.

The preflight confirms that V06-A's code path is still bit-exact.

## 1. Root cause (evaluation only)

`diag_a2.py`:
- 2,304 episodes on V06A2_PROBE seeds (6.0M+);
- robot start, 8 s episodes;
- 22 starts that cannot stand were excluded (the same for every variant).

Outputs:
- tables in `results/diag_a2.md` and `diag_a2_summary.json`;
- plots in `results/diag_a2_*.png`: com, torso, joints, correction, contact, costs, ablations.

### What V05-A does in the first 0.6 s

The lunge comes in two pushes:

| | 1st push | 2nd push |
|---|---|---|
| peak forward acceleration | 0.20 s | 0.45 s |
| peak forward CoM velocity | 0.119 m/s at 0.26 s | 0.10 m/s at 0.48 s |

- The CoM travels 39.5 mm forward by 0.6 s while the command is still about 0.005 m/s. The reference alone moves 0.6 mm.
- The first foot lifts at 0.22 s while the CoM is still moving forward at 0.10 m/s. The reference lifts at 1.68 s with the CoM still (0.00 m/s).
- So V05-A falls into its first step.

### What V06-A 350K changed

Plots: `diag_a2_com.png`, `diag_a2_correction.png`.
- It trims only the first velocity peak (0.12 → 0.10 m/s). The second is unchanged.
- After 0.6 s it walks further ahead than V05-A.
- Its correction is a nearly constant bias of about 0.03–0.06 action units, mostly at the hips.
- V05-A's residual swings ±0.3–0.5 units at hip pitch, ankle and hip roll in the same period. The correction never counteracts those swings.

### Authority, timing and delay are not the bottleneck

| ablation of the 350K correction (paired vs V05-A) | surge 0–0.6 s | peak pitch | unsafe within 8 s |
|---|---|---|---|
| as trained (gain 0.6) | −4.6 mm | −1.55° | −0.019 |
| ×1.5 / ×2 / ×3 | −7.6 / −11.2 / −21.8 mm | −1.96 / −1.93 / −1.49° | ×3: backward pitch −3.3°, pitch oscillation 0.10 → 0.92 |
| delayed 0.1 / 0.2 s | −5.1 / −4.1 mm | −1.69 / −1.31° | – |
| window ends 0.6 / 1.0 / 3.5 s | −4.4 / −4.6 / −4.6 mm | −1.10 / −1.50 / −1.55° | – |
| hips only / knees only / ankles only | **+0.5** / −1.7 / −3.0 mm | −0.58 / −0.73 / −0.58° | – |
| V05-A's sagittal residual cancelled 0–0.6 s | **−39.0 mm** (0.5 mm left) | −1.53° (6.3° from the hand-back) | +0.028; first lift 0.44 s; roll +1.8° |

What the ablations show:
- **Authority.** The correction used 5–10 % of its ±0.6 authority. No tick reached 95 % of it in 0–0.6 s.
- **Timing.**
  - Commands reach the servos about 40 ms later, and the joints follow about 60 ms after the command.
  - A correction commanded before about 0.14 s can still act on the 0.20 s peak. The correction is active from t = 0.
  - Delaying it or shortening the window changes almost nothing.
  - Extending the window to 3.5 s changes nothing: the fade-out does not cause oscillation.
- **Scaling the learned direction does not fix it.** At ×3 the surge only halves, and the result is a backward rock and oscillation. The learned direction is the wrong one.
- **The surge is physically removable.** Cancelling V05-A's sagittal residual removes it completely, so authority is enough.
  - But a scripted cancel just moves the lunge later: a second push follows in 0.6–1.0 s.
  - It also delays the first step and adds roll.
  - The first step has to be initiated differently, not merely suppressed.

### Why pitch improved but forward motion did not: the objective

The figures are V06-A's own startup costs, recomputed per tick (`diag_a2_costs.png`).

| | V05-A | V06-A 350K |
|---|---|---|
| surge cost saturated (CoM ≥ 30 mm ahead of the commanded distance) | 64 % of the 2.5 s window | 67 % |
| median onset of saturation | 0.48 s, then saturated for the rest of the window | |
| CoM ahead of the commanded distance at 2.5 s | 48 mm | 62 mm |
| surge cost per startup | 45.9 | 46.5 |
| … of which in 0–0.6 s | 4.8 | 3.3 |
| attitude cost per startup | 18.5 | 15.6 |

- 41 of the 46 surge-cost units came **after** 0.6 s. They came from normal walking outrunning the slow 0.01 m/s² command ramp, not from the lunge, and in that saturated region they carry no gradient.
- In 0–0.6 s, attitude cost outweighed surge cost about 4:1. Attitude can be reduced through the hips alone, which straightens the torso without moving the CoM back.
- The training log agrees: the surge cost stayed at 43–47 per startup for all 500K steps while the pitch peak kept falling.
- **Learning speed.** PPO ran at an approx-KL of 0.002 against the 0.01 target, with the policy std unchanged at 0.15. Each update was bounded by the step size, not by the KL limit. Surge plateaued at 33 mm by 300K steps. More steps on the same objective would not have fixed the direction.

## 2. Design choice

| | A: keep refining V06-A 350K on a sharper early-motion objective | **B: startup controller that coordinates the early motion, weight transfer and first lift (chosen)** |
|---|---|---|
| fixes the missing gradient | yes (new early terms) | yes |
| addresses the cancel result (the lunge comes back; the first step must be re-initiated) | no: nothing about how the first step starts | **yes: CoM speed and position at the first lift-off, flight, lift deadline, early window through 1.0 s** |
| learning speed | unchanged | **gain 1.0 and 4× more optimizer steps per rollout, inside the PPO limits** |
| risk to walking | none after 2.5 s (frozen V05-A) | none after 2.5 s (frozen V05-A) |

**V06-A2 = frozen V05-A 450K + a startup correction**, with the same interface as V06-A:
- inputs available on the Pi;
- active 0–2.5 s, full until 1.5 s, cosine fade to 0 at 2.5 s;
- exactly V05-A afterwards.

The actor starts from V06-A 350K. Its output is rescaled so the applied correction is identical at step 0, keeping its pitch gain without constraining the result. The critic starts from V05-A.

**New objective** (`a2_env.py`). Weights are calibrated on V05-A's recorded startups, giving per startup: velocity 35, displacement 18, attitude 17, lift 9.

| term | window | form |
|---|---|---|
| CoM forward velocity above the command | 0–1.0 s | free +0.02 m/s, scale 0.03, cap 9 (saturated on 10 % of V05-A ticks) |
| CoM displacement ahead of the commanded distance | 0–1.0 s | free 5 mm, scale 20 mm, cap 9 (saturated on 0 % of ticks) |
| weight transfer at the first lift-off | once | CoM forward speed above 0.03 m/s, and CoM ahead of the stance foot |
| flight (both feet unloaded) | per tick | cost |
| no lift by 1.0 s | after 1.0 s | stall cost |
| fewer than 2 alternating steps by 2.5 s | once | −5 |
| backward drift, attitude | 0–2.5 s | as V06-A |
| correction size and smoothness | 0–2.5 s | small cost |

- V05-A's own terms still apply: V04 touchdown, slip, foot edge, progress, pace.
- There is no position cost after 1.0 s, so normal walking is no longer penalised.

**Learning** (standing limits unchanged: lr 3e-5, clip 0.1, target KL 0.01):
- gain K 1.0 with correction std 0.09, so the applied exploration std stays 0.09;
- 10 epochs × batch 512, giving 80 instead of 20 optimizer steps per 4,096-step rollout;
- 40,960-step critic warm-up, cost level ramped 0 → 1 over 100K steps.

**Budget:** 400K learner steps (allowed range 300K–500K), checkpoints every 50K.

**Early decision on intermediate checkpoints** (V06A2_DEV seeds, robot start):

| checkpoint | required surge | otherwise |
|---|---|---|
| 150K | ≤ 0.85 × V05-A (V06-A's final was 0.873×) | the run stops: no meaningful progress |
| 300K | ≤ 0.70 × V05-A | the run stops |

**Guard at every checkpoint:** V06-A's guard plus handover stability over the fade-out (1.4–3.0 s):
- pitch-rate peak ≤ V05-A + 10 °/s;
- pitch-rate oscillations ≤ V05-A + 0.5.

## 3. Evaluation and promotion requirements (`a2_post.py`)

**Selection:** on V06A2_SELECT (16 seeds per goal cell, new). The candidates, V05-A 450K and V06-A 350K run at 0.065 m/s under both start protocols.

**Locked final:** on V06A2_FINAL (40 seeds per goal cell, new). V06-A's locked final seeds and data are not used.
- Goal V2 at 0.05 m/s;
- V05-A 450K, V06-A 350K and V06-A2 at 0.065 m/s;
- robot start (starts that cannot stand excluded, the same seeds for every policy) and legacy start (all starts).

**Gate:** V06-A's gate **unchanged**, plus handover stability. All conditions must hold.

**Startup** (robot start, paired V06-A2 − V05-A):
- forward surge 0–0.6 s down ≥ 50 % of V05-A's, 95 % CI upper < 0;
- forward pitch peak down ≥ 2.0°, CI upper < 0;
- pitch-rate peak CI upper < 0, or pitch RMS −30 %;
- backward pitch no more than 1.5° deeper;
- roll ≤ +1°, roll rate ≤ +10 °/s;
- stops in 0–2 s not credibly worse (CI lower ≤ 0, mean ≤ +0.02, CI upper ≤ +0.05);
- first-step success ≥ V05-A − 0.03; stall ≤ +0.02;
- startup slip ≤ +2 mm/s; startup impact ≤ +0.2 body weight.

**Full walk** at 0.065 m/s, on both protocols:
- unsafe not credibly worse than V05-A, and not credibly worse than Goal V2 at 0.05;
- stiff/slow not worse;
- hard landings ≤ 1 % of touchdowns and ≤ V05-A + 0.003; 3 BW stops ≤ +0.01;
- late failures ≤ +0.02;
- forward distance ≥ 0.95×, cruise ≥ 0.95×, cadence ≥ 0.9×, 1 m success ≥ −0.03, time to 1 m ≤ +1 s.

**Handover** (no new oscillation when the correction fades), robot start vs V05-A:
- fade-out pitch-rate peak ≤ +5 °/s;
- roll-rate peak ≤ +10 °/s;
- pitch and roll oscillations ≤ +0.3 each.

On PASS, `results/V06A_PASSED.json` is written. It names the A2 module and its gain, and it is the only thing that unlocks V06-B. V06-B's environment and evaluator already accept a module with its own gain.

## 4. Commands (from `cd ~/Downloads/blue_bot_rl_mac`)

```bash
.venv/bin/python v06_stable_start/a2/a2_preflight.py --out runs_v2/v06a2_preflight_$(date +%Y%m%d_%H%M%S)
nohup caffeinate -i -m -s bash v06_stable_start/a2/run_v06a2.sh > runs_v2/v06a2_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
grep -h "V06A2 dev\|V06A2 progress\|STOPPING\|critic warm-up\|V06A2 select\|V06A2 review\|video ->\|\[V06A2\]\|PREFLIGHT" $(ls -t runs_v2/v06a2_sequence_*.log | head -1) | tail -30
```

**Evaluation only** (also run automatically by the launcher):
- `.venv/bin/python v06_stable_start/a2/a2_post.py runs_v2/v06_A2_startup --video`

**Report:** `v06_stable_start/results/review_A2_<time>/REVIEW.md` and `review.json`. The exact folder is in `results/LATEST_REVIEW_A2.txt`.

**Videos** (four panels: Goal V2, V05-A, V06-A 350K, V06-A2):
- `video_robot/startup_3s_0.25x.mp4` and `video_robot/walk_1m.mp4`;
- the same pair under `video_legacy/`.

**Plots of the diagnosis:** `v06_stable_start/results/diag_a2_*.png`. Regenerate with `/opt/anaconda3/bin/python v06_stable_start/a2/plot_diag_a2.py`.
