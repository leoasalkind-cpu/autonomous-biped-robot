# V06-C: overnight progressive acceleration (0.070 → 0.075 → 0.080 → 0.085 → 0.090 m/s)

**Status: prepared, NOT trained.**
- Parent: V06-B3-A `checkpoint_300k`, which passed all 10 mastery criteria at 0.070 on the V06-B3 locked final.
- Simulation only; nothing on the Pi was changed.

## 1. What the B3 results predict for higher speeds

These figures come from the B3 locked final (legacy start, 480 episodes).

| | at 0.070 (mastered) | at 0.075 (zero-shot) |
|---|---|---|
| cruise | 0.0748 m/s (V06-A2 commanded identically: 0.0729) | 0.078 m/s |
| tracking ratio | 1.07 | 1.04 |
| stiff/slow unsafe | 0.167 (equal to V06-A2 at 0.065) | **0.217** (V06-A2 at 0.065: 0.167) |
| unsafe | 0.119 | 0.135 (V06-A2 at 0.065: 0.121) |
| joint speed p99 | 0.72 of no-load | 0.72 of no-load |
| torque p99 | 0.42 of stall | 0.42 of stall |

**Earlier probes (V05, V06-B):**
- Tracking falls below 1.0 around 0.080.
- At 0.10, late failures rise sharply (0.14 → 0.23) and tracking falls to 0.83.

**Likely limits:**
1. Robustness to stiff and slow servos.
2. Tracking: the stride has to grow at a fixed cadence (reference stride 21.6 mm at 0.070, 27.8 mm at 0.090).
3. Late-walking stability.

Actuator saturation is not yet a limit, but it is guarded: joint speed p99 > 0.85 is a warning, > 0.92 is a severe stop.

## 2. Curriculum

The composite is unchanged:
- V05-A and the V06-A2 startup correction stay **frozen**.
- Only the cruising residual trains, starting exactly at B3-A (checked bit for bit in the evaluator).
- PPO is B3's, unchanged.

Episode mix at stage speed v (`c_env.py`):

| share | episode type |
|---|---|
| 45 % | steady at v |
| 15 % | steady at 0.995 v – v |
| 15 % | **rehearsal** at a speed already mastered (prevents forgetting) |
| 25 % | **within-episode transition** (below) |

How a transition episode works:
1. V06-A2 startup.
2. Ramp to v_a (a mastered speed or 0.065).
3. Hold v_a for 4–8 s.
4. Ramp at 0.005–0.015 m/s² to v_b (v_b = v with 70 % probability, otherwise another mastered speed, so decelerations happen too).
5. Walk at v_b for at least 6 s before the 2.0 m goal.

The progress reward is normalised to the currently scheduled speed. The schedule uses the same speed-command channel as the robot's goal controller, so no new observations are needed.

## 3. Decision rules (`c_criteria.py`; exact numbers in its docstring)

There are three references, all evaluated on the same seeds:
- **anchor**: V06-A2 at 0.065. A fixed safety anchor, so safety cannot drift stage by stage.
- **prev**: the last mastered model, at its own speed.
- **prev_v**: the last mastered model commanded to v.

| decision | rule |
|---|---|
| screen | every 50K steps (legacy 96 + robot 72 episodes) |
| warning | → confirmation on 240 independent episodes |
| confirmed regression | → roll back to the stage's best safe checkpoint (at most 2 per stage; the 3rd stops the run) |
| severe | → stop |

**Mastery of stage v** must pass on both independent blocks, at checkpoints at least 50K apart:

| criterion | requirement |
|---|---|
| C1 speed | cruise 1.00–1.15 × v, higher than prev, at least prev_v |
| C2 safety | unsafe not credibly worse than the anchor or prev |
| C3 | stiff/slow vs the anchor |
| C4 learned | better than prev_v (prev commanded to v) |
| C5 | impacts |
| C6 | double support |
| C7 | startup and handover |
| C8 | gait (step length at least prev's) |
| C9 | 1 m |
| C10 | late failures |
| C11 | actuators (joint speed p99 ≤ 0.85, torque p99 ≤ 0.55, clipping ≤ 0.5 %) |
| C12 | **acceleration** prev speed → v: not worse than prev under the identical schedule (unsafe, failures after the switch, transition pitch-rate ratio, overshoot, settling) |

**Stage budget:** 500K steps, extended by 250K while the best safe score is still improving, up to 2M per stage.

**The run ends at the last mastered speed** in any of these cases:
- plateau (300K steps without a new best);
- exhausted stage budget;
- severe stop;
- exhausted roll-backs;
- the wall-clock budget (checked at every checkpoint, so it stops gracefully there);
- the maximum step count.

**An unmastered stage is never skipped.**

## 4. Snapshots and results

- **Mastered snapshots:** `runs_v2/v06_C_accel/mastered/v0.070/` (a copy of B3-A), then `v0.075/` … `v0.090/`. Each contains:
  - `model.zip`, `model_vecnormalize.pkl`, `model_config.json`, `model_c.json`;
  - `MASTERED.json` with the composite spec and both mastery records;
  - `mastered/INDEX.json` lists them all.
  - Snapshots are never overwritten.
  - If post-run selection picks the other passing checkpoint, it is added as `model_selected.*`.
- **Post-run** (`c_post.py`):
  - per-stage selection on V06C_SELECT seeds;
  - one locked final on V06C_FINAL (24 seeds per goal cell, both start protocols, plus acceleration episodes), run once.
- **The model of the night** = the fastest stage confirmed on the locked final with every slower stage also confirmed. It is recorded in:
  - `runs_v2/v06_C_accel/BEST_MODEL.json`;
  - the report `v06_stable_start/results/review_C_<time>/REVIEW.md` (path in `results/LATEST_REVIEW_C.txt`);
  - the registry.
- **Videos** (in the review folder):
  - `video_steady_robot/` and `video_steady_legacy/`: `startup_3s_0.25x.mp4` and `walk_1m.mp4` at the matched command;
  - `video_accel/`: `walk_accel.mp4`, an acceleration from 0.070 to the top speed.

## 5. Commands (from `cd ~/Downloads/blue_bot_rl_mac`)

```bash
nohup caffeinate -i -m -s bash v06_stable_start/c/run_v06c.sh > runs_v2/v06c_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
```
