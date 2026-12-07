# V06-B2: progressive speed with preserved startup stability

**Status: prepared, NOT trained.** Parent: V06-A2 400K, promoted with review `results/review_A2_20261122_191956`.
- surge −20.8 mm (−52 %), pitch −2.59°;
- every safety, walking and handover condition passed.

The first V06-B design, which fine-tuned a copy of V05-A, was never trained. It is superseded, and its launcher now refuses to run.

## Components

| component | state | source |
|---|---|---|
| cruising base: V05-A 450K actor + its VecNormalize | **frozen** | `runs_v2/v05_A_cons/checkpoints/checkpoint_450k*` |
| startup correction δ (K 1.0, window 0–2.5 s) | **frozen** | `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k*` |
| cruising residual ρ (K_c 1.0) | **trainable** (new; output zero at start; critic from V05-A) | `runs_v2/v06_B2_speed/checkpoints/*` |

`a = clip(a_V05A + 1.0·w(t)·δ + 1.0·(1−w(t))·ρ)`
- w(t) = 1 up to 1.5 s, cosine-faded to 0 at 2.5 s.
- ρ sees V05-A's normalized observation (which includes the speed command), the controller clock and V05-A's action. It is the same layout as the startup correction, and every input exists on the Pi.

## Why Option B (a residual on the frozen V05-A), not a fine-tuned copy

- **The start stays exactly V06-A2's.** Until 1.5 s ρ has no effect at all, whatever it learns. During the fade both corrections are blended continuously (the largest 20 ms change during the fade is 0.036 action units).
- **The frozen startup controller keeps its inputs.** It always receives V05-A's own action, the input it was trained with. With a fine-tuned copy, its inputs and the handover would drift.
- **Exact identity at step 0.** With ρ = 0 the composite is V06-A2 bit for bit (preflight: 48 paired episodes at 0.065 and 0.075, both start protocols, 0 mismatches).
- **Bounded, inspectable change.** V05-A and V06-A2 stay available unchanged as fallbacks.
- **It must genuinely learn.**
  - The probe in `results/diag_b_speed.json` shows that commanding V06-A2 faster does raise cruise speed (0.069 → 0.073 → 0.075 m/s at 0.065 / 0.070 / 0.075).
  - But it costs safety: unsafe 0.125 → 0.146 → 0.167, stiff/slow 0.139 → 0.222, late failures 0.062 → 0.097, with no actuator saturation.
  - The gate therefore requires V06-B to beat V06-A2 *commanded to the same speed*.

## Training

The objective is V05Env's full reward:
- V04 touchdown terms, progress normalized by the episode's target speed, pace, slip and edge;
- V06-A2's startup and handover costs at level 1 during 0–2.5 s;
- a small effort and smoothness cost on ρ.

Episodes run full length. All randomization is kept: correlated stiff/slow servos and bus latency, CoM, IMU offset, friction, mass, torque–speed limits, and every stop rule.

PPO stays within the standing limits:
- lr 3e-5, clip 0.1, target KL 0.01;
- 10 epochs, rollout 8 × 1024, batch 1024;
- applied std 0.08;
- 41k-step critic warm-up.

**Budget:** 600K steps for the pilot. The minimum path through 0.070 and 0.075 is about 350K. Checkpoints every 50K, each saved with its vecnormalize, config and v06b.json (stage and composite spec). A justified extension goes into a new directory via `--init-from <checkpoint> --start-stage <v> [--allow-080]`.

**Curriculum:** the cap moves only on measured performance.
- Hold 0.065 for 50K steps, then 0.070, then 0.075; 0.080 only with `ALLOW_080=1`, and only after 0.075 passes.
- Each stage: 50K ramp, then at least 100K at the target.
- A stage passes at a development checkpoint that is neither BAD nor WARN and cruises at ≥ 0.97 × the target.
- A WARN or BAD checkpoint freezes the cap.
- A stage not passed within 250K steps ends the run, and the last passed stage is kept.

**Guard** (every 50K steps, V06B2_DEV seeds). The candidate runs at the current cap, compared with V06-A2 at 0.065 on the same seeds; V06-A2 commanded to the cap is reported alongside. BAD margins (WARN at half):

| area | margins vs V06-A2 at 0.065 |
|---|---|
| unsafe | legacy start +0.07, robot start +0.07 |
| stiff/slow | +0.15 |
| hard landings | +0.010 per touchdown |
| 3 BW stops | +0.02 |
| late failures | +0.05 |
| startup | surge +5 mm, pitch +1.0°, pitch rate +8 °/s, roll +1°, stops +0.04, first-step success −0.05, stall +0.05 |
| handover (1.4–3.0 s) | pitch rate +8 °/s, oscillations +0.5 |
| actuators (absolute) | torque-clipped ≤ 0.5 %, p99 joint speed ≤ 0.88 of no-load, p99 torque ≤ 0.55 of stall |
| progress | forward ≥ 0.85×, cruise ≥ 0.9 × the cap, cadence ≥ 0.8× |

Two consecutive BAD checkpoints, or PPO instability, stop the run.

## Evaluation and promotion (`b_post.py`)

**Selection** (V06B2_SELECT, new seeds):
- Candidates: the best checkpoint of each passed stage.
- **The fastest stage with no safety flag is kept (the last safe stage); a flagged stage is never promoted automatically.**

**Locked final** (V06B2_FINAL, 40 seeds per goal cell, new seeds):
- Goal V2, V04-A 500K, V05-A 450K, V06-A2 400K and V06-B, all at the same commands: 0.065, 0.070 and 0.075 m/s (+0.080 if that stage is selected).
- Plus Goal V2 at its own 0.05.
- Both start protocols.

**Gate.** All conditions must hold; v* is the selected stage's target. "Not credibly worse" means CI lower ≤ 0, mean ≤ +0.02 and CI upper ≤ +0.05 on paired episodes.

**Speed** (measured, not commanded):
- cruise speed at v* ≥ 1.05 × V06-A2 at 0.065, paired CI lower > 0, on both protocols;
- time to 1 m shorter than V06-A2 at 0.065 (CI upper < 0).

**Learned, not just commanded:**
- not credibly less safe than V06-A2 commanded to v*;
- and better than it on at least one of: unsafe, stiff/slow, late failures, cruise speed or time to 1 m (each with a significant CI).

**Startup preserved** (vs V06-A2 at 0.065):
- surge mean ≤ +3 mm, CI upper ≤ +5 mm;
- pitch peak mean ≤ +0.5°, CI upper ≤ +1.0°;
- pitch rate ≤ +5 °/s; roll ≤ +0.5°; roll rate ≤ +10 °/s;
- stops in 0–2 s not credibly worse;
- first-step success ≥ −0.03; stall ≤ +0.02; slip ≤ +2 mm/s; impact ≤ +0.2 BW.

**Handover** (1.4–3.0 s): pitch rate ≤ +5 °/s, roll rate ≤ +10 °/s, oscillations ≤ +0.3.

**Full walk at v*** (both protocols):
- unsafe not credibly worse than V06-A2 at 0.065, nor than Goal V2 at 0.05;
- stiff/slow: CI lower ≤ 0 and mean ≤ +0.05;
- hard landings ≤ 1 % of touchdowns and ≤ +0.003; 3 BW stops ≤ +0.01;
- startup failures and late failures each ≤ +0.02; worst cell ≤ +0.10;
- torque-clipped ≤ 0.5 %, p99 joint speed ≤ 0.88, p99 torque ≤ +0.10 of stall;
- 1 m success ≥ −0.03; cadence ≥ 0.9×.

**Videos** (Goal V2, V05-A, V06-A2, V06-B):
- `video_matched_robot/` and `video_matched_legacy/`: all four at the same command v*;
- `video_operating_robot/`: each at its own target;
- each folder has `startup_3s_0.25x.mp4` and `walk_1m.mp4`.

## Deployment compatibility (nothing on the Pi has been changed)

The controller at 50 Hz is three small MLPs: V05-A, plus two 116→128→64→8 networks, each run twice for mirror symmetry. That is well under 1 ms in NumPy on a Pi 4.

The rest is simple arithmetic:
- w(t) from the controller clock;
- the composition formula above.

The inputs are the IMU (with the existing 4 Hz gyro low-pass), servo feedback, the command, the gait clock and V05-A's own action. The servo delay is modelled in training (30–70 ms bus dead time, 55–70 ms in the stiff/slow corner). No simulator-only input is used.

## Commands (from `cd ~/Downloads/blue_bot_rl_mac`)

```bash
.venv/bin/python v06_stable_start/b/b_preflight.py --out runs_v2/v06b2_preflight_$(date +%Y%m%d_%H%M%S)
nohup caffeinate -i -m -s bash v06_stable_start/b/run_v06b2.sh > runs_v2/v06b2_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
grep -h "V06B dev\|STAGE PASSED\|STOPPING\|critic warm-up\|V06B select\|V06B review\|video ->\|\[V06B2\]\|PREFLIGHT" $(ls -t runs_v2/v06b2_sequence_*.log | head -1) | tail -30
```
