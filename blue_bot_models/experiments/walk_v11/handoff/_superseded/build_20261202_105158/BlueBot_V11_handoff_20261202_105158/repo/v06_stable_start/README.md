# V06 — Stable Startup + Progressive Acceleration

**Status: V06-A prepared, NOT trained. V06-B prepared and locked** (its launcher refuses until V06-A passes its gate).
Everything is simulation-only. Nothing on the Pi, in the deploy packages, or in any earlier experiment or checkpoint was
changed. The registry is `model_registry/V06_stable_start.json`.

## 1. Diagnosis: why every model lunges in the first 1–2 s

Evaluation only: `diag_startup.py` (5,104 episodes, V06_PROBE seeds, 16 per cell) and `diag_standability.py` (500 resets of
V05-A's own training environment). Results are in `results/diag_startup.md|json` and `results/diag_standability.json`.

Conventions:
- Pitch and roll are measured relative to t = 0; + = nose forward.
- **surge** = CoM travel ahead of the commanded distance in the first 0.6 s.
- *robot start* = the servos hold the home pose for 1.5 s, then gait phase 0 (what the Pi does after homing).
- *legacy* = the start every earlier review used (±0.05 rad reset joint noise, random gait phase).

### 1a. It is the policy residual, and it is the same in all four models

Robot start, 128 stressed episodes:

| | Goal V2 | Juan 500K | V04-A 500K | V05-A 450K | reference only (zero residual) |
|---|---|---|---|---|---|
| forward surge 0–0.6 s | 33.6 mm | 31.8 mm | 33.5 mm | **32.4 mm** | **0.7 mm** |
| peak forward pitch | 7.1° | 7.3° | 7.2° | **7.0°** | **0.35°** |
| peak pitch rate | 47 °/s | 46 °/s | 47 °/s | 46 °/s | 22 °/s |
| peak roll / roll rate | 5.1° / 85 °/s | 5.2° / 86 | 5.0° / 84 | 5.0° / 84 | 2.4° / 39 |
| first foot lift-off | 0.28 s | 0.32 s | 0.29 s | 0.30 s | 1.52 s |
| peak stance load | 1.50 BW | 1.66 | 1.50 | 1.49 | 0.95 |
| stance slip | 10.6 mm/s | 10.2 | 10.7 | 10.4 | 3.3 |
| sagittal residual 0–0.6 s (RMS) | 3.4° | 3.3° | 3.4° | 3.3° | 0 |

Paired, V05-A minus reference only, on identical physics: surge +31.7 mm (±2.7) and peak pitch +6.7° (±0.5).
The robot is pushed about 3 cm forward while the command is still about 0.005 m/s. All four policies descend from Goal V2's weights.

### 1b. What it is not

Each row is a paired difference on identical physics (V05-A; Goal V2, Juan 500K and V04-A agree).

| hypothesis | test | result |
|---|---|---|
| the 5 s speed ramp | command held at 0 (stepping in place) vs the ramp | +0.11° pitch, −0.35 mm surge: **independent of the ramp** |
| | command jumps to 0.065 at t = 0 | −1.0° pitch, +4.5 mm surge: small |
| initial joint-target discontinuity / reset noise | robot (settled, no snap) vs legacy start | the settled start makes it **worse**: +2.1° pitch, +11 mm surge. The legacy start's random phase and joint snap partly hide the lunge. |
| actuator delay | bus dead time 0 | −0.8° pitch, −5.7 °/s rate: **minor contributor** |
| gait reference / phase | reference alone at the robot start | no lunge: +0.35° pitch, 0.7 mm surge. On its own it drifts slightly backward (−4° by 2 s). |
| commanded vs achieved motion | sagittal tracking error 0–0.6 s | 1.9° (policy) vs 1.4° (reference). The servos follow; the commands themselves lunge. |

### 1c. Does the policy respond to balance perturbations?

A ±0.5 rad/s pitch-rate kick, with the + and − kicks compared on the same seed:

| | kick at 0.4 s (startup) | kick at 4.0 s (walking) |
|---|---|---|
| pitch split, V05-A | 8.0° | 8.0° |
| pitch split, reference only | 6.8° | 9.5° |
| residual response | 1.9° | 1.8° |

At startup the policy **amplifies** the disturbance relative to the bare reference. While walking it damps it slightly. Its feedback gain is small (about 2° of residual for a 29 °/s kick), so the startup motion is essentially open-loop.

### 1d. Root cause: the training distribution makes a pre-emptive lunge optimal

- **22 % of V05-A's own training starts cannot even stand still in the home pose.** With the servos simply holding home, these starts tip over 8° or fall, with a median onset of **0.31 s**.
  - Of 111 such starts, 68 are the fitted backward-fall case and 89 have CoM 20–35 mm behind (`diag_standability.json`).
  - Faster than 0.31 s, no feedback can rescue them: the servos have 65–110 ms of delay and tilt must first rise above the IMU noise. Only an immediate forward throw saves them.
  - The policy cannot recognise these starts at t = 0: the ±2.5° IMU offset hides absolute tilt and nothing has moved yet. So it throws forward on **every** start.
- **The costs are lopsided.** A start fall costs −10 plus all future reward (about 300 at γ = 0.99). The Goal SU pitch terms that V04 and V05 trained with are capped at 8 % of a ~3/step reward. That is why V04/V05 left the lunge unchanged.
- **The lunge really is what rescues those starts.** On the legacy start, unsafe-in-2 s is V05-A 0.06 vs reference-only 0.18; the reference tips backward at 0.4–0.8 s.
- **The real robot stands still in its home pose before every floor trial**, so it never begins in one of these unstandable states. It pays for the hedge on every start: the forward lunge (the 13° real-robot pitch at 0.9 s in floor trial 221432) and the rebound.

**Why V03's balance observations failed.** V03 added pitch/roll-change-since-start and a timer as zero-weight inputs, and their weights stayed at about 1 % of a normal input's.
- The missing piece was not information, it was incentive. In the starts that matter (unstandable), the attitude change arrives too late to act on. In the rest, withholding the lunge earned almost nothing.
- Zero-initialised inputs at lr 3e-5 receive no gradient worth following.
- **V06 changes the incentive and the training starts, not the sensors.** Its only new inputs are the controller clock and the cruising policy's own action.

### 1e. The naive startup controller fails (evaluation-only test)

This test gates V05-A's residual to 0 until 0.6 s and ramps it back by 1.4 s, so the reference alone does the start.
- It removes the surge (−31.7 mm) but makes the start **less safe**:
  - unsafe within 2 s: +0.086 (±0.049);
  - unsafe within 8 s: 0.11 → 0.21;
  - backward pitch: −2.9°;
  - roll: +1.2°.
- In the backfall cell, both the reference and ungated V05-A have 0 stops, but the gated handover has 0.375.
- **The handover itself causes the failures.** When V05-A takes over it still fires its own startup motion, out of sync with the state.
- So a scripted blend or a longer ramp is rejected, and any handover has to be learned.

## 2. Architecture decision

| | Option A: targeted PPO fine-tuning of V05-A | **Option B: learned startup correction on the frozen V05-A (chosen)** |
|---|---|---|
| what is trained | all of V05-A's weights | a small correction network (116 → 128 → 64 → 8) whose output is added during 0–2.5 s |
| cruising after 2.5 s | can drift. Every update touches the gait that just passed the V05 gate, and the KL budget is shared between startup and walking | **bit-identical to V05-A, by construction** (w(t) = 0) |
| step-0 behaviour | V05-A | V05-A (zero-initialised output; checked: max \|δ\| = 0, critic equals V05-A's exactly) |
| handover | implicit | learned: each episode is paid for the state it hands to V05-A (3.5 s V05-A continuation inside the last step) |
| authority | unbounded | bounded: ±0.6 action units = ±8.6° joint target, fading out 1.5–2.5 s |
| robot | unchanged controller | one more small MLP and the controller's clock (all inputs already on the Pi) |

Option B is less likely to damage walking, so V06-A uses it. Both options need the same corrected training starts.

**Composite:** `a = clip(a_V05A(obs) + 0.6 · w(t) · δ(x), −1, 1)`
- w = 1 to 1.5 s, cosine to 0 at 2.5 s.
- x = [V05-A's normalized actor obs (106), w, t/2.5, a_V05A (8)] for the actor, plus 31 privileged inputs for the critic only.
- Mirror symmetry is extended from V05-A's maps.

**Training starts (`v06_env.py`):**
- **robot (80 %):** settle for 0.5–1.5 s. Unstandable starts are resampled, because the real robot stands before every trial. Gait phase 0 with p = 0.5. A torso kick with p = 0.5: ±12 °/s pitch and ±8 °/s roll.
- **legacy (20 %):** V05-A's start unchanged, unstandable starts included, so the correction cannot get worse there.
- **Unchanged from V05Env:** CoM −35..+25 mm, ankle lean, ±2.5° IMU pitch offset and 1.5° tilt bias, correlated stiff/slow servos, 30–70 ms bus delay, friction, mass.

**Objective:** V05-A's full reward (V04 touchdown terms, slip, edge, progress, pace) plus bounded startup costs while t ≤ 2.5 s:
- forward surge beyond 10 mm (and backward drift beyond 15 mm);
- pitch beyond 2° and pitch rate beyond 25 °/s; roll beyond 2° and roll rate beyond 40 °/s;
- **anti-exploit:**
  - a stall cost after 1.6 s if no foot has lifted;
  - a −5 penalty if fewer than 2 alternating steps are taken by 2.5 s;
  - a small correction-size and smoothness cost;
  - V05-A's slip, edge and touchdown costs still apply, so dragging, shuffling and slow first steps are not free.

**PPO:** the standing conservative limits.
- lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, rollout 8 × 512, batch 1024.
- Correction std 0.15, applied std 0.09.
- 41k-step critic warm-up; the startup-cost level ramps 0 → 1 over 100k steps.
- 500k learner steps (about 4,000 startups), checkpoints every 50k.

**Early stop:** two consecutive BAD development checkpoints (see `v06_train.py`), or PPO instability. BAD is any of:
- worse unsafe rate (legacy or robot);
- worse stiff/slow, hard landings, 3 BW stops, late failures or startup stops;
- a deeper backward pitch;
- less forward progress or refusing to walk;
- stall or lower first-step success;
- slower cadence.

## 3. What qualifies V06-A for faster walking (the gate in `v06_post.py`)

Locked final on V06_FINAL (40 seeds per cell, never used before):
- Goal V2 and V04-A at 0.05 m/s; V05-A and V06-A at 0.065 m/s;
- both start protocols.

**All** of the following must hold.

**Startup** (robot protocol, standable starts, paired V06-A − V05-A):
- forward surge cut by ≥ 50 %, CI upper < 0;
- forward pitch peak −2.0° or more, CI upper < 0;
- pitch-rate peak CI upper < 0, or pitch RMS −30 %;
- backward pitch no more than 1.5° deeper;
- roll ≤ +1°, roll rate ≤ +10 °/s;
- stops in 0–2 s not credibly worse (CI lower ≤ 0, mean ≤ +0.02, CI upper ≤ +0.05);
- first-step success ≥ V05-A − 0.03; stall ≤ +0.02;
- startup slip ≤ +2 mm/s; startup impact ≤ +0.2 BW.

**Full walk at 0.065** (both protocols):
- unsafe not credibly worse than V05-A **and** than Goal V2 at 0.05;
- stiff/slow not worse;
- hard landings ≤ 1 % of touchdowns and ≤ V05-A + 0.003; 3 BW stops ≤ +0.01;
- late failures ≤ +0.02;
- forward ≥ 0.95×, cruise ≥ 0.95×, cadence ≥ 0.9×, 1 m success ≥ −0.03, time to 1 m ≤ +1 s.

On PASS, `results/V06A_PASSED.json` is written, and only then will `run_v06b.sh` / `v06b_train.py` train.

## 4. V06-B (prepared, locked)

**Learner:** the cruising policy (from V05-A 450K), with the promoted V06-A correction frozen in the env. Its startup costs stay on, so speed that worsens the start is paid for.

**Stages:**
- 0.065 hold 50k → 0.070 → 0.075, each with a 50k ramp and ≥ 100k at the target;
- the cap is frozen while a checkpoint is WARN or BAD;
- a stage fails if it is not passed within 250k steps;
- 0.080 runs only with `ALLOW_080=1`, after 0.075 passes.

**Guard vs V06-A at 0.065:**
- unsafe +0.07; hard landings +0.010; late failures +0.05;
- startup: surge +10 mm, pitch +1.5°, rate +10 °/s, roll +1°, oscillations +0.5, stops +0.04;
- actuators: ≤ 0.5 % torque-clipped, p99 joint speed ≤ 88 % of no-load;
- cruise ≥ 0.9 × the cap.

**Final:** `v06_post.py --mode B` on V06B_FINAL. A speed gain is required: cruise ≥ 1.05× V06-A with CI lower > 0.

## 5. Files

| file | purpose |
|---|---|
| `v06_common.py` | start conditions (legacy / robot / settle / phase 0 / cmd0 / instant / nodelay / stand), standability check, per-tick startup trace and recorder, startup metrics |
| `diag_startup.py`, `diag_standability.py` | the diagnosis (evaluation only) |
| `v06_startup.py` | window, observation layout, mirror maps, frozen base, correction module, composite policy |
| `v06_env.py` | V06-A training env (start states, startup costs, V05-A continuation) |
| `v06_train.py` | V06-A pilot (build, development guard, early stop, `--dry-run`) |
| `v06_eval.py` | V05 evaluator + start protocols + composite policies + `st_` startup metrics |
| `v06_post.py` | selection → locked final → gate → REVIEW.md / review.json → registry → videos (`--mode B` for V06-B) |
| `v06_video.py` | 4 panels: Goal V2, V04-A, V05-A, V06. `startup_3s_0.25x.mp4` (first 3 s at quarter speed) + `walk_1m.mp4` |
| `v06b_env.py`, `v06b_train.py`, `run_v06b.sh` | V06-B (locked until V06-A passes) |
| `v06_preflight.py` | 15 checks, no training (~30 s) |
| `run_v06a.sh` | preflight → pilot → post → videos |

## 6. Commands (from `cd ~/Downloads/blue_bot_rl_mac`)

```bash
.venv/bin/python v06_stable_start/v06_preflight.py --out /tmp/v06_preflight_$(date +%H%M%S)
.venv/bin/python v06_stable_start/v06_train.py --run-dir /tmp/v06_dry --dry-run | tail -1
nohup caffeinate -i -m -s bash v06_stable_start/run_v06a.sh > runs_v2/v06a_sequence.log 2>&1 &
grep -h "V06 dev\|STOPPING\|critic warm-up\|V06 select\|V06 review\|video ->\|\[V06\]" runs_v2/v06a_sequence.log | tail -30
```

To stop: `pkill -f run_v06a.sh; pkill -f v06_train.py`.

**Reports:** `v06_stable_start/results/review_<time>/REVIEW.md` and `review.json`; the exact folder is written to `results/LATEST_REVIEW.txt`.

**Videos** (in the review folder): `video_robot/startup_3s_0.25x.mp4`, `video_robot/walk_1m.mp4`, and the same under `video_legacy/`.

**Deployment note:** a promoted V06-A would need the correction network and its 2.5 s window added to the Pi controller. This has not been done.
