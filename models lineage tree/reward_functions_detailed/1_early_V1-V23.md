# Reward functions, early era (V1 – V23)

> Detailed derivation, transcribed from the training code. **Code paths are relative to [`blue_bot_models/`](../../blue_bot_models/)** (the published training workspace); line numbers refer to the files as published on 2026-12-21. Summary of all eras: [`../reward_functions.md`](../reward_functions.md).

These are the training rewards of the early Blue Bot walking controllers, from the first per-term reward (V1) to the Pi-feasible gaits (V22/V23). Blue Bot is an 8-servo MuJoCo biped trained with PPO (stable-baselines3).

- **Source of the formulas.** Every formula is transcribed from the environment code.
- **Source of the coefficients.** Every coefficient is the value in the **saved run config of the named checkpoint**. Where that differs from the code default, the text says so.
- **Paths** are relative to the workspace root, which is `blue_bot_models/` in this repository.

## Conventions (all sections)

**Timing and units**
- One policy tick is $dt = 0.02$ s (50 Hz), made of $n_s = 20$ physics sub-steps of 1 ms.
- Every reward below is **per tick**. No term is multiplied by $dt$ unless written.
- $W$ = body weight in N. Forces "in BW" are $F/W$.
- $(x)^+ = \max(x,0)$.

**Body state**
- $g=(g_x,g_y,g_z)$ is the unit gravity vector in the robot frame (x forward, y left, z up). Upright is $(0,0,-1)$, so $g_x^2+g_y^2=\sin^2(\text{tilt})$.
- Pitch is $\theta=\operatorname{atan2}(g_x,-g_z)$ and roll is $\varphi=\operatorname{atan2}(\pm g_y,-g_z)$, in degrees. $\omega$ is the true body angular rate (rad/s).
- $\psi$ = heading error, i.e. yaw minus commanded heading, wrapped.

**Joints and servos**
- $q,\dot q$: 8 joints. Per leg: hip roll, hip pitch, knee, ankle pitch.
- $\tau_{jk}$: servo torque of joint $j$ at sub-step $k$.
- $\tau^{stall}_j$ = 3.43 N·m and $\omega^0_j$ = 5.8 rad/s nominal, randomised per episode.
- $q^{lo},q^{hi}$: symmetric training limits. From Goal V2 on, the ankle is floored at −19.8°.
- $a_t\in[-1,1]^8$: the PPO action.

**Gait measurements (Goal V2 onward, `repo/blue_bot_rl/v2/gait.py:31-35, 104-153`)**
- $F_f$ = load of foot $f$: the sum of contact normal forces.
- A **real step**: the foot unloads (< 0.02 BW), stays in the air for ≥ 60 ms with a peak sole clearance ≥ 5 mm, and touches down again (> 0.10 BW).
- An **alternating** real step is made by the other foot than the previous real step.
- **Slip speed** $v^{slip}_f$: the horizontal displacement, over one tick, of the foot's material point that sat at the previous contact centroid, divided by $dt$. It is counted while $F_f\ge0.2$ BW.

**Reward normalisation (SB3 `VecNormalize`)**

```math
\tilde r_t=\operatorname{clip}\!\Big(r_t\big/\sqrt{\sigma^2_R+10^{-8}},\,-10,\,10\Big)
```

$\sigma^2_R$ is the running variance of the discounted return, with γ = 0.99. These settings were read from the saved pickles:

| models | `norm_obs` | `norm_reward` | `clip_reward` | γ | $\sigma_R$ |
|---|---|---|---|---|---|
| Goal V2, V04‑A, V05‑A | True | True | 10 | 0.99 | ≈ 102 ($\sigma^2_R$ ≈ 1.05·10⁴) |
| V06‑A2, V06‑B3, V7, V8 | False | True | 10 | 0.99 | — |

- Goal V2's normaliser is created in `repo/blue_bot_rl/v2/training_v2.py:20`. V04 and V05 reload the parent's (`repo/v04_impact_robust/v04_train.py:210`).
- The V06‑A2 learner gets a new one (`repo/v06_stable_start/a2/a2_train.py:230`).
- V7 and V8 build a new one but copy the parent's `ret_rms` (`experiments/walk_v7/v7/v7_train.py:65-73`, `experiments/walk_v8/v8/v8_train.py:71-79`).

**Action composition (residual control, Goal V2 and every later model; `repo/blue_bot_rl/v2/env_v2.py:94-108`).** The action is a low-passed **residual on a parametric stepping reference**:

```math
q^{tgt}_t=\operatorname{clip}\!\big(q^{ref}(\phi_t,v^{cmd}_t,t;\,A)+0.25\,\bar a_t,\ q^{lo},\ q^{hi}\big),\qquad \bar a_t=0.6\,a_t+0.4\,\bar a_{t-1}
```

- $q^{ref}$ (`repo/blue_bot_rl/v2/reference.py:140-175`) has period $P$ = 0.5135 s, swing fraction 0.397, swing lift 8.57 mm, crouch 12.8 mm and sway 3.28°.
- The amplitude $A$ (`ref_amp`) and a 1 s smoothstep ramp from home scale the sway, stride, crouch, lift and abduction. The joint angles then come from 2-link IK, so this is **not** literally home + A·(ref − home).
- The stride is $A\,v^{cmd}(1-0.397)P$.
- $A$ = 0.7325 from Goal V2 on (curriculum value, frozen).
- $q^{tgt}$ then passes through the single-bus delay model (30–70 ms dead time) and the PD / torque–speed servo model.

**Lineage of the named models**

| model | what PPO trains | env class (reward) | named checkpoint |
|---|---|---|---|
| V1 | absolute joint offsets | `BlueBotEnv` + `rewards.py` | `runs/walk_20m` (not in this workspace) |
| Goal V2 | residual on the reference | `BlueBotGoalEnv` (v2 + robust + goal v2) | `repo/runs_v2/walk_v2_goal2_5m/best_goal_policy` (5000k of the goal run, 21.0M total) |
| V04‑A | same policy, fine-tuned | `V04Env` ← V03 ← SS10M ← GoalSS ← Juan ← Goal V3.1 (level 0) | `repo/runs_v2/v04_A_v2/checkpoints/checkpoint_500k` |
| V05‑A | same policy, fine-tuned | `V05Env` | `repo/runs_v2/v05_A_cons/checkpoints/checkpoint_450k` |
| V06‑A2 | startup correction δ on frozen V05‑A | `V06A2Env` | `repo/runs_v2/v06_A2_startup/checkpoints/checkpoint_400k` |
| V06‑B3‑A | cruise residual ρ on frozen V05‑A + A2 | `V06B3Env` | `repo/runs_v2/v06_B3_A/checkpoints/checkpoint_300k` |
| V7 | residual e on frozen V06‑B3‑A | `V7Env` | `experiments/walk_v7/runs/v7_A`, best-safe 400k |
| V8‑C | residual e on frozen V05‑A + A2 | `V8Env` | `experiments/walk_v8/runs/v8_C`, best-safe 8500k |
| V9 – V23 | the same e, continued | scorers R9 … R13 (+ V21/V22/V23 shaping) | see their sections |

---

## V1 — original per-term reward (`repo/blue_bot_rl`)

*What it is: a "Juan learns to walk"-style multiplicative reward. Task terms are gated by speed tracking and by a stepping gate; 29 penalties sit inside one exponential; the joint targets are absolute.*

**Weights used.** These are the `RewardWeights` code defaults (`repo/blue_bot_rl/config.py:65-118`).
- The V1 run config (`runs/walk_20m`) is **not in this workspace**. The copy of the V1 weights embedded in Goal V2's config (`base.rewards`) equals the defaults.
- Stage `walk`: straight 0.05 m/s and nominal physics.
- Gait clock: period $T_g$ = 0.8 s (shortening to 0.5 s at 0.4 m/s), swing ratio 0.45, swing height $h^{\ast}$ = 20 mm.

**Action** (`repo/blue_bot_rl/env.py:302-307`): $q^{tgt}=\operatorname{clip}(q^{home}+0.5\,\bar a_t)$, with $\bar a_t=0.5a_t+0.5\bar a_{t-1}$.

```math
r_t=\Big(0.2+T_t\,G_t\big[\,2.0+R^{latyaw}_t+R^{head}_t+R^{contact}_t+R^{clear}_t\big]\Big)\exp\!\Big(-\sum_{i=1}^{29}P_{i,t}\Big)-10\cdot\mathbb{1}[\text{fall or break}]
```

```math
T_t=0.7\,e^{-\epsilon_t^2/0.25}+0.3\,e^{-\epsilon_t^2/1.0},\qquad \epsilon_t^2=\frac{(v_x-v^{cmd}_x)^2+(v_y-v^{cmd}_y)^2}{\max(|v^{cmd}_x|,\,0.05)^2}
```

**Task terms.** All are multiplied by $T_t G_t$; the constant 2.0 is `tracking_vel`.
- $R^{latyaw}=0.5\exp(-[(v_y-v^{cmd}_y)^2+0.25(\omega^{w}_z-\omega^{cmd}_z)^2]/0.02)$.
- $R^{head}=1.0\exp(-\psi^2/0.05)$.
- $R^{contact}=1.0\cdot\frac12\sum_f\mathbb{1}[c_f=\lnot s_f]$.
  - $c_f$ = 1 if the foot's 1 ms peak force over the tick is > 0.05 BW.
  - $s_f$ = 1 if the foot's clock phase is < 0.45. The clock phase is $\phi \bmod 1$ for foot 0 and $(\phi+0.5)\bmod 1$ for foot 1.
- $R^{clear}=0.5\cdot\frac12\sum_f s_f\exp(-((h_f-0.02)/0.01)^2)$, where $h_f$ = the sole's lowest point above its home height.
- **Stepping gate** $G_t$:
  - $G_t=1$ if the command is ≤ 0.02 m/s or standing;
  - otherwise $G_t=0.2+0.8\,\big(\tfrac12\sum_f\mathbb{1}[t-t^{air}_f<1.25\,T_g]\big)\cdot(1\text{ if the last two touchdowns alternate, else }0.5)$.
  - $t^{air}_f$ = the last time foot $f$ was out of contact and > 12 mm high (`env.py:697-704`).

**Penalties** $P_i$ (all inside the exponential; `repo/blue_bot_rl/rewards.py:44-182`)

| term | formula | term | formula |
|---|---|---|---|
| path_offset | $2\min(y^2,1)$ | lateral_velocity | $4(v_y-v^{cmd}_y)^2$ |
| orientation | $2(g_x^2+g_y^2)$ | ang_vel_xy | $0.05(\omega_x^2+\omega_y^2)$ |
| lin_vel_z | $0.5\,v_z^2$ | base_height | $50\min(h_{com}-h_{home},0)^2$ |
| knee_hyperextension | $5\sum_{knee}(-q)^+$ | hip_roll | $1\sum_{roll}q^2$ |
| hip_roll_inward | $5\sum_{roll}(-s^{out}q)^+$ | action_rate | $0.5\,\overline{(a_t-a_{t-1})^2}$ |
| action_acc | $0.2\,\overline{(a_t-2a_{t-1}+a_{t-2})^2}$ | joint_acc | $10^{-6}\,\overline{\ddot q^2}$ |
| joint_speed | $0.5\,\overline{(\dot q/\omega^0)^2}$ (mean over joints and sub-steps) | servo_load | $0.5\,\overline{(\tau/\tau^{stall})^2}$ (mean over joints and sub-steps) |
| servo_saturation | $1.0\times$ share of (joint, sub-step) torques clipped by the torque–speed envelope | servo_overload | $\frac{30}{n_s}\sum_{j,k}\big((\lvert\tau\rvert-0.8\tau^{stall})^+/\tau^{stall}\big)^2$ |
| backdrive | $\frac{5}{n_s}\sum_{j,k}(\lvert\dot q\rvert/\omega^0-1)^+$ | impact | $3\sum_f\operatorname{clip}(F^{peak,1ms}_f/W-1.5,0,3)$ |
| foot_slip | $3\sum_f \mathbb{1}[\text{on floor}]\,\lVert v^{sole}_{f,xy}\rVert^2$ | joint_limits | $5\sum_j[(q^{lo}_j+m_j-q_j)^++(q_j-q^{hi}_j+m_j)^+]$, $m_j=0.05(q^{hi}_j-q^{lo}_j)$ |
| feet_distance | $5\,(0.085-y_{feet})^+$ | leg_collision | $2\times$ number of leg–leg contacts |
| energy | $0.01\sum_{j,k}\lvert\tau\dot q\rvert\,\Delta t_{phys}/dt$ (mean power, W) | symmetry | $3[\overline{(q_L-Mq_R^{t-T/2})^2}+\overline{(q_R-Mq_L^{t-T/2})^2}]$ |
| gait_mismatch | $0.5\cdot\frac12\sum_f\mathbb{1}[c_f\ne\lnot s_f]$ | footstep | $1\cdot\min(n^{td}_t,(n^{td}_{last\ cycle}-2)^+)$ |
| reversals | $0.1\times$ joints whose velocity sign flipped (beyond 0.2 rad/s) | stand_still | $1.5\operatorname{clip}(1-v_x/(0.5v^{cmd}_x),0,1)$ if $v^{cmd}_x$ > 0.02 |
| stand_pose | $20\,\overline{(q-q^{home})^2}$, standing commands only | | |

Notes on the penalties:
- $y$ = lateral offset from the commanded line; $v_z$ = vertical root speed.
- `symmetry`, `gait_mismatch`, `footstep`, `reversals` and `stand_pose` are **set to 0 while "recovering"**: within 1 s of a push, or at tilt > 8° (`rewards.py:190, 209-212`).
- $\overline{\cdot}$ denotes the mean over joints.

**Termination** (`env.py:585-589`). The episode ends with −10 on a **fall** or a **break**. Episodes are 20 s.
- **Fall:** a non-foot geom touches the floor, $g_z>-0.6$, or the CoM height drops below 0.5 × home.
- **Break:**
  - the *raw 1 ms* foot force exceeds 3 BW;
  - a joint exceeds 1.3 $\omega^0$ while $\lvert\tau\rvert$ > 0.5 $\tau^{stall}$;
  - leg–leg penetration exceeds 4 mm.

The v2 diagnosis found that the raw 1 ms 3 BW stop ended almost every real footstep.

**Code.** `repo/blue_bot_rl/rewards.py`: task terms 18-37, penalties 44-182, `tracking_factor` 193-197, `compute` 200-214. `repo/blue_bot_rl/env.py`: `_actuate` 302-341, `_measure` 638-713, `step` 575-617.

---

## Goal V2 — reference-guided residual reward + robust and goal terms

*What changed vs V1:*
- *The multiplicative form is kept, with a new task set tied to a validated stepping reference: imitation, contact schedule, swing clearance, a bonus per **real alternating** step, cycle-averaged speed tracking, and upright.*
- *The robust layer pays each step's forward advance.*
- *The goal layer pays world-frame progress to a target, a success bonus and a stay term, and adds heading / yaw-rate / steering-bias penalties and the real floor stop rules.*
- *The impact penalty and the break rule use a 5 ms filtered force.*

**Run / weights used.** `repo/runs_v2/walk_v2_goal2_5m/best_goal_policy`: `config_v2.json` (`rewards`, `robust`, `robust.goal`, version 2) and `curriculum.json`.
- $A$ = 0.7325 and imitation weight $\lambda_{im}$ = 0.465. Both are frozen: the robust layer switches the reliance curriculum off.
- Episodes are 40 s.
- Target $D$ = 0.25, 0.5 or 1.0 m. Shares move from (0.45, 0.35, 0.20) to (0.15, 0.20, 0.65).
- The command $v^{cmd}$ comes from an open-loop goal controller: 0.01 m/s² ramps, cruise 0.05 m/s, then 0 once the integrated distance reaches $D$.

```math
r_t=\Big(0.3+R^{im}_t+R^{cm}_t+R^{clr}_t+R^{step}_t+R^{trk}_t+R^{up}_t+R^{adv}_t+R^{prog}_t+R^{succ}_t+R^{stay}_t\Big)\exp\!\Big(-\sum_i P_{i,t}\Big)-10\cdot\mathbb{1}[\text{stop}_t]
```

**Task terms**

```math
R^{im}_t=1.0\cdot0.465\cdot\exp\!\Big(-\tfrac18\lVert q_t-q^{ref}_t\rVert^2/0.02\Big),\qquad R^{trk}_t=1.0\,\exp\!\big(-((\bar v_x-v^{cmd})/0.03)^2\big),\qquad R^{up}_t=0.4\,\exp\!\big(-(g_x^2+g_y^2)/0.01\big)
```

```math
R^{clr}_t=\frac{1.2}{|S_t|}\sum_{f\in S_t}\exp\!\Big(-\big((h^\ast_f-h_f)^+/0.006\big)^2\Big),\qquad h^\ast_f=A\cdot\operatorname{smoothstep}(t/1\,\text{s})\cdot 0.008569\cdot\ell(u_f),\quad S_t=\{f:\ h^\ast_f>0.25\cdot0.008569\,A\}
```

- $\bar v_x$ (and $\bar v_y$) is the cycle-averaged speed along the commanded heading: $\bar v\leftarrow\bar v+\tfrac{dt}{P}(v-\bar v)$, with $dt/P$ = 0.0390 (`env_v2.py:156-158`).
- $R^{cm}=0.6\cdot\min(t/1\,\text{s},1)\cdot\frac12\sum_f\mathbb{1}[\text{scheduled swing}\ ?\ F_f<0.02W : F_f>0.10W]$.
- $h_f$ = the sole's lowest point above the floor. $\ell(u)$ is the reference's raised-cosine lift profile (peak at $u$ = 0.459). $R^{clr}=0$ when $S_t$ is empty.
- $R^{step}=3.0\cdot\mathbb{1}[\text{new alternating real step}]$.
- $R^{adv}=\sum_f 2.0\cdot\operatorname{clip}\big(\hat e\cdot(p_f-p_f^{prev})/(v^{cmd}P),-1,1.5\big)$ (robust layer, `env_robust.py:139-152`):
  - paid on a new alternating real step of foot $f$ when $v^{cmd}$ > 0.005;
  - $p_f^{prev}$ = that foot's position at its previous real step;
  - $\hat e$ = the commanded heading.
- **Goal terms** (`env_goal.py:251-267`). $d_t$ = the true world distance to the target.
  - $R^{prog}=3.0\cdot\operatorname{clip}\big((d_{t-1}-d_t)/(0.05\,dt),-1,1.5\big)$.
  - $R^{succ}$ = **50 once**, when $d<0.10$ m with tilt < 10° has held for 1 s.
  - $R^{stay}$ = after success, +0.5 inside 0.10 m and −0.5 outside.
- **All of these sit inside the multiplication by $e^{-\sum P}$**, including the 50-point success bonus.

**Penalties** $P_i$. Weights are from the run config; code is `rewards_v2.py:57-113` and `env_goal.py:269-282`.

| term | formula | term | formula |
|---|---|---|---|
| slip | $100\sum_f\big(\operatorname{clip}(F_f/W,0,1)\,v^{slip}_f\big)^2$ | lateral_offset | $8\min(y^2,0.05)$ |
| lateral_velocity | $6\,\bar v_y^2$ | yaw | $4\,\psi^2$ (rad) |
| orientation | $2(g_x^2+g_y^2)$ | ang_vel_xy | $0.02(\omega_x^2+\omega_y^2)$ |
| leg_collision | $2\times$ leg–leg contacts | joint_limits | $20\sum_j[(q^{lo}_j+m_j-q_j)^++(q_j-q^{hi}_j+m_j)^+]$ |
| servo_load | $0.5\cdot\frac18\sum_j\sum_{k=1}^{20}(\tau_{jk}/\tau^{stall}_j)^2$ | servo_overload | $\frac{30}{n_s}\sum_{j,k}\big((\lvert\tau\rvert-0.8\tau^{stall})^+/\tau^{stall}\big)^2$ |
| backdrive | $\frac{5}{n_s}\sum_{j,k}(\lvert\dot q\rvert/\omega^0-1)^+$ | impact | $2\operatorname{clip}(\hat F_t-1.5,0,3)$ |
| action_rate | $0.3\,\overline{(a_t-a_{t-1})^2}$ | residual | $0.1\,\overline{a_t^2}$ |
| heading_barrier | $3\big((\lvert\psi\rvert_{deg}-10)^+/10\big)^2$ | yaw_rate | $0.5\,\omega_z^2$ |
| residual_asym | $0.5\,(b_t/0.05)^2$, with $b_t\leftarrow b_{t-1}+\tfrac{dt}{P}\big(0.25(\bar a_{t,\text{hipL}}-\bar a_{t,\text{hipR}})-b_{t-1}\big)$ | | |

- $\hat F_t$ = the largest 5 ms moving-average foot force within the tick, in BW (`env_v2.py:137-140`).
- **Doubt:** `servo_load` sums the 20 sub-steps without dividing by $n_s$. V1 divided by $n_s$. This is transcribed as coded (`rewards_v2.py:92-93`, `env_v2.py:147`).

**Termination and truncation.** Each event costs −10 once, **outside** the multiplication (`env_v2.py:164-170`, `env_goal.py:217-229`).
- **Fall:** a non-foot geom touches the floor, $g_z>-0.6$, or the CoM drops below 0.5 × home.
- **Break:**
  - 5 ms-filtered foot force > 3 BW;
  - loaded over-speed, i.e. > 1.3 $\omega^0$ at > 0.5 $\tau^{stall}$;
  - leg penetration > 4 mm.
- **Floor stop rules:** tilt > 15°, $\lVert\omega\rVert$ > 3 rad/s, or $\lvert\psi\rvert$ > 20°.
- Truncation: at 40 s, or 3 s after success.

**Code.**
- `repo/blue_bot_rl/v2/rewards_v2.py`: imitation 17-19, contact_match 22-27, clearance 30-38, step_event 41-42, tracking 45-46, upright 49-50, penalties 57-113, `compute` 120-136.
- `repo/blue_bot_rl/v2/env_v2.py:150-195`.
- `repo/blue_bot_rl/v2/env_robust.py:139-152`.
- `repo/blue_bot_rl/v2/env_goal.py`: goal terms 251-267, penalties 269-282, stop rules 201-249.

---

## V04 — impact-robust walking (arm A_v2)

*What changed vs Goal V2:*
- *Per-touchdown costs measured at physics rate are subtracted from the reward: near-miss hard landings, too-short double support, and fast sole descent.*
- *Two bounded late-walking penalties (pitch, stance slip) are added inside the exponential.*
- *The intermediate layers this env inherits add a few terms: the Goal SU startup terms, a foot-edge startup term, and an ankle-floor margin.*

**Run / weights used.** `repo/runs_v2/v04_A_v2/checkpoints/checkpoint_500k_config.json` and `_curriculum.json`.
- The parent is Goal V2 (weights, VecNormalize and curriculum), with Goal V2's own reference: crouch 12.8 mm, `robust.v04.reference = "v2"`.
- Mass: 1.66–1.76 kg measured placements. CoM fore-aft −35…+25 mm.
- Training: 500k steps, lr 3e-5, clip 0.1.
- Levels at 500k: $\lambda_{SU}$ = 1.0 (ramped 0 → 1 over 150k), $\lambda_{04}$ = 1.0 (ramped 0.25 → 1 over 100k), V3.1 level 0, pace level 0 (`v04_train.py:48, 97-102`).

**Inherited layers in the class chain** `V04Env → V03Env → SS10MEnv → GoalSSEnv → BlueBotJuanEnv → BlueBotStartupEnv → BlueBotGoal31Env → Goal3 → Goal V2`:
- **Goal V3.1 at level 0** reproduces Goal V2's terms exactly, plus an `ankle_margin` barrier that is not level-scaled (`env_goal31.py:113-127`).
- **Goal SU** adds bounded startup terms, at level $\lambda_{SU}$ (`env_startup.py:137-242`).
- **SS10M** adds `ss_edge`, plus pace terms that are off at pace level 0 (`env_ss10m.py:119-157`).
- **V03** adds no reward term, only actuator and startup randomisation.

```math
r_t=\Big(0.3+\sum R^{GV2}_t+\lambda_{SU}\,w_{SU}(t)\,\beta^+_t\sum_{k}U_{k,t}\Big)\exp\!\Big(-\sum P^{GV2}_t-P^{ank}_t-\lambda_{SU}\,w_{SU}(t)\big[\beta^-_t\textstyle\sum_k B_{k,t}+E_t\big]-\lambda_{04}\big(P^{pitch}_t+P^{slip}_t\big)\Big)-\lambda_{04}\sum_{e\,\in\,\text{closed}_t}C^{td}_e-10\cdot\mathbb{1}[\text{stop}_t]
```

$\sum R^{GV2}$ and $\sum P^{GV2}$ are the Goal V2 task and penalty sets with the same weights.

**V04 touchdown cost** (`repo/v04_impact_robust/touchdown.py:87-100`). It is subtracted **outside** the exponential when the event's 80 ms window closes (`v04_env.py:145-163`).

```math
C^{td}_e=10\,\operatorname{clip}\!\Big(\frac{\hat F^{peak}_e-2.0}{1.0},0,1\Big)^2+4\,\operatorname{clip}\!\Big(\frac{40-DS_e}{40},0,1\Big)+1\,\operatorname{clip}\!\Big(\frac{-v_{z,e}-350}{200},0,1\Big)
```

- An event = a foot that was unloaded (< 0.02 BW) for ≥ 30 ms and then exceeds 0.05 BW.
- $\hat F^{peak}$ = the maximum 5 ms moving-average force on that foot over 80 ms (BW).
- $DS$ = ms until the other foot unloads (< 0.02 BW). The transfer cost is 0 if the other foot is still loaded after 80 ms.
- $v_z$ = the sole's mean vertical speed over the 10 ms before contact (mm/s).

**V04 bounded penalties** (`v04_env.py:124-142`, with $\operatorname{bnd}(x,c)=c\tanh(x/c)$):
- $P^{pitch}=\mathbb{1}[t>2\,\text{s}]\operatorname{bnd}\big(((\lvert\theta\rvert-7)^+/4)^2+((\lvert\omega_y\rvert_{deg/s}-40)^+/40)^2,\ 0.05\big)$, using absolute pitch.
- $P^{slip}=\mathbb{1}[\lambda_{pace}\le0]\operatorname{bnd}\big(((s-15)^+/30)^2,\ 0.03\big)$, where $s$ = the largest slip speed (mm/s) among feet with $F$ > 0.10 BW.

**Ankle margin** (V3.1): $P^{ank}=1.0\sum_{ankles}\big((q^{lo}_a+2^\circ-q_a)^+/2^\circ\big)^2$, on the **measured** angle, with $q^{lo}_a=\max(q^{lo},-19.8^\circ)$.

**Goal SU startup terms.** These are $U$ (positive) and $B$ (penalties), applied in the first seconds only. The stage weight $w_{SU}(t)$ is:
- 1 in stance ($t$ < 0.25 s);
- 1 in the first-step stage, until 2 alternating real steps or 1.6 s;
- then a linear fade over 1.0 s;
- then 0.

Each penalty is $B_k=\operatorname{bnd}\big(((\lvert x_k\rvert-d_k)^+/s_k)^2,\ c_k\big)$, with the dead zone $d_k$ taken from stage 1 or from stages 2–3:

| $x_k$ | dead (stage 1 / 2–3) | scale | cap |
|---|---|---|---|
| roll (deg) | 1.5 / 3.0 | 2.0 | 0.04 |
| roll rate (deg/s) | 25 / 45 | 40 | 0.04 |
| CoM lateral speed (mm/s) | 50 / 130 | 100 | 0.04 |
| CoM lateral excursion from start (mm) | 10 / 18 | 10 | 0.03 |
| pitch change from start (deg) | 1.5 / 2.5 | 3.0 | **0.08** |
| pitch rate (deg/s) | **20 / 35** | 40 | **0.06** |
| max hip-roll rate (deg/s) | 40 / 70 | 60 | 0.03 |
| swing-foot lateral excursion since lift-off (mm) | 8 / 8 | 8 | 0.03 |
| loaded-foot slip (mm/s) | 15 / 20 | 30 | 0.02 |
| RMS action change, 0 in stage 1 | 0 / 0.25 | 0.25 | 0.02 |

- Bold entries are the "SS" sagittal caps that GoalSS raised over Goal SU's defaults (0.03 / 0.02; 25 / 45 deg/s).
- `no_step` = 0.15 is added if $t\ge1.2$ s with no real lift yet, in stages 2–3.
- $\beta^-=\min(1,0.2/\sum_k B_k)$: the penalty budget is 0.2.

The positives $U$ (budget 0.5, $\beta^+=\min(1,0.5/\sum U^+)$) are:
- `transfer`: $0.08\operatorname{clip}(\text{CoM lateral fraction over the stance foot}/0.5,0,1)$, in single support during stage 2.
- `touchdown`: $1.5\operatorname{clip}(\text{landing lead over the stance foot (mm)}/20,0,1.2)$ for the first 4 alternating steps, paid once the foot carries 0.3 BW.
- `stable_td`: +1.5 per such touchdown with no |roll| > 3.5°, roll rate > 60°/s or slip > 30 mm/s in the next 0.2 s.
- `swing_fwd`: $0.1\operatorname{clip}(\text{swing-foot forward speed relative to stance}/150\,\text{mm/s},-1,1)$ during the first steps.

**Foot-edge term** (SS10M): $E_t=\operatorname{bnd}(n^{edge}_t,0.03)$, where $n^{edge}$ = the number of loaded feet whose contacts all lie in the toe or heel quarter of the sole.

**Episodes and termination**
- 20 % of episodes are "rehearsal" with every startup term off.
- 15 % are 4 s startup-only episodes, truncated (`env_startup.py:87-92`, `short_frac` 0.15).
- Stops and −10 are as in Goal V2.

**Code.** `repo/v04_impact_robust/v04_env.py:47-51` (V04 constants), 124-142, 145-163; `repo/v04_impact_robust/touchdown.py:39-100`; `repo/blue_bot_rl/v2/env_startup.py:38-50, 100-111, 137-242`; `repo/ss10m_exp/env_ss10m.py:119-139`; `repo/blue_bot_rl/v2/env_goal31.py:50-51, 113-127`.

---

## V05 — safe acceleration (arm A_cons)

*What changed vs V04‑A: the training speed is raised. Each goal episode draws its cruise speed $v_{ep}$, and the controller's ramps are time-scaled to it. The Goal V2 progress term is normalised by $v_{ep}$. SS10M's pace terms are switched on; their slip term replaces V04's identical `v04_slip`.*

**Run / weights used.** `repo/runs_v2/v05_A_cons/checkpoints/checkpoint_450k_config.json` and `_curriculum.json`. The parent is V04‑A 500k.
- Speed draw: $v_{ep}$ = 0.05 with p = 0.3, else $U(0.05,\text{cap})$.
- The cap is 0.05 for 50k steps, then linear to **0.065 m/s** by 300k.
- Accel = decel = $0.01\,v_{ep}/0.05$.
- Pace level $\lambda_{pace}$: 0 → 1 over 100k. $\lambda_{SU}=\lambda_{04}$ = 1 (`v05_train.py:67-69, 150-154`).

```math
r_t=\Big(0.3+\sum R^{GV2}_t+\lambda_{SU}\,w_{SU}(t)\,\beta^+_t\sum_{k}U_{k,t}+R^{pace}_t\Big)\exp\!\Big(-\sum P^{GV2}_t-P^{ank}_t-\lambda_{SU}\,w_{SU}(t)\big[\beta^-_t\textstyle\sum_k B_{k,t}+E_t\big]-\lambda_{04}P^{pitch}_t-\lambda_{pace}\big(P^{ssslip}_t+P^{inplace}_t\big)\Big)-\lambda_{04}\sum_{e}C^{td}_e-10\cdot\mathbb{1}[\text{stop}_t]
```

- Inside $\sum R^{GV2}$ the progress term becomes $R^{prog}=3\operatorname{clip}\big((d_{t-1}-d_t)/(v_{ep}\,dt),-1,1.5\big)$.
- V04's $P^{slip}$ is 0, because the pace level is > 0.
- $R^{pace}=\lambda_{pace}\cdot0.25\operatorname{clip}(\bar v_x/v^{cmd},0,1)$. It is paid only if:
  - $v^{cmd}\ge0.02$;
  - $\lvert\theta-\theta_0\rvert<8^\circ$ and $\lvert\varphi\rvert<6^\circ$;
  - an alternating real step happened within the last 0.6 s.
- $P^{ssslip}=\operatorname{bnd}\big(((s-15)^+/30)^2,0.03\big)$, the same formula as V04's `v04_slip`.
- $P^{inplace}=0.03$ while stepping with $\bar v_x<0.3\,v^{cmd}$ (for $v^{cmd}\ge0.02$).

**Code.** `repo/v05_safe_acceleration/v05_env.py:47-48, 85-97`; `repo/ss10m_exp/env_ss10m.py:39-41, 119-157`.

---

## V06 — stable start (learned startup correction, then cruise residual)

*What changed vs V05: V05‑A is **frozen** and a separate PPO learner is added on top. The learner's reward is V05's full reward plus new costs.*

### V06‑A2 — startup correction δ (first 2.5 s)

**Action composition** (`repo/v06_stable_start/v06_startup.py:29-35, 128-130`):

```math
a_t=\operatorname{clip}\!\big(a^{V05A}_t+K\,w(t)\,\delta_t,\,-1,\,1\big),\qquad w(t)=\begin{cases}1&t\le1.5\\ \tfrac12\big(1+\cos(\pi(t-1.5)/1.0)\big)&1.5<t<2.5\\0&t\ge2.5\end{cases}
```

- $K$ = **1.0** for A2 (0.6 in V06‑A).
- $a_t$ then enters the Goal V2 residual composition.

**Run / weights used.** `repo/runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_config.json`, `robust.v06a2` and `robust.v06`.
- Inner V05 env: cap 0.065, $\lambda_{SU}=\lambda_{pace}=\lambda_{04}$ = 1.
- Cost level $\lambda_{06}$: 0 → 1 over 100k (final 1.0).
- Start states: 80 % "robot" (settled on the crouch, unstandable starts re-drawn, phase 0 with p = 0.5, torso kick ±12°/s pitch and ±8°/s roll with p = 0.5) and 20 % "legacy".

```math
r_t=r^{V05}_t-\lambda_{06}\Big[C^{vel}_t+C^{disp}_t+C^{back}_t+C^{att}_t+C^{flight}_t+C^{lift}_t+C^{stall}_t+C^{eff}_t+5\cdot\mathbb{1}[t=2.5\,\text{s}\wedge n_{alt}<2]\Big]+\mathbb{1}[t=2.5\,\text{s}]\sum_{k=1}^{175}0.99^{k}\,r^{V05}_{t+k}\big(a^{V05A}\big)
```

The learner's episode ends at 2.5 s. Its last reward includes the discounted reward of 3.5 s (175 ticks) of V05‑A running alone, including a −10 fall.

The costs, in metres, degrees and seconds (`a2/a2_env.py:42-49, 68-112`):
- $C^{vel}=\mathbb{1}[t\le1\,\text{s}]\cdot0.38\min\big(9,((v^{com}_x-v^{cmd}-0.02)^+/0.03)^2\big)$.
- $C^{disp}=\mathbb{1}[t\le1\,\text{s}]\cdot0.26\min\big(9,((x^{com}-x^{cmd}-0.005)^+/0.020)^2\big)$.
- $C^{back}=0.3\min\big(1,((x^{cmd}-x^{com}-0.015)^+/0.020)^2\big)$.
- $C^{att}=0.33\min\big(1,\ ((\lvert\Delta\theta\rvert-2)^+/4)^2+((\lvert\omega_y\rvert-25)^+/40)^2+\tfrac12[((\lvert\Delta\varphi\rvert-2)^+/4)^2+((\lvert\omega_x\rvert-40)^+/60)^2]\big)$, with angle changes from the start and rates in deg/s.
- $C^{flight}=0.5\cdot\mathbb{1}[\max_fF_f<0.05\,\text{BW}]$.
- $C^{lift}$ is charged **once**, at the first lift-off ($t$ > 0.06 s, $\min_f F_f$ < 0.05 BW): $4.0\min\big(9,((v^{com}_x-0.03)^+/0.03)^2+((x^{com}-x^{stance\ sole})^+/0.010)^2\big)$.
- $C^{stall}=0.5\cdot\mathbb{1}[t>1.0\,\text{s}\wedge\text{no lift-off yet}]$.
- $C^{eff}=0.05\,w(t)\,\overline{\delta_t^2}+0.05\,\overline{(\delta_t-\delta_{t-1})^2}$.

Definitions:
- $x^{com}$ = CoM displacement along the start heading.
- $v^{com}_x$ = its finite-difference speed, smoothed $v\leftarrow0.5v+0.5\Delta x/dt$.
- $x^{cmd}, v^{cmd}$ = the goal controller's integrated distance and speed.

**Code.** `repo/v06_stable_start/a2/a2_env.py:68-153`; `repo/v06_stable_start/v06_env.py:178-205` (continuation).

### V06‑B3‑A — cruise residual ρ (whole episode)

*What changed vs V06‑A2: the learner is now a cruise residual ρ that acts after the startup window. Both V05‑A and the A2 correction are frozen. The A2 startup costs stay on at level 1; the action of the frozen A2 module enters only through its constant effort term. A small cost keeps ρ at zero. Speeds concentrate on the 0.070 m/s target.*

```math
a_t=\operatorname{clip}\!\big(a^{V05A}_t+1.0\,w(t)\,\delta^{A2}_t+1.0\,(1-w(t))\,\rho_t,\,-1,\,1\big)
```

```math
r_t=r^{V05}_t-C^{A2}_t\big(\delta^{A2}\big)\,\mathbb{1}[t<2.5\,\text{s}]-5\cdot\mathbb{1}[t=2.5\,\text{s}\wedge n_{alt}<2]-(1-w(t))\Big[0.02\,\overline{\rho_t^2}+0.02\,\overline{(\rho_t-\rho_{t-1})^2}\Big]
```

**Run / weights used.** `repo/runs_v2/v06_B3_A/checkpoints/checkpoint_300k_config.json` (`v06b3.env = {corner: fixed, corner_p: 0.3, target: 0.07}`). The run was initialised from V06‑B2 200k.
- Each goal episode's cruise speed: 0.070 with p = 0.6, $U(0.065,0.070)$ with p = 0.25, else $U(0.050,0.065)$.
- Ramps are $0.01v/0.05$, and progress is normalised by that $v$.
- Episodes are full 40 s goal episodes, with no continuation trick.

**Code.** `repo/v06_stable_start/b/b_env.py:27, 49-74`; `b/b_common.py:54-56`; `b3/b3_env.py:31-69`.

---

## V7 — retrain for the assembled robot's mass

*What changed vs V06‑B3‑A: the reward is identical, plus an effort cost on a new residual $e$. V06‑B3‑A is frozen and $e$ acts for the whole episode, startup included. The only environment change is the mass model: 1.755–1.855 kg (measured 1.806 kg), with the measured cover and LiDAR placements.*

```math
a_t=\operatorname{clip}\!\big(a^{V05A}_t+w(t)\,\delta^{A2}_t+(1-w(t))\,\rho^{B3A}_t+0.5\,e_t,\,-1,\,1\big)
```

```math
r_t=r^{V06\text{-}B3}_t\big(\rho^{B3A}\ \text{frozen}\big)-\Big[0.02\,\overline{e_t^2}+0.02\,\overline{(e_t-e_{t-1})^2}\Big]
```

**Run / weights used.** `experiments/walk_v7/runs/v7_A/config_v2.json`: `robust.v7 = {k7: 0.5, w_e: 0.02, w_e_smooth: 0.02}`. The Goal V2 reward block is unchanged.
- The ρ cost is now a constant.
- Best-safe checkpoint: **400k**. The run stopped on a plateau at 700k.

**Code.** `experiments/walk_v7/v7/env_v7.py:70-103`; `experiments/walk_v7/v7/common.py:52, 189`.

---

## V8 — Pi-profile walking objective (R8) and friction branches

*What changed vs V7:*
- *The learner $e$ sits directly on the V06‑A2 composite, the walker that ran on the Pi. There is no ρ.*
- *A bounded per-tick walking objective R8 is added: an alive allowance minus capped costs for lagging or leading the command, slip, toe-drag, lateral drift, heading and late attitude, plus a bonus per clean alternating step.*
- *Episodes mix the Pi floor profile (5 s at 0.025 m/s, then the Pi's return-to-crouch, which is rewarded) with the native 0.065 m/s profile.*
- *Branches A/B/C differ **only** in training friction.*

```math
a_t=\operatorname{clip}\!\big(a^{V05A}_t+1.0\,w(t)\,\delta^{A2}_t+0.5\,e_t,\,-1,\,1\big)
```

```math
r_t=r^{V05}_t-C^{A2}_t\,\mathbb{1}[t<2.5\,\text{s}]-5\cdot\mathbb{1}[t=2.5\,\text{s}\wedge n_{alt}<2]+1.0-\min\!\Big(1,\ \sum_i c^{8}_{i,t}\Big)+0.5\,n^{clean}_t-10\cdot\mathbb{1}[\text{stop}_t\wedge\text{pi}]+\mathbb{1}[\text{pi walk done}]\big(5\cdot\mathbb{1}[\text{return ok}]-10\cdot\mathbb{1}[\text{return failed}]\big)
```

The **R8 costs** $c^8_i$ use simulation truth (`experiments/walk_v8/v8/env_v8.py:190-271`). $x, y$ = torso position along and across the start heading; $x^{cmd}$ = the controller's integrated distance.
- `lag`: $0.8\min(1,((x^{cmd}-x-0.015)^+/0.030)^2)$.
- `ahead`: $0.3\min(1,((x-x^{cmd}-0.030)^+/0.030)^2)$.
- `slip`: $0.4\sum_{f:F_f\ge0.25}\min(1,(v^{sole}_f/0.040)^2)$, where $v^{sole}_f$ = the horizontal speed (m/s) of the foot's lowest point as a material point.
- `drag`: $0.2\times$ the number of feet with sole < 1 mm, $F$ < 0.25 BW and forward speed > 0.03 m/s.
- `lat`: $0.3\min(1,((\lvert y\rvert-0.020)^+/0.030)^2)$.
- `head`: $0.3\min(1,((\lvert\psi\rvert_{deg}-5)^+/10)^2)$.
- `att` (only for $t$ > 2.5 s): $0.2\min\big(\mathbf{1.5},((\lvert\Delta\theta\rvert-4)^+/4)^2+\tfrac12((\lvert\Delta\varphi\rvert-4)^+/4)^2\big)$. The code caps at 1.5, while its docstring says 1.
- `effort`: $0.02\,\overline{e_t^2}+0.02\,\overline{(e_t-e_{t-1})^2}$. It is **inside** the capped sum.

A **clean step** $n^{clean}$ requires all of:
- the foot unloaded (< 0.05 BW) for ≥ 40 ms, then reloaded to ≥ 0.15 BW;
- peak lowest-point height ≥ 3 mm;
- the foot body landed ≥ 8 mm ahead of where it lifted;
- a different foot from the previous clean step.

**Episodes** (`env_v8.py:44-45`). 60 % are "pi": robot start, phase 0, 0 → 0.025 m/s at 0.010 m/s², 250 ticks, then `pi_return.run_return`, ending the episode. The other 40 % are "native": 0.065 m/s at 0.013 m/s², 8 s.
- In both, the goal distance is set to 50 m, so the success and stay terms never fire.
- The progress normaliser is the profile's $v$.

**Termination.**
- The parent's −10 is already inside $r^{V05}$.
- In "pi" episodes a stop costs a further −10: a stopped walk never reaches the return.

**Run / weights used.** `experiments/walk_v8/runs/v8_{A,B,C}/config_v2.json`: identical `robust.v8.reward` (the R8 defaults above), $K_8$ = 0.5. Friction:

| branch | friction |
|---|---|
| A | fixed μ = 0.4 |
| B | fixed μ = 0.6 |
| **C** | bands [0.40, 0.50], [0.50, 0.725], [0.725, 1.20] in strict rotation |

V8‑C's best-safe checkpoint is **8500k**. The frozen V8 final rule retained V06‑A2 (`runs/final/WINNER.json`). However, V8‑C 8.5M is the checkpoint the Pi ran, and it is V9's parent.

**Code.** `experiments/walk_v8/v8/env_v8.py:44-50` (constants), 190-271 (`_v8_terms`), 274-320 (`step`); `experiments/walk_v8/v8/common.py:55, 178-188`.

---

## V9 – V23: shared structure of the "scorer" rewards

From V9 onward, the PPO policy is still the V8 learner. It outputs a correction $e_t\in[-1,1]^8$ on top of the frozen V8 stack (V05‑A base, V06‑A2 startup module, $a_t=\operatorname{clip}(a^{V05A}_t + K_s\,w(t)\,d^{A2}_t + 0.5\,e_t,-1,1)$; see the V8 section). The inherited environment reward is **no longer paid**: it is computed and logged only, as a "reward audit". Instead, a pure scorer object (`R9`, then `R10`, `R11`, `R12`, `R13`) is fed simulation truth once per 20 ms tick and returns a *tick* part and an *event* part. Every version up to V23 uses this wrapper:

```math
r_t = R^{tick}_t\, e^{-H_t} + R^{event}_t + r^{term}_t
```

**The hardware factor** $H_t$ is identical from V9 to V23. It is built from the Goal V2 penalty exponents reported by the inner env, with the weights from the run configs, which are unchanged in every run checked: V9‑D, V13 CL_straight and V13 CL_clearance.

```math
H_t = P^{impact}_t + P^{overload}_t + P^{load}_t + P^{jlim}_t + P^{leg}_t + P^{backdrive}_t + 1.0\,C^{V04}_t + 0.02\,\tfrac18\textstyle\sum_j (e_{t,j}-e_{t-1,j})^2
```

- $P^{impact}=2.0\,\operatorname{clip}(\hat F_t-1.5,0,3)$, where $\hat F_t$ is the largest 5 ms moving-average foot force in the tick, in body weights.
- $P^{overload}=\frac{30}{n_s}\sum_{j,k}\big(\max(|\tau_{jk}|-0.8\,\tau^{stall}_j,0)/\tau^{stall}_j\big)^2$.
- $P^{load}=0.5\cdot\frac18\sum_j\sum_k \tau_{jk}^2/(\tau^{stall}_j)^2$. This term is summed over the $n_s$ physics sub-steps and is not divided by $n_s$.
- $P^{jlim}=20\sum_j\big[(lo_j+m_j-q_j)^+ + (q_j-hi_j+m_j)^+\big]$, with $m_j=0.05(hi_j-lo_j)$.
- $P^{leg}=2.0\times$ the number of leg–leg contacts.
- $P^{backdrive}=\frac{5}{n_s}\sum_{j,k}\max(|\dot q_{jk}|/\omega^0_j-1,0)$.
- $C^{V04}_t$ is the V04 per-touchdown cost (hard + transfer + descent) at V04 level $\lambda=1.0$ (`walk_v8/v8/common.py:178-188`). See the V04 section.
- Notation: $j$ = joint, $k$ = physics sub-step, and $n_s$ = sub-steps per 20 ms tick.

Code: `experiments/walk_v9/v9/env_v9.py:99-105` (the hardware sum and $r=R^{tick}e^{-H}+R^{event}$), with the list of penalty keys in `experiments/walk_v9/config9.json` under `"hardware"`.

**Stop rules** are inherited from the Goal V2 / V04 stack (see those sections): fall, a 3 BW break (5 ms filter), loaded over-speed of 1.3× no-load speed, leg penetration of 4 mm, tilt > 15°, ‖ω‖ > 3 rad/s, and heading error > 20°. On a stop, the scorer pays only $r^{term}=-50$; the inherited −10 is not paid (`env_v9.py:114-119`). After a **completed** walk, the scorer pays:

- the touchdowns still waiting to be scored (`R.finish()`);
- **+1** if the Pi return-to-crouch sequence succeeds, **−1** otherwise (`env_v9.py:120-132`).

**Reward normalisation (every run from V9 to V23, and V13.2)** uses SB3 `VecNormalize(norm_obs=False, norm_reward=True, gamma=0.99)` with `clip_reward = 10.0`, so the reward PPO sees is $\operatorname{clip}(r_t/\sqrt{\operatorname{Var}[R]+10^{-8}},-10,10)$. Each new branch or handoff starts with a **fresh** return normaliser; a resume restores the saved `ret_rms`. Where this is set:

| file | lines |
|---|---|
| `walk_v9/v9/v9_train.py` | 47, 54-56, 60 |
| `walk_v10/v10/v10_train.py` | 47, 60 |
| `walk_v11/v11/v11_train.py` | 69, 82 |
| `walk_v12/v12/train12.py` | 50, 63 |
| `walk_v13/v13/train13.py` | 38, 51 |
| `walk_v13_2/v132/train132.py` | 62-63 |
| `walk_v21/v21/train21.py` | 81-83 |
| `walk_v22/v22/train22.py` | 66-67 |
| `walk_v23/v23/train23.py` | 72-73 |

The default timing is $dt=0.02$ s and reference period $P=0.5135092$ s. An episode has $T=500$ walking ticks, i.e. 10 s on the Pi profile: the command ramps from 0 to 0.025 m/s at 0.01 m/s² (219 mm planned), then the Pi return to crouch follows. Two derived constants are used throughout:

- the expected number of steps, $N_{exp}=\frac{2}{P}\,T\,dt=38.95$;
- the per-step normaliser, $k_T=T/N_{exp}=P/(2dt)=12.838$.

Small cost helpers:

```math
c(v;\,f,s)=\min\!\Big(1,\big(\max(0,|v|-f)/s\big)^2\Big),\qquad c_2(x;\,f,F)=\min\!\Big(1,\big(\max(0,x-f)/(F-f)\big)^2\Big),\qquad \operatorname{sm}(x;\,X)=1-\big(1-\operatorname{clip}(x/X,0,1)\big)^2
```

---

## V9 — R9 walking scorer (5 reward branches)

*What changed vs the previous reward: the inherited Goal V2 / V04 / V06 / V8 reward is dropped (kept only for the audit) and replaced by R9. R9 has per-tick shares for progress, grip and straightness, plus per-touchdown step credit and one-time startup credit. Only the hardware penalties survive, as $e^{-H}$; walking stops cost −50.*

**Run / weights used.** The config is `experiments/walk_v9/config9.json` (identical to `runs/config_used.json`), with branch overrides from `v9/common9.py:44-63`. Every branch starts from V8‑C 8500k. The named model is **V9‑D 2000k** (`runs/v9_D/best.json`); V9‑B 6500k is the deployed parent of the V11/V12 line. The only differences between branches are in this table:

| branch | `clear_target` | `air_target` | `fwd_target` | swing path $g^{path}$ | shares steps / progress / grip / straight / startup |
|---|---|---|---|---|---|
| A | 3 mm | 40 ms | 8 mm | off | 0.35 / 0.30 / 0.15 / 0.15 / 0.05 |
| B | 6 mm | 80 ms | 16 mm | off | same as A |
| C | 6 mm | 80 ms | 16 mm | on | same as A |
| **D** | 6 mm | 80 ms | 16 mm | off | **0.3132 / 0.2684 / 0.1342 / 0.1342 / 0.15** |
| E | 6 mm | 80 ms | 16 mm | on | same as D |

```math
r_t = \big(s_p\,q^{prog}_t + s_g\,q^{grip}_t + s_s\,q^{str}_t\big)\,e^{-H_t} + k_{step}\,\big[\min(N_{exp},C_{t-1}+\kappa_t)-C_{t-1}\big] + k_{start}\,U_t + r^{term}_t
```

```math
q^{prog}_t=\operatorname{clip}\!\Big(\frac{x_t-x_{t-W}}{\max(x^{cmd}_t-x^{cmd}_{t-W},\,0.001)},0,1\Big)\ \ (\text{and }q^{prog}_t=1\text{ while }x^{cmd}_t-x^{cmd}_{t-W}<1\,\text{mm})
```

```math
q^{grip}_t = 1-\min\!\Big(1,\ \sum_{f:\,F_f\ge 0.25,\ t-t^{td}_f>0.04}\min\!\big(1,(v_f/0.040)^2\big) + 0.5\,n^{scrape}_t\Big)
```

```math
q^{str}_t = 1-\min\!\Big(1,\ c(\bar\omega_t;1,4)+c(\psi_t;3,12)+c\big(y_t;\ 0.010+0.05\max(0,x_t),\ 0.030\big)\Big)
```

```math
\kappa_i=\mathbb{1}[\text{alt}_i]\; g^{fwd}_i\,\big(0.4\,g^{clr}_i+0.3\,g^{air}_i+0.3\,g^{load}_i\big)\,g^{prog}_i\,g^{slip}_i\,g^{path}_i
```

**Tick shares.** For D, $s_p=0.2684$, $s_g=0.1342$, $s_s=0.1342$. The per-episode maximum of the whole walking reward is $T=500$.

**Progress** (`reward9.py:116-126`)
- $x_t, y_t$ = torso position along and across the start heading, relative to the start (simulation truth).
- $x^{cmd}_t$ = the open-loop goal controller's integrated command.
- $W=\operatorname{round}(P/dt)=26$ ticks, i.e. one gait cycle.
- The "ahead" factor is **off** (`ahead_free_m: null`).
- $q^{prog}$ is capped at the commanded pace.

**Grip** (`reward9.py:127-144`)
- A foot counts as planted when its load is $F_f\ge0.25$ BW.
- $v_f$ = contact-point horizontal speed (m/s); slip is ignored for 40 ms after that foot's touchdown.
- A scrape is a foot with sole < 1 mm, load < 0.25 BW and speed > 0.03 m/s.

**Straightness** (`reward9.py:145-153`)
- $\bar\omega$ = yaw rate in deg/s, low-passed with τ = 1 s.
- $\psi$ = |heading error| in degrees.
- The lateral allowance grows by 0.05 m per metre walked.

**Step credit** (`reward9.py:172-226`). A touchdown requires lift-off (load < 0.05 BW), then load ≥ 0.15 BW after at least 20 ms in the air. It is scored once, at the end of its 0.20 s acceptance window or when the foot lifts again. The factors are:

| factor | definition |
|---|---|
| ramp | $\rho=\max(0.4,\min(1,v^{cmd}/0.025))$ |
| $g^{clr}$ | $\operatorname{clip}(h^{peak}/h^{\ast})$ |
| $g^{air}$ | $\operatorname{clip}(t^{air}/t^{\ast})$ |
| $g^{fwd}$ | $\operatorname{clip}(\Delta x^{foot}/(d^{\ast}\rho))$ |
| $g^{load}$ | $\operatorname{clip}(F^{max}/0.5)$ |
| $g^{prog}$ | $\operatorname{clip}\big(\Delta x/\max(0.5\,\Delta x^{cmd},0.001)\big)$, measured since the previous touchdown |
| $g^{slip}$ | $1-\operatorname{clip}((s^{opp}-0.002)/0.006)$, where $s^{opp}$ is the planted opposite foot's slide during the swing |
| $g^{path}$ | C and E only: $1-\min(1,\max(0,l-0.006)/0.010+0.5\,n^{rev})$ |

- $\text{alt}_i$: the touchdown is by the other foot than the previous one.
- $C$ = cumulative credit. The step payment is $k_{step}\,\Delta C$ with $k_{step}=s_k k_T$: **4.020** for D, 4.493 for A/B/C.

**Startup** (`reward9.py:234-253`, at most once per episode). The guard $ok=\mathbb{1}[t^{td}\le4\,\text{s}]\cdot\mathbb{1}[\text{torso lead}\le 20\,\text{mm}]$ applies to every credit.
- First touchdown: $U=0.4\,g^{load}g^{fwd}\,ok$.
- The next touchdown, if by the opposite foot: $U=0.4\,\kappa\,ok + 0.2\,(1-\operatorname{clip}((\theta^{max}-3)/5))\,g^{fwd}g^{prog}\,ok$. Here $\theta^{max}$ = the largest |pitch − start pitch| (degrees) during that swing.
- $k_{start}=s_u T$: **75** for D/E, 25 for A–C.

**Termination.** A walking stop costs −50; a completed 10 s walk earns +1 / −1 for the return to crouch (see the shared structure above). The action composition is unchanged from V8, with $K_8=0.5$ (`env_v9.py:63-66`).

**Code.** `experiments/walk_v9/v9/reward9.py`: `R9.__init__` 70-80 ($N_{exp}$, $k_{step}$, $k_{start}$, $W$), `tick` 109-170, `_feet` 172-213, `factors` 215-226, `_score` 228-255, `finish` 257-266. The environment wrapper is `experiments/walk_v9/v9/env_v9.py:59-138`.

---

## V10 — R10: gap-based placement, weaker-side payment, stride-averaged straightness

*What changed vs the previous reward (V9‑D): the step's "forward travel" factor is replaced by a placement factor (forward gap at touchdown + reach ahead of the foot's own hip). The step reward is paid on the weaker touchdown of each left–right pair. Touchdowns need 2 ticks of sustained contact. Straightness uses the stride-averaged cross-track and lateral velocity from the start line, plus a halved heading term; yaw rate is only logged. The heading gate enters the step credit, and the swing-path factor is always on. Shares, startup, hardware factor and terminal are those of V9‑D.*

**Run / weights used.** The config is `experiments/walk_v10/config10.json` (identical to `runs/config_used.json`); every arm starts from V9‑D 2000k. Only arms **A** and **B** were trained: A best 2500k, **B 6000k** (the V11 parent `p_v10b_6000k`). A and B have **identical rewards** with $X_{gap}$ = 16 mm and differ only in training friction:
- A: V9 bands;
- B: an "expanded" 60 / 30 / 10 % mixture of the original bands, μ 0.20–0.40 and μ 1.20–1.80.

Arms C, D and E (gap 32, 64 and 128 mm) were never run.

```math
r_t=\big(s_p q^{prog}_t+s_g q^{grip}_t+s_s q^{str}_t\big)e^{-H_t}+k_{step}\big[\min(N_{exp},C_{t-1}+\pi_t)-C_{t-1}\big]+k_{start}U_t+r^{term}_t,\qquad \pi_i=\begin{cases}\min(\kappa_i,\kappa_{i-1}) & \text{alt}_i\text{ and previous scored foot}\neq\text{this foot}\\ 0&\text{otherwise}\end{cases}
```

```math
q^{str}_t=1-\min\!\Big(1,\ c(\bar y_t;0.005,0.020)+c(\dot y_t;0.002,0.006)+0.5\,c(\psi_t;3,12)\Big)
```

```math
\kappa_i=\mathbb{1}[\text{alt}_i]\,\big(0.6\,g^{gap}_i+0.4\,g^{hip}_i\big)\big(0.4\,g^{clr}_i+0.3\,g^{air}_i+0.3\,g^{load}_i\big)\,g^{prog}_i\,g^{slip}_i\,g^{path}_i\,g^{head}_i
```

**Shares and constants.** $s_p=0.2684$, $s_g=0.1342$, $s_s=0.1342$, startup share 0.15, $k_{step}=4.020$, $k_{start}=75$. Progress and grip are as in V9; the "ahead" factor is off.

**Straightness** (`reward10.py:113-122`)
- $\bar y$ = mean cross-track over the last stride ($W_s=26$ ticks).
- $\dot y=(y_t-y_{t-26})/(26\,dt)$; this term only counts once the window is full.
- $\psi$ is the instantaneous |heading error| in degrees.
- The start line is fixed (V9's per-metre allowance is removed).

**Placement**
- $g^{gap}=\operatorname{sm}(\min(gap-2\,b^{other},\,\Delta x^{foot});\ 0.016\rho)$.
  - $gap$ = (landing sole centre − other sole centre) · start direction.
  - $b^{other}$ = how far the other sole moved backwards during the swing.
  - $\Delta x^{foot}$ = the own swing travel.
- $g^{hip}=\operatorname{sm}(\text{sole ahead of its own hip‑pitch anchor along the body axis};\ \max(0.004,0.5\cdot0.016)\rho)$.

**Other step factors**
- $g^{head}=1-\operatorname{clip}((\psi-10)/15)$.
- $g^{path}$ is **on**, with $l_{allow}$ = 6 mm, scale 10 mm and 0.5 per reversal.
- Targets: clearance 6 mm, air time 80 ms; $\rho$ is as in V9.
- Touchdown = the first tick of load ≥ 0.15 BW that is sustained for 2 ticks; a bounce resets the candidate.

**Startup.** As in V9, except that $g^{fwd}$ is replaced by the placement $0.6g^{gap}+0.4g^{hip}$ (`reward10.py:241-256`).

**Code.** `experiments/walk_v10/v10/reward10.py`: `smooth_credit` 23-28, targets 44-46, `tick` 84-145, `_snapshot` 148-159, `_feet` 161-211 (sustain 174-186), `factors` 213-229, `_score` 231-258 (pair minimum at 235). The environment is `experiments/walk_v10/v10/env_v10.py:15-46`, which reuses the `V9Env.step` reward.

---

## V11 — R11: + gated swing clearance, stance foot down, straightness, leg alignment

*What changed vs the previous reward (V10): R10 is kept unchanged as the positive objective. Bounded **penalties** are added to the event part, outside $e^{-H}$:*
- *per expected swing (gait clock): a clearance penalty, gated by a clean forward landing;*
- *a stance-foot-lift penalty;*
- *per tick: straightness;*
- *per touchdown: stance width and frontal leg lean.*

*A walking stop now also charges every remaining penalty at its maximum.*

**Run / weights used.** The config is `experiments/walk_v11/config11.json`, with the R10 block taken from V10 arm A ($X_{gap}$ = 16 mm, original friction). Two parents were used: V9‑B 6500k and V10‑B 6000k. The stages were:
- A25 / A50: clearance only, $H$ = 25 / 50 mm;
- B1: + straightness; B2: + width;
- C1 / C2: all terms.

The named model is **V11 V9B‑C1 1500k**, the V12 parent. It was trained from B1 2000k ← A25 3000k, with terms {clearance, straight, width} and **H = 25 mm** (`runs/p_v9b_6500k/C1/lineage.json`, `config_v2.json`).

```math
r_t = R^{tick,V10}_t e^{-H_t} + R^{event,V10}_t - \sum_{\text{resolved swings}} k_c\,(1-q_k g_k) - P^{st}_t - P^{str}_t - \sum_{\text{touchdowns}}\big(k_w\,c_w + k_l\,c_l\big) + r^{term}_t
```

```math
q_k=\min\!\Big(1,\ \frac{\max(0,h_k)}{H\,\operatorname{smoothstep}(t_k/1\,\text{s})}\Big),\qquad P^{st}_t=0.1\sum_{f\,\in\,\text{stance while other in mid-swing}}\min\!\Big(1,\big(\tfrac{(z_f-0.003)^+}{0.007}\big)^2\Big)
```

```math
P^{str}_t=0.2\,\min\!\Big(1,\ c(\bar y_t;0.005,0.020)+c(\dot y_t;0.002,0.006)\Big)+0.1\,c\big(|\overline{\psi}^{stride}_t|;\,2,8\big)
```

**Clearance** (`reward11.py:117-135, 194-228`)
- An expected swing of foot $f$ is the window in which the reference clock's swing progress is $u\in[0.15,0.85]$.
- $h_k$ = the peak, over that window, of the foot's **lowest sole point** above the local floor (the mean sole height on the settled crouch).
- $k_c=0.4\,k_T=5.135$.
- $\operatorname{smoothstep}(x)=x^2(3-2x)$ is the reference's 1 s startup ramp, evaluated when the window opens.
- The landing gate $g_k$ is settled when that foot's next R10 touchdown is scored:

| $g_k$ | condition |
|---|---|
| 1 | alternating, $F^{max}\ge0.5$ BW, $gap>0$, $hip_{rel}>0$, and torso progress $\ge0.5\times$ commanded (or command moved < 2 mm) |
| 0.5 | any other scored touchdown |
| 0 | no landing before the next window opens |

**Stance foot** (`reward11.py:137-150`). $z_f$ = the stance sole's height above the floor in metres (free up to 3 mm, full cost at 10 mm). It applies only when "clearance" is active.

**Straightness** (`reward11.py:151-162`). The bars are means over one stride (26 ticks). The heading term uses the stride mean of the **signed** heading error, taken in absolute value. Active in B1 and C.

**Alignment** (`reward11.py:37-56, 239-250`). It is applied to alternating touchdowns with $F^{max}\ge0.5$ BW, and is active in B2 and C. It is subtracted from that touchdown's step reward.
- Width: $w$ = |(landing sole − other sole) · body lateral|, and $W_0$ = the same quantity on the episode's settled crouch.
  - If $w<0.75W_0$: $c_w=\min(1,((0.75W_0-w)/0.25W_0)^2)$.
  - If $w>1.15W_0$: $c_w=\min(1,((w-1.15W_0)/0.25W_0)^2)$.
  - Otherwise $c_w=0$.
- Lean: $c_l=c(d;5,10)$, where $d$ = the frontal-plane hip-to-sole angle minus the same leg's angle on the settled crouch, in degrees.
- $k_w=0.2k_T=2.568$, $k_l=0.1k_T=1.284$.

**Terminal**
- **Stop:** −50 plus the stop charge (`reward11.py:270-288`, `env_v11.py:47-64`). The stop charge includes:
  - the clearance penalties of the swings closed by `finish()`, with gate 0;
  - $k_c\max(0,N_{exp}-n_{resolved})$;
  - $0.1\,\phi_{st}(T-n)$, where $\phi_{st}$ = the share of ticks in which the stance-foot check applies (0.556 if $n\le20$);
  - $(0.2+0.1)(T-n)$ if the straightness term is active;
  - $(k_w+k_l)\max(0,N_{exp}-n_{width})$ if the width term is active.
- **Completed walk:** swings cut by the end count once they pass mid-swing ($u\ge0.5$); pending landings resolve with $g=1$ ("end of walk"); then the ±1 return-to-crouch credit.

**Code.** `experiments/walk_v11/v11/reward11.py:59-300`; the stop charge is added in `experiments/walk_v11/v11/env_v11.py:50-53`.

---

## V12 — R12: + through-stance common-mode leg lean (AL), clearance target (CL)

*What changed vs the previous reward (V11‑C1): a per-tick penalty in double support on the **common-mode** frontal leg lean. Both legs inward means "V-legs"; differential lean is free. The AL arm also tightens the width / lean bands and raises their weights. The CL arm's clearance curriculum (20 → 25 → 35 → 50 mm) never advanced: only the 20 mm milestone was judged feasible, so CL trained at $H$ = **20 mm**. The simulation-only swing lift ("swing_ff") was **0** for every named checkpoint.*

**Run / weights used.** The run is `experiments/walk_v12/runs/v12_c1_20261202/config_used.json` (identical to `config12.json`). The parent is V11 V9B‑C1 1500k, and the reward block is built by `v12/common12.py:43-59`. The named models are **CL 4000k**, **CL 14000k** and **AL 7000k**, all with swing lift 0. Their $H$ comes from `checkpoint_*_v12.json`, and the ladder from `feasibility.json`: 20 mm is feasible, 25–50 mm are not. AL 14000k was also used later, as a V13 parent.

| term (all arms: clearance + straight + width) | **CL** (V11 alignment) | **AL** (V12 alignment) |
|---|---|---|
| clearance target $H$ (lowest sole point) / weight | 20 mm / 0.4 | 25 mm / 0.4 |
| width weight $w$, bands lo / hi / lo_full / hi_full (× $W_0$) | 0.2, 0.75 / 1.15 / 0.50 / 1.40 | **0.4, 0.85 / 1.12 / 0.60 / 1.35** |
| lean weight, free / full (deg) | 0.1, 5 / 15 | **0.3, 4 / 12** |
| common-mode lean weight $w_{cm}$, free / full (deg) | 0 (logged only) | **0.5, 3 / 10** |
| straightness, stance foot, R10 objective, terminal | as V11 | as V11 |

```math
r^{V12}_t=r^{V11}_t-\mathbb{1}[\text{DS}_t]\;w_{cm}\,\min\!\Big(1,\big(\tfrac{(|\delta^{cm}_t|-3)^+}{7}\big)^2\Big),\qquad \delta^{cm}_t=\tfrac12\big(d_{L,t}+d_{R,t}\big)
```

- $d_f$ = the frontal-plane hip-to-sole angle of leg $f$ minus the same leg's angle on the settled crouch (outward positive).
- $\text{DS}_t$ (double support) = both feet ≥ 0.2 BW and both soles < 3 mm above the floor.
- The per-touchdown constants for AL are $k_w=0.4k_T=5.135$ and $k_l=0.3k_T=3.851$.
- On a walking stop, the charge additionally includes $w_{cm}\,\phi_{DS}\,(T-n)$, with $\phi_{DS}$ = the share of double-support ticks (0.2 if $n\le20$).

**Code.** `experiments/walk_v12/v12/reward12.py`: `tick` 26-48, `stop_charge` 50-58. The swing-lift proxy (inactive at $ff=0$) is in `experiments/walk_v12/v12/env_v12.py:19-51`.

---

## V13 — R13: ten single-objective children of V12 (named: CL_straight 4000k)

*What changed vs the previous reward: the shared **base** for all ten runs (parents AL 14000k and CL 4000k, crossed with five objectives) is the **V12‑AL objective**: $H$ = 25 mm on the whole foot, V12 alignment bands including $w_{cm}=0.5$, and V11 straightness. Each run then changes only the entries of its objective. For a CL‑parent run this means the CL walker is retrained on AL's alignment weights. The swing lift is fixed at 0.*

**Run / weights used.** The config is `experiments/walk_v13/config13.json` (identical to `runs/v13_20261203/config_used.json`). Constants come from `runs/v13_20261203/calibration.json`; for CL, $v_{ss}(0.025)$ = 0.08202 m/s. The named model is **v13_cl_str_4000k** = `runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k`. Its diff against the base is in `CL_straight/config_diff.json`:
- straightness: $w_{lat}$ 0.2 → **0.5**, $w_{head}$ 0.1 → **0.3**, $xt_{free}$ 5 → **3 mm**, $head_{free}$ 2 → **1.5°**;
- new `straight13` block: $w_{abs}=0.2$, $abs_{free}=0.01$ m, $abs_{scale}=0.04$ m, $w_{still}=0.3$, $still_{frac}=0.5$.

Episodes are 10 s at 0.025 m/s.

```math
r^{CL\_str}_t=r^{V12\text{-}AL}_t\Big|_{w_{lat}=0.5,\,w_{head}=0.3,\,xt_{free}=3\text{ mm},\,head_{free}=1.5^\circ}-0.2\,c_2\big(|y_t|;\,0.01,\,0.05\big)-\mathbb{1}[t>1\,\text{s}]\;0.3\Big(1-\min\!\Big(1,\frac{\max(0,v^{stride}_t)}{0.5\cdot0.08202\cdot\operatorname{smoothstep}(t/1\,\text{s})}\Big)\Big)
```

- $y_t$ = absolute cross-track from the start line (m).
- $v^{stride}_t=(x_t-x_{t-26})/(26\,dt)$ = the torso speed along the start heading over the last stride. The "standing-still" term counts only once the 26-tick window is full and $t>1$ s.
- On a walking stop, the charge also includes $(0.2+0.3)(T-n)$ (`reward13.py:196-204`).
- The slip, bonus and drag terms of the other objectives are **not** active for `straight`; they are logged only (`reward13.py:52-65`).

**V13 clearance objective.** This is needed for V21, whose parent is `CL_clearance/checkpoint_3500k`:
- `clearance.w` = 1.0, so $k_c=k_T=12.84$;
- the clearance height is the **toe** peak (the lowest front-corner point of the foot boxes, above the floor) against a fixed $H$ = 40 mm (`reward13.py:119-126`);
- bonus: $+0.3k_T=3.85$ per swing whose gate is "forward step" and whose $h_{toe}\ge40$ mm, paid at the next touchdown (`reward13.py:87-91, 136-141`);
- drag: $-0.1k_T$ per swing whose lowest point falls below 1 mm after a peak above 4 mm (`reward13.py:129-133`);
- slip: per tick, $-0.1\,c_2(s;15,40)$, where $s$ = the largest sole speed (mm/s) among feet loaded ≥ 0.5 BW (`reward13.py:52-65`).

**Other V13 objectives** (not named models; weights from `config13.json`):

| objective | weight changes | added terms |
|---|---|---|
| `width` | width / lean / cm = 0.6 / 0.5 / 0.8 | reference band (from AL 14000k strides); splay $-0.3k_T$; end-of-walk weight-transfer floor $-0.05\,T\min(1,\text{shortfall})$ |
| `speed` | — | $+0.5\min(1,v^{stride}/v^{\ast}(c))$ per tick with a speed ladder; slip cost |
| `step_length` | — | delayed $0.4k_T\times$ gap credit; symmetry, impact and drag costs |

Code: `reward13.py:144-194`.

**V13.2** (child of CL_straight 4000k, `experiments/walk_v13_2`, best = `v13_2_strait_improved_7000k`) keeps the CL_straight reward with 15 s episodes and adds two terms:

```math
r^{V13.2}_t=r^{CL\_str}_t-0.134\,\max\!\big(0,\ \theta^{sim}_t+3.2^\circ-13^\circ\big)^3+\mathbb{1}[\text{cycle wrap},\,t>1\,\text{s}]\;0.25\,q^{c}\,\tfrac12\Big[\big(1-c_2(|h|;2,10)\big)+\big(1-c_2(|y|;0.01,0.05)\big)\Big]
```

- $\theta^{sim}$ = the simulated Pi pitch $\operatorname{atan2}(g_x,-g_z)$ in degrees.
- $q^c=\operatorname{clip}(\Delta x_{cycle}/(0.5\,v^{cmd}\,\Delta t_{cycle}),0,1)$.
- $h$ = the net heading change from the start in degrees, and $y$ = the offset from the start line in metres.

Code: `experiments/walk_v13_2/v132/env_v132.py:32-34, 57-95`; constants in `common132.py:29, 32`.

**Code.** `experiments/walk_v13/v13/reward13.py`: `c2` 24-25, `tick` 68-111 (straight objective at 92-102), `_close` 119-134, `_resolve` 136-141, `stop_charge` 196-204. Toe geometry is in `experiments/walk_v13/v13/env_v13.py:46-83`, and the block construction in `experiments/walk_v13/v13/common13.py:62-92`.

---

## V21 — human-gait reference curriculum on top of the V13 clearance objective

*What changed vs the previous reward (V13 CL_clearance): the stepping reference itself follows a level curriculum $L\in[0,1]$ toward a higher, longer, straighter-legged gait. Three dense terms are added outside $e^{-H}$: a toe-height credit during each scheduled swing, a step-length credit at each scheduled touchdown, and an upright-torso cost. Stop thresholds are relaxed in simulation and episodes last 15 s.*

**Run / weights used.** The run is `experiments/walk_v21/runs/v21_20261206`; constants are in `v21/env_v21.py:21-26`. The parent is V13 CL_clearance 3500k, with base reward = V13 clearance objective (`train21.py:41-45`). The named model is the **best checkpoint `v21_48750k` at L = 0.95** (`status.json`):
- reference lift 38.4 mm, stride gain 2.425, crouch 9.19 mm, amplitude 0.8916;
- command 0.05825 m/s;
- toe-height target 53.5 mm.

The reference parameters interpolate as $p(L)=p_0+L(p_1-p_0)$, from V13 ($p_0$) to the target ($p_1$):

| parameter | V13 ($p_0$) | target ($p_1$) |
|---|---|---|
| swing lift | 8.6 mm | 40 mm |
| stride gain | 1.0 | 2.5 |
| crouch | 12.8 mm | 9 mm |
| reference amplitude | 0.7325 | 0.90 |
| command | 0.025 m/s | 0.060 m/s |

Each episode uses $L$ with probability 0.8, or a replay level $U(0,L)$ with probability 0.2. With $T=750$, $N_{exp}=58.42$ and $k_T$ is unchanged at 12.84.

```math
r_t=r^{V13\,clr}_t-0.4\,c_2(|\theta_t|;6,20)+\sum_{f\,\in\,\text{swing}}\frac{0.6}{25}\min\!\Big(1,\frac{\max(0,z^{toe}_{f,t})}{h^{\ast}(L)}\Big)+\sum_{f\,\in\,\text{sched. touchdown}}1.5\,\min\!\Big(1,\frac{\max(0,\ell_f)}{\ell^{\ast}}\Big)
```

- $\theta_t$ = the simulated torso pitch $\operatorname{atan2}(g_x,-g_z)$ in degrees, with no offset.
- $z^{toe}_f$ = the toe height above its resting height at reset, counted during the scheduled swing ($u\neq$ None).
- $h^{\ast}(L)=0.025+0.030L$ m.
- $\ell_f$ = (landed foot − other foot) · the current body-forward direction, taken at the scheduled swing → stance transition.
- $\ell^{\ast}=0.5\,A(L)\,G(L)\,v^{cmd}(L)\cdot0.6\cdot0.5135+0.005$, which is 24.4 mm at L = 0.95.
- These three terms are **not** multiplied by $e^{-H}$.

**Relaxed stops (simulation only).** Tilt 15 → 35°, ‖ω‖ 3 → 8 rad/s, heading 20 → 60°, break impact 3 → 6 BW, loaded over-speed 1.3 → 2.0× no-load speed, speed cap 0.065 → 0.15 m/s (`env_v21.py:44-52, 91-95`). On a stop the V9 / V11 / V13 terminal still applies: −50, plus the stop charge.

**Action composition.** The V8 composite is unchanged, but the reference it is added to now has the level's lift, stride gain, crouch and `ref_amp` (`env_v21.py:84-89`). With the inherited residual control (see Conventions): $q^{tgt}=\operatorname{clip}\big(q^{ref}_L(\phi,v^{cmd},t;A(L))+0.25\,\bar a_t\big)$. The level sets the reference's lift, stride gain and crouch, and the amplitude $A(L)$.

**Code.** `experiments/walk_v21/v21/env_v21.py`: `level_params` 33-36, `reset` 97-116, `step` 123-171 (upright at 137, height at 139-145, step at 146-158, sum at 161). The curriculum lives in `experiments/walk_v21/v21/train21.py:36`: every 100k steps, L += 0.05 if ≥ 65 % of episodes complete and the median apex ≥ 0.8 $h^{\ast}$, and L −= 0.05 if completion falls below 30 %.

---

## V22 — Pi-feasible timing: Pi stop rules + straight-line / step-quality shaping (fixed rerun)

*What changed vs the previous reward (V21 at L = 0.95):*
- *the stepping pattern is retimed toward a Pi-feasible cadence, through a curriculum $c$ that moves timing and every stop threshold together;*
- *two Pi stops are added: target step > 0.12 rad per tick, and joint lag > 6° for 0.6 s;*
- *the final ankle targets are clamped to the measured calibration window;*
- *dense shaping is added: progress along the start line, lateral offset, heading, stance slip, hard impact, joint-target step, low-passed pitch/roll, per-touchdown step quality, and a low-swing floor;*
- *every stop pays the full stack terminal charge plus the remaining shaping maximum. This is the fix for the first run's cheap −10 Pi-stop loophole.*

**Run / weights used.** The run is `experiments/walk_v22/runs/v22_20261208` (fixed rerun); its parent is V21 `v21_48750k`. The training pattern is **R1**: period 1.15 s, swing fraction 0.45, lift 38.4 mm, crouch 9.19 mm, `ref_amp` 0.8916, stride gain 1.188 (`common22.py:40-53`, `train/train_state.json`).
- The curriculum level reached **c = 0.5** (`train_state.json`).
- Best = `best/v22_37000k`; the last checkpoint is `v22_39000k` (the V23 report names the final as `v22_final_39155k`).
- Training commands are 0.025 m/s (p = 0.7) and 0.05 m/s (p = 0.3); episodes last 15 s ($T=750$).
- The weights are the `RW` dict (`env_v22.py:25-28, 41`).
- V21's toe-height target is fixed at $h^{\ast}$ = **35 mm** (`env_v22.py:132-133`), and V21's step target uses level 0.95: $\ell^{\ast}$ = 13.3 / 21.7 mm at 0.025 / 0.05 m/s.

```math
r_t=r^{V21}_t+0.05\,\operatorname{clip}\!\Big(\frac{\Delta x_t}{v^{cmd}dt},-1,1.5\Big)-0.10\,c_2(|y_t|;0.005,0.06)-0.10\,c_2(|h_t|;2,15)-0.30\,c_2(\hat F_t;2.5,5)-0.30\,c_2(\Delta q^{tgt}_t;4.5,6.88)-0.20\big[c_2(\bar\theta_t;8,14)+c_2(\bar\phi_t;8,14)\big]-\sum_{f}0.05\,c_2(v^{foot}_f;0.015,0.06)+\sum_{\text{touchdowns}}\Big(0.5\,Q_i-\mathbb{1}[a_i<a_{min}]\,0.5\tfrac{a_{min}-a_i^+}{a_{min}}\Big)+r^{term,V22}_t
```

| symbol | meaning |
|---|---|
| $\Delta x_t$ | change of progress along the start heading this tick |
| $y_t$, $h_t$ | lateral offset (m) and heading change (deg) from the start pose |
| $\hat F_t$ | 5 ms-filtered impact, in body weights |
| $\Delta q^{tgt}_t$ | largest joint-target change this tick, in degrees |
| $\bar\theta$, $\bar\phi$ | \|pitch\| and \|roll\| low-passed as $\bar x\leftarrow0.9\bar x+0.1\lvert x\rvert$ |
| $v^{foot}_f$ | foot-body horizontal speed (m/s) for feet outside their scheduled swing with load > 0.3 BW |
| $Q_i$ | step quality, see below |
| $a_i$ | the toe apex of that swing |
| $a_{min}$ | 29.4 mm, the pre-registered retention floor (`env_v22.py:42`) |

The step quality $Q_i=\tfrac13\big(\mathbb{1}[\text{apex}\ge30\,\text{mm}]+\mathbb{1}[\ell\ge25\,\text{mm}]+\mathbb{1}[F\ge0.25\,\text{BW}]\big)$ is paid when the landing foot reaches 0.25 BW or 0.2 s after the scheduled touchdown.

**Scorer re-timing.** R13 is rebuilt with the **episode's** period (`env_v22.py:105-107`), so $k_T=P_{ep}/(2dt)$: 28.75 at R1, 20.8 at c = 0.5. The R9/R10 windows and $N_{exp}$ follow the cadence in the same way.

**Termination**
- Stops use thresholds interpolated by $c$:
  - tilt 35 → 15°;
  - ‖ω‖ 8 → 3 rad/s;
  - heading 60 → 20°;
  - target-step stop 0.30 → 0.12 rad per tick;
  - joint lag 12 → 6° for 0.6 s.
- Every stop costs $-1.35\,(750-n)$, where 1.35 = `SHAPING_MAX_PER_TICK`.
- A V22 Pi stop (target jump or lag) **additionally** costs exactly the stack charge: −50 + `finish()` + `stop_charge()` (`env_v22.py:266-272, 279-288`). Environment stops already pay that charge through V9 / V11.
- In training, the broken-hardware detector keeps V21's relaxed bounds.

**Action composition.** Final ankle targets (after reference + policy) are clamped to the measured calibration interval intersected with the powered window [−19.68°, 18.96°] (`common22.py:89-95`, `ankle21.AnkleClamp`).

**Code.** `experiments/walk_v22/v22/env_v22.py`: `RW` 25-28, `CUR` 40, `w_low` 41, `LOW_FLOOR` 42, `SHAPING_MAX` 43, `_apply_level` 100-108, `_relax` 113-117, `reset` 119-147, `step` 150-277 (Pi stops 185-203, slip 225-227, low floor 233-234, step quality 235-247, train shaping 248-259, stop charges 261-272). The curriculum is in `experiments/walk_v22/v22/train22.py:23-24`: every 100k steps, c ± 0.05 depending on completion ≥ 0.6 and apex ≥ floor, or completion < 0.25.

---

## V23 — three Pi-feasible arms (A / B / C) on the V22 reward

*What changed vs the previous reward (V22): the same reward and stop structure, with per-arm changes:*
- *target pattern;*
- *training command;*
- *low-swing floor $a_{min}$ = 28 mm instead of 29.4 mm;*
- *straightness / tilt multipliers;*
- *the remaining-shaping charge is adjusted to match.*

*The curriculum now also interpolates the reference lift and a stride scale.*

**Run / weights used.** The run is `experiments/walk_v23/runs/v23_20261208`; the arms are defined in `v23/common23.py:33-45`. The DEV picks were `best_A/v23A_3500k`, `best_B/v23B_10000k` and **`best_C/v23C_22500k`**. Only C passed DEV acceptance; no arm completed any FINAL walk under full Pi limits (`results/REPORT_V23.md`).

| arm | parent (start c) | target pattern (lift, period, swing, stride ×) | command(s) | multipliers (active when $c_{ep}\ge$) | stop shaping per tick | final c |
|---|---|---|---|---|---|---|
| A | V22 rerun final (0.5) | 38.4 mm, 1.08 s, 0.45, ×1.0 | 0.025 (0.7) / 0.02 (0.3) | none | 1.35 | 0.65 |
| B | V21 48750k (0) | 31 mm, 0.92 s, 0.45, ×1.0 | 0.025 | $w_{lat}$, $w_{head}$ ×1.5 (c ≥ 0.5) | 1.35 (1.45 when the multipliers are active) | 0.40 |
| **C** | V21 48750k (0) | 28 mm, 0.84 s, 0.45, ×0.8 | 0.02 | $w_{lat}$, $w_{head}$, $w_{tilt}$ ×2 (c ≥ 0) | **1.95** | 0.75 |

Arm B's multipliers were never active, because its level peaked at 0.40, below the 0.5 threshold.

```math
r^{V23,C}_t = r^{V22}_t\Big|_{w_{lat}=0.20,\ w_{head}=0.20,\ w_{tilt}=0.40,\ a_{min}=28\,\text{mm}},\qquad r^{term}=-1.95\,(750-n)\ \ (+\ \text{stack charge on a Pi stop})
```

- The pattern at level $c$ is $\text{period}=\operatorname{lerp}(0.5135,P^{\ast},c)$, $\text{swing}=\operatorname{lerp}(0.397,0.45,c)$, $\text{lift}=\operatorname{lerp}(38.4\,\text{mm},\ \text{lift}^{\ast},c)$. The stride gain keeps the stride geometry equal to V21's, multiplied by $\operatorname{lerp}(1,\text{stride}^{\ast},c)$ (`env_v23.py:16-24`).
- The shaping maximum is $1.35+\sum(\Delta w_{lat},\Delta w_{head})+2\Delta w_{tilt}$ (`env_v23.py:26-34`).
- Every other term, $h^{\ast}$ = 35 mm, $\ell^{\ast}$ and the Pi stops are as in V22.
- Curriculum promotion completion: 0.5 for A, 0.6 for B and C.

**Code.** `experiments/walk_v23/v23/env_v23.py:10-34`, `experiments/walk_v23/v23/common23.py:25-45`, `experiments/walk_v23/v23/train23.py:22-26`.
