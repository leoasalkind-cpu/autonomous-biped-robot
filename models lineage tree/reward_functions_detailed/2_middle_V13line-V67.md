# Reward functions, middle era (V13 line → V67)

> Detailed derivation, transcribed from the training code. **Code paths are relative to [`blue_bot_models/`](../../blue_bot_models/)** (the published training workspace); line numbers refer to the files as published on 2026-12-21. Summary of all eras: [`../reward_functions.md`](../reward_functions.md).

These are the training rewards of the middle-era Blue Bot controllers (12-09 → 12-13): straight-line walking (V13 line, V31–V41.4), friction and gait lock (V50–V52), forward pitch (V60–V66) and turn / stop / transitions (V61, V65, V67). Blue Bot is an 8-servo MuJoCo biped trained with PPO (stable-baselines3).

- Every formula is transcribed from the environment code; paths are relative to the workspace root (`blue_bot_models/` in this repository) with line numbers.
- Every coefficient is the value **used by the named model** (from the arm definition, the run's `train_state.json`, tuner files, `arm_override.json` and the measured-constant JSONs). Where a coefficient was tuned during training, the value at the named checkpoint is given.
- Almost every model here **wraps the previous environment and adds terms**. The base is written once (§0) and each later section lists only what it adds or switches off.

---

## 0. Conventions and the shared base

### 0.1 Notation

| symbol | meaning |
|---|---|
| $t$, $\Delta t$ | policy tick, $\Delta t=0.02$ s; $n$ = ticks since reset; every reward is **per tick** unless it says per touchdown / per gait cycle (then it is added on the tick where that event happens) |
| $T_w$ | walk length in ticks. **All models in this file train on 30 s walks: $T_w=1500$** |
| $g$ | unit gravity vector in the torso frame |
| $\theta$ | simulated pitch $\operatorname{atan2}(g_x,-g_z)$ in degrees (+ = nose down); $\varphi=\operatorname{atan2}(-g_y,-g_z)$ roll |
| $p_t$ | **estimated (IMU-equivalent) forward pitch** $p=\theta+3.2^\circ$ (3.2° = measured robot-vs-sim standing offset). From V63 on: $p=\theta+3.2^\circ+2.590^\circ$ ("robot-equivalent", §9) |
| $\tau_t$ | total tilt $\operatorname{hypot}(p_t,\varphi_t)$ |
| green line | the line through the torso's ground position at reset along the start heading. $x_t$ = forward distance along it, $y_t$ = signed sideways offset (m) |
| $\psi_t$ | heading error vs the start yaw (deg, wrapped) |
| gait cycle $k$ | one wrap of the reference gait clock (period $P=0.5135$ s = one left + one right swing). $\bar y_k$, $\bar\psi_k$, $\bar p_k$, $\bar v_k$ = means over the ticks of cycle $k$ |
| BW | body weight; foot loads $\ell_f$ are in BW. Foot 0 = physical left |
| $(x)^+$ | $\max(0,x)$ |

### 0.2 Training loop (identical for every model below unless stated)

- PPO hand-off settings: lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, rollout 4096, batch 512, γ 0.99, λ 0.95, ent 0, vf 0.5, max-grad-norm 1.0; actor frozen for a critic warm-up (102,400 steps in the line / V50 / V52 trainers, 51,200 in V60–V66).
- Reward normalisation: SB3 `VecNormalize(norm_obs=False, norm_reward=True, gamma=0.99)`, `clip_reward=10`:

```math
\tilde r_t=\operatorname{clip}\!\Big(r_t\big/\sqrt{\operatorname{Var}[G]+10^{-8}},\,-10,\,10\Big),\qquad G_t=0.99\,G_{t-1}+r_t
```

  Line runs and V50 / V52 start a **fresh** return normaliser at the first start of an arm (forks and resumes reload `ret_rms`); V60–V66 load the start checkpoint's `ret_rms`. Code: `experiments/v13_line_20261209/train_line.py:23-24, 119-120`; `experiments/friction_v50_20261212/train_v50.py:25-26, 166-174`; `experiments/pitch_v60_20261212/train_v60.py:23, 162-177`.
- Training mass 1.839 kg (`campaign_20261209/c3.install_1839`), `robust.juan.heavy_kg = [1.76, 1.76]`, `p_heavy = 1` (`experiments/v13_line_20261209/line.py:274-281`).

### 0.3 Base reward $r^{B}$ = V13 scorer R13 at $T_w=1500$

All middle-era walkers wrap the V13 environment (`V13Env`, lane CL) and keep its scorer. The full transcription is in the **early-era section "V13 — R13"**; it is reused unchanged except that the walk is 30 s instead of 10 s. Two objectives are used:

| family | objective | parent | used by |
|---|---|---|---|
| line family | `straight` (CL_straight) | `v13_cl_str_4000k` | V13 line, V31–V41.4, V60.5/6 |
| clearance family | `clearance` (CL_clearance) | `v13_CL_clearance_3500k` | V50, V51, V52, V60.2/3, V62, V63, V66 (and V60.7–9 with V19 straightness) |

```math
r^{B}_t=\big(s_p\,q^{\rm prog}_t+s_g\,q^{\rm grip}_t+s_s\,q^{\rm str}_t\big)e^{-H_t}+E^{\rm step}_t+E^{\rm start}_t-P^{\rm clr}_t-P^{\rm stance}_t-P^{\rm strB}_t-P^{\rm wid}_t-P^{\rm cm}_t-P^{\rm obj}_t+\mathbf 1[\text{stop}_t]\big(-50+C^{\rm R13}\big)+\mathbf 1[t=T_w]\big(F+r_{\rm ret}\big)
```

What depends on $T_w$ (everything else is as in the early-era section):

| constant | 10 s (original V13) | **30 s (this file)** |
|---|---|---|
| expected swings $N_{\rm exp}=2T_w\Delta t/P$ | 38.95 | **116.84** |
| startup credit $k_{\rm start}=0.15\,T_w$ | 75 | **225** |
| step-credit cap $\min(N_{\rm exp},\cdot)$ | 38.95 | **116.84** |
| per-swing normaliser $\kappa=P/(2\Delta t)$, step weight $k_{\rm step}$ | 12.838, 4.020 | unchanged |
| stop charge $C^{\rm R13}$ (remaining swings / ticks) | — | scales with the remaining part of the 1500-tick walk |

Objective-specific parts ($P^{\rm obj}$ and the straightness-B weights):

| | `straight` (line family) | `clearance` (clearance family) |
|---|---|---|
| straightness B $P^{\rm strB}$ | $0.5\min(1,c(\lvert\bar y\rvert;0.003,0.02)+c(\lvert\dot y\rvert;0.002,0.006))+0.3\,c(\lvert\bar\psi\rvert;1.5,8)$ | $0.2\min(1,c(\lvert\bar y\rvert;0.005,0.02)+c(\lvert\dot y\rvert;0.002,0.006))+0.1\,c(\lvert\bar\psi\rvert;2,8)$ |
| clearance weight / target / metric | $0.4\kappa$, 25 mm, lowest sole point | $1.0\kappa$, **40 mm, toe point** |
| extra per tick | $0.2\,c(\lvert y\rvert;0.01,0.04)$ + standing-still $0.3(1-\min(1,v^{\rm stride}/0.04101))$ | stance-foot slip $0.1\,c_2(s;15,40)$, $s$ = fastest loaded (≥ 0.5 BW) sole speed in mm/s |
| extra per swing | — | bonus $+0.3\kappa$ when the toe peak ≥ 40 mm and the step is a clean forward step (paid at the next touchdown); toe-drag $-0.1\kappa$ when the sole drops below 1 mm after a > 4 mm peak |
| straightness part of $C^{\rm R13}$ | $(0.5+0.3+0.2+0.3)\cdot$remaining ticks | $(0.2+0.1)\cdot$remaining ticks |

with $c(x;f,s)=\min(1,((x-f)^+/s)^2)$ and $c_2(x;f,F)=\min(1,((x-f)^+/(F-f))^2)$. Code: `experiments/walk_v13/v13/reward13.py:24-25, 52-65, 68-111, 119-141, 196-204`; `experiments/walk_v11/v11/reward11.py:70-73, 270-288`; objective blocks `experiments/walk_v13/config13.json` (`objectives.straight`, `objectives.clearance`); resolved diff `experiments/walk_v13/runs/v13_20261203/CL_clearance/config_diff.json`.

**Termination** (inherited): fall, break (3 BW impact, loaded over-speed, leg penetration), tilt > 15° (`robust.goal.stop_tilt_deg`), ‖ω‖ > 3 rad/s, |ψ| > 20°; each pays $-50+C^{\rm R13}$. Later sections add their own stops.

<details>
<summary>Full base formula (straight objective, 30 s) — same as the early-era V13 section</summary>

```math
q^{\rm prog}_t=\mathrm{clip}_{[0,1]}\big(\Delta x_t/\Delta\xi_t\big)\ (=1\ \text{if}\ \Delta\xi_t<0.001),\qquad \Delta(\cdot)=(\cdot)_t-(\cdot)_{t-27}
```

```math
q^{\rm grip}_t=1-\min\!\Big(1,\sum_f\mathbf 1[\ell_f\ge0.25,\ \tau_f>0.04]\min(1,(v_f/0.04)^2)+0.5\sum_f\mathbf 1[\ell_f<0.25,\ z_f<0.001,\ v_f>0.03]\Big)
```

```math
q^{\rm str}_t=1-\min\!\Big(1,\ c(|\bar y_t|;0.005,0.02)+c(|\dot y_t|;0.002,0.006)+0.5\,c(|\psi_t|;3,12)\Big)
```

- $s_p,s_g,s_s$ = 0.2684, 0.1342, 0.1342; $\xi$ = integrated command (0 → 0.025 m/s at 0.01 m/s²); $H_t$ = Goal V2 hardware exponent (impact, overload, load, joint limits, leg contact, back-drive, V04 touchdown cost, 0.02·action smoothness).
- $E^{\rm step}$: per touchdown $k_{\rm step}\min(\mathrm{cr}_i,\mathrm{cr}_{i-1})$ for alternating clean steps (placement, clearance ≥ 6 mm, air ≥ 80 ms, load, progress, slip, path, heading factors), capped at $N_{\rm exp}$ steps; $E^{\rm start}$ once ($k_{\rm start}=225$).
- $P^{\rm clr}$: per expected swing $\kappa_c(1-q_kg_k)$, $q_k=\min(1,h_k/(H\rho))$, landing gate $g\in\{1,0.5,0\}$; $P^{\rm stance}=0.1\sum_f c(\hat z_f;0.003,0.007)$ during the other foot's mid-swing; $P^{\rm wid}$ per touchdown $5.135[c(0.85-w/W_0;0,0.25)+c(w/W_0-1.12;0,0.23)]+3.851\,c(|\delta|;4,8)$; $P^{\rm cm}=0.5\,c(|\bar\delta_{LR}|;3,7)$ in double support.
- Code: `experiments/walk_v10/v10/reward10.py:91-256`, `experiments/walk_v11/v11/reward11.py:117-288`, `experiments/walk_v12/v12/reward12.py:37-58`, `experiments/walk_v9/v9/env_v9.py:99-132`.

</details>

### 0.4 Lineage of the named models

| model (named checkpoint) | parent | reward = |
|---|---|---|
| **V13 line "tilt fix"** `v13_line30p_slope` final 6258k (Pi: `v13_line_tilt_6258k`) | v13_cl_str_4000k | $r^B$(straight) + pitch cost + travel-slope cost (§1) |
| `v13_foot_rand` final 2843k | V13 line 6258k | + footprint-line cost, weak-hip robots (§2) |
| **V31** `v31_strait_feet_13514k` (= `v31_strait_feet_r` final 13514k) | v13_foot_rand 2843k | footprint-line cost (fixed shape) (§2) |
| V32 → V33 → V34 → V35 → V36 → V39 → **V40 38.8M** → **V41.2 40.8M** | V31 | the straightness stack (§3) |
| **V41.4 60.8M** | V41.2 40.8M | + fixed lean cost (§4) |
| **V50** `v50_8_friction_steangth` g0_7200k (winners L10 g0_5400k, L6 g1_19200k) | v13_CL_clearance_3500k | $r^B$(clearance) + tilt barrier / 13° stop + gait bands + stop charge; KL lock in the loss (§5) |
| V51 lock arms (stopped at ~0.79M, no pick) | V50.6 g1_19200k | V50 with weaker lock (§6) |
| **V52** `v52_lock_off` g2_2187k | V51 lock_off 788k | V50 env + the V41.2 straightness stack (§7) |
| **V60.2** `v60_2_pitch_8_13` g1_2162k | V50.8 g0_7200k | + pitch band 8–13° + longitudinal stability (§8) |
| **V62.1** `v62_1_pitch_13` g0_6858k | V60.2 g1_2162k | V60.2 with the band replaced by a pitch target 13° and the Pi tilt rule (§9) |
| **V63.1** `v63_1_pitch_10` g0_5200k | V60.2 g1_2162k | V62 recipe, target 10° (calibrated) + clearance preservation + servo-bus model (§10) |
| **V66.1** `v66_1_band_8_12` g0_1000k | V60.2 g1_2162k | V63 recipe + band 8–12° (§11) |
| V61, **V65** `c8_R1454k`, V67 | V3 turn net / V60.2 walker | turn / stop rewards (§12) |

---

## 1. V13 line: travel-slope cost + forward-pitch cost (`v13_line30p_slope` final 6258k)

Environment `VLine` (= `V13Env`, CL, `straight`, 30 s walks; surfaces per walk 55 % parquet / 15 % medium / 30 % rug). Lateral position is used **only in the reward**, never as a policy input.

```math
r_t=r^{B}_t+r^{\rm pitch}_t+\mathbf 1[\text{cycle }k\text{ ends at }t]\;r^{\rm slope}_k
```

```math
r^{\rm pitch}_t=-k_p\,\big((p_t-12^\circ)^+\big)^2
```

```math
r^{\rm slope}_k=-w_s\min(\sigma_k,15^\circ)^2,\qquad \sigma_k=\operatorname{atan2}\!\Big(|\bar y_k-\bar y_{k-3}|,\ \max(\bar x_k-\bar x_{k-3},\,0.005\text{ m})\Big)\ [\deg]
```

- $\bar x_k,\bar y_k$ = cycle-mean torso position in the green-line frame; $\sigma_k$ = travel angle over the last 3 gait cycles (~13 cm of walking), defined once 4 cycle means exist.
- **Values (6258k):** $w_s$ = 0.10004 (`results/weights.json` → `slope.ws`, rule: 5° costs 40 % of the parent's progress pay per cycle), $k_p$ = 0.134 (fixed; this arm has no pitch tuner).
- Code: `experiments/v13_line_20261209/line.py:64, 72-75, 428-441, 458-471, 546-557, 588-590, 610`; weights `experiments/v13_line_20261209/results/weights.json`; run `runs/v13_line30p_slope/train_state.json`.
- **Changed vs parent:** adds a per-tick forward-pitch cost above 12° and a per-cycle squared travel-slope cost to the unchanged V13 straight reward, at 30 s walks.

Not adopted (no named model): `pow2` ($-0.1\min(d,10)^2$ per cycle on $d=|\bar y_k|$ cm), `accum` (away / stay / near-line bonus), `slope_pos` (slope + pow2), `dir` (cubic on a 4-stride fitted travel angle with an auto-tuned weight) — `line.py:15-34, 60-66, 91-99, 428-441, 578-586`.

---

## 2. Footprint-line cost and weak hip-roll robots (`v13_foot_rand` → V31 13514k)

Mode `foot`. A **touchdown** of foot $f$ = its load rises above 0.3 BW after being below 0.05 BW, after the first 1 s. The **footprint** is that foot body's ground position $(x,y)$ in the green-line frame.

```math
r^{\rm FL}_i=-w_d\,u(\vartheta_i)+0.5\cdot\mathbf 1\big[\vartheta_i<1^\circ\ \wedge\ x_i-x_{i-1}>0.01\text{ m}\big]
```

```math
u(\vartheta)=\begin{cases}(\vartheta/2)^3 & \vartheta\le10^\circ\\ 125+37.5\,(\vartheta-10) & \vartheta>10^\circ\end{cases}
```

- $\vartheta_i$ = |angle (deg) of the least-squares line through that foot's **last 4 footprints**| vs the green line; charged only when those 4 prints span > 0.01 m forward (`fl_min_dx` default). Two touchdowns per stride.
- $w_d$ is **auto-tuned during training** (`train_line.py:197-221`): every 200k steps (≥ 20 walks), if walks completed fall more than `compl_drop` below the run's reference window or speed < 90 % of it, $w_d\leftarrow0.8\,w_d$; otherwise $w_d\leftarrow w_d\cdot\operatorname{clip}(e^{0.5(s-s^*)/s^*},0.7,1.5)$, $s$ = mean whole-walk footprint-line angle; clipped to $[w_{\min},w_{\max}]$. Workers read it from `dir_weight.json` at every reset.
- Pitch cost $r^{\rm pitch}$ (§1) stays; its $k_p$ is tuned too (`train_line.py:170-174`): ×1.3 whenever the window's mean time above 13° exceeds 0.3 s, capped at 0.536.
- **Hardware randomisation (not a reward term, but the reason for the term):** per walk, hip-roll servo stiffness $k_p^{\rm servo}$ × U(lo, hi) per side (`line.py:343-346`).
- **Values:** v13_foot_rand 2843k: $w_0$ 0.15, $w_{\max}$ 3.0 (reached at 2.3M and held), cubic **flat** beyond 10° ($\min(\vartheta/2,5)^3$, the pre-02:40 shape, `line.bak_preF1.py:271`), hips U(0.4, 1) both sides. V31 13514k: the shape above, $w_0$ 0.05, $w_{\max}$ 1.0, target $s^*$ 2°, `compl_drop` 0.08, hips U(0.4, 1) both sides (`runs/v31_strait_feet_r/arm_override.json`); $w_d$ ended at 0.23–0.37 over the last 1.4M steps; $k_p$ 0.536.
- Code: `line.py:106-128, 472-483, 520-529`.
- **Changed vs parent:** the travel-slope cost is replaced by a per-touchdown cubic cost on the footprint-line angle of each foot (auto-tuned weight), trained on robots with a randomly weak hip roll.

---

## 3. The straightness stack: V32 → V41.2 (`v41.2` ln_40800k, also V40 ln_38800k)

V41.2 is the end of a chain of forks; each fork **adds** terms (arm dictionaries in `line.py:149-234`). Its full reward:

```math
r_t=r^{B}_t+r^{\rm pitch}_t+r^{\rm twist}_t+r^{\rm launch}_t+\sum_{i\in\mathcal D_t}\big(r^{\rm FL}_i+r^{\rm fd}_i+r^{\rm hip}_i+r^{\rm fyaw}_i+r^{\rm fsh}_i\big)+\mathbf 1[\text{cycle }k]\big(r^{\rm td}_k+r^{\rm tyaw}_k+r^{\rm tsh}_k\big)+\mathbf 1[\text{stop}_t]\,C^{\rm line}
```

$\mathcal D_t$ = touchdowns detected at tick $t$ (§2 definition). $r^{\rm FL}$ is §2 with the V32 settings. With $d_i$ = |footprint sideways − that foot's own sideways position at reset| (cm), $D_k=100\,|\bar y_k|$ (cm), $H_k=|\bar\psi_k|$ (deg):

**Per touchdown of foot $f$**

```math
r^{\rm fd}_i=-w_d\Big[1.5\,d_i+0.2\min(d_i,20)^2+8\,(d_i-20)^+\Big]
```

```math
r^{\rm hip}_i=-w_d\Big[1.0\min(|\delta_i|,10)^2+2.0\,\mathbf 1[\text{other leg has landed}]\min\big(|\bar\delta^{L}_{4}-\bar\delta^{R}_{4}|,10\big)^2\Big]
```

```math
r^{\rm fyaw}_i=-w_d\cdot0.45\Big[\min(|\chi_i|,10)^2+20\,(|\chi_i|-10)^+\Big]
```

```math
r^{\rm fsh}_i=-w_d\cdot11\Big[\min(d_i,20)-\min(d^{f}_{\rm prev},20)\Big]
```

- $\delta_i$ = hip-roll joint angle at touchdown minus its home value (deg, outward +, as the servo reports it); $\bar\delta^{L}_4,\bar\delta^{R}_4$ = mean over each leg's last 4 touchdowns.
- $\chi_i$ = yaw of the foot's forward axis vs the green line minus its standing yaw at reset (deg).
- $d^f_{\rm prev}$ = the same foot's $d$ at its previous touchdown (0 for the first): moving away costs, coming back pays the same (potential-style shaping).

**Per gait cycle**

```math
r^{\rm td}_k=-w_d\Big[1.5\,D_k+0.1\min(D_k,20)^2+4\,(D_k-20)^+\Big]
```

```math
r^{\rm tyaw}_k=-w_d\cdot0.9\Big[\min(H_k,10)^2+20\,(H_k-10)^+\Big]
```

```math
r^{\rm tsh}_k=-w_d\cdot11\Big[\min(D_k,20)-\min(D_{k-1},20)\Big]
```

**Per tick**

```math
r^{\rm twist}_t=-20\,\big((|\omega_z|-1.0)^+\big)^2\qquad(\omega_z\ \text{= torso yaw rate about its own up axis, rad/s})
```

```math
r^{\rm launch}_t=-\mathbf 1[x_t<0.10\text{ m, not yet reached}]\Big[2\big((p_t-11)^+\big)^2+5\big((\lVert\boldsymbol\omega_t\rVert-1.5)^+\big)^2+1\cdot\big((|\psi_t|-8)^+\big)^2\Big]
```

**Stop charge** (protective stop other than walk end, with $n<T_w-5$):

```math
C^{\rm line}=\max\!\Big(1.0\cdot\rho\,(T_w-n),\ -5000\Big),\qquad \rho=\min\!\Big(\tfrac{1}{n}\textstyle\sum_{t'\le n}r^{\rm extra}_{t'},\ \bar\rho\Big)
```

- $r^{\rm extra}$ = everything this section adds (pitch, line, hip, direction, twist, launch terms) — not the base; $\bar\rho$ = this worker's running average (EMA 0.1) of the same rate over completed walks of ≥ 250 ticks. A stop therefore costs the rest of the walk at the usual penalty rate.

**Values used by V41.2 40.8M** (`line.py` ARMS resolved; run `runs/v41.2/train_state.json`, `dir_weight.json`, `pitch.json`):

| coefficient | value | note |
|---|---|---|
| $w_d$ (tuned) | **5.0** | at its cap $w_{\max}$ = 5.0 for every update from 38.8M to 41.1M; $w_0$ 0.5, target $s^*$ 0.5°, `compl_drop` 0.12 |
| $k_p$ (tuned) | **0.536** | at its cap $4\times0.134$ |
| footprint bonus | 0.5 | not × $w_d$ |
| foot distance $a, b$ | 1.5, 0.2 | `fl_lin`, `fl_sq` |
| torso distance $a, b$ | 1.5, 0.1 | `to_lin`, `to_sq` (uncapped) |
| hip roll, asymmetry | 1.0, 2.0 | `leg_k`, `leg_asym_k` |
| foot / torso direction | 0.45, 0.9 | `fyaw_k`, `tyaw_k` (× $w_d$ because `new_wd` = 1) |
| foot / torso shaping | 11, 11 | `fsh_k`, `tsh_k` |
| twist | 20 above 1.0 rad/s | `twist_k`, `twist_rad` |
| launch (first 10 cm) | 2 (p > 11°), 5 (‖ω‖ > 1.5 rad/s), 1 (heading error > 8°) | |
| stop charge | 1.0, cap 5000 | `stop_charge`, `stop_cap` |
| hip-roll stiffness | L × U(0.7, 1.0), R × U(0.35, 1.0) | `hw` |

Code (`experiments/v13_line_20261209/line.py`): touchdown 472-483, hip roll 484-495, foot distance 496, 510-519 (`_lin_sq` 374-376), foot yaw 393-398, 498-504, foot shaping 505-509, footprint line 520-529, twist 530-535, launch 536-545, torso distance 558-563, torso yaw 564-567, torso shaping 568-569, stop charge 597-609; tuners `train_line.py:165-221`.

**How the stack was built** (one line per fork; each row adds to the row above):

| arm | adds / changes | `line.py` |
|---|---|---|
| V31.2 / **V32** | $w_0$ 0.5, $w_{\max}$ 5, target 0.5°, `compl_drop` 0.12; torso distance $-0.1\min(D_k,10)^2$ per cycle (fixed, not × $w_d$); hips L U(0.7,1), R U(0.35,1) | 149-152 |
| V33 | per-foot start-line distance $-w_d\,0.2\,u(d)$, $u=d^2$ (linear beyond 10 cm) | 157 |
| V34 | hip roll at touchdown $r^{\rm hip}$ | 164 |
| V35 | foot / torso direction and shaping at fixed weights 0.04 / 0.08 / 1 / 1 | 177-178 |
| V36 | the four V35 terms × $w_d$, weights 0.45 / 0.9 / 11 / 11 | 186 |
| V39 | stop charge (uncapped) + launch limits | 213-214 |
| **V40** | twist cost; stop charge capped at 5000 | 222 |
| **V41.2** | foot distance → $1.5d+0.2d^2$, torso distance → $1.5D+0.1D^2$, both × $w_d$ | 231-234 |

(V37 / V38 — $3d+0.2d^2$ distances, ≥ 5 cm print span, torso direction $6|h|+1.5h^2$ — and V41.1 / V41.3 were side branches; V39 and V41.x fork from V36 / V40, so they do **not** contain the V37/V38 terms.) **V40 38.8M** = the stack above with the V32/V33 distance forms ($-0.1\min(D,10)^2$ fixed; $-w_d\,0.2\,u(d)$), $w_d$ = 5.0, $k_p$ 0.536.

- **Changed vs parent (V41.2 vs V40):** both distance-from-line costs become linear + quadratic (felt from the first cm) and both are scaled by the tuned weight $w_d$; everything else identical.

The policy never observes its lateral position; the heading-trim on the Pi (`--heading-trim-deg`) is a deployment fix, not a reward term.

---

## 4. V41.4 lean fix (`v41.4` ln_60800k)

```math
r^{\rm V41.4}_t=r^{\rm V41.2}_t-\Big[10\,e_t+20\,e_t^2\Big],\qquad e_t=(p_t-12^\circ)^+
```

- Fixed weights (not × $w_d$), every tick, on top of the tuned $k_p=0.536$ quadratic of §1. 13° costs 30 per tick, 14° 100, 15° 210.
- **Values at 60.8M:** tilt 10 / 20 / 12°; $k_p$ 0.536; $w_d$ was 5.0 until 59.1M, then the tuner backed off ×0.8 per update (speed below 90 % of the reference window) to **0.671** at 60.7M (`runs/v41.4/train_state.json`, `dir.updates`). Everything else = §3.
- Code: `line.py:239, 462-467`.
- **Changed vs parent:** adds a fixed linear + quadratic forward-tilt cost above 12°, ~100× stronger than V41.2's tuned pitch cost.

---

## 5. V50 friction + gait lock (`v50_8_friction_steangth` g0_7200k; winners L10 g0_5400k, L6 g1_19200k)

Environment `V50` = `VLine` in mode `plain` (no line terms) over the **clearance** base, 30 s walks, pitch cost on. Each arm trains on one friction level $L$ of the friction study (sliding μ = 0.45 + 0.205 L ± 0.01, torsion 0.005 + 0.0055 L, condim 4). Resets whose robot already stands above 6° total tilt are redrawn (up to 8 times).

```math
r_t=r^{B,\rm clr}_t+r^{\rm pitch}_t+r^{\rm bar}_t+\mathbf 1[\text{cycle }k,\ t\ge2\text{ s}]\,r^{\rm gait}_k+\mathbf 1[\tau_t>13^\circ]\big(-50+C^{\rm R13}\big)+\mathbf 1[\text{stop}_t]\,C^{50}
```

```math
r^{\rm bar}_t=-0.3\,\big((\tau_t-11.5^\circ)^+\big)^2
```

```math
r^{\rm gait}_k=-k_g\Big[U\!\Big(\tfrac{(|s_k/s^*-1|-0.15)^+}{0.10}\Big)+\operatorname{mean}_f U\!\Big(\tfrac{e_{f,k}}{0.10}\Big)+U\!\Big(\tfrac{(|\bar z_k-z^*|-0.005)^+}{0.005}\Big)\Big],\qquad U(x)=\begin{cases}x^2 & x\le2\\ 4+4(x-2) & x>2\end{cases}
```

```math
e_{f,k}=\begin{cases}(-\lambda_{f,k}-0.15)^+ & \lambda_{f,k}<0\\ (\lambda_{f,k}-0.40)^+ & \lambda_{f,k}\ge0\end{cases},\qquad \lambda_{f,k}=\frac{\text{lift}_{f,k}}{\text{lift}^*_f}-1
```

```math
C^{50}=\max\!\Big(\rho_{50}\,(T_w-n),\ -2000\Big),\qquad \rho_{50}=\min\!\Big(0,\ \tfrac1n\textstyle\sum_{t'\le n}r^{50}_{t'},\ \bar\rho_{50}\Big)
```

- $\tau_t>13^\circ$ is a **hard protective stop** (terminates; −50 plus the R13 stop charge), $r^{\rm pitch}$ as §1 with $k_p$ = 0.134.
- $s_k$ = forward torso travel in cycle $k$; lift$_{f,k}$ = max − min height of foot $f$'s toe point over the cycle (needs > 3 samples); $\bar z_k$ = mean torso height. References = the parent's own deterministic parquet gait (`results/gait_ref.json`): $s^*$ = 0.03985 m, lift$^*$ = (0.02765, 0.02699) m, $z^*$ = −0.00354 m.
- $r^{50}$ = the V50 extras (barrier, gait, 13° stop penalty incl. the current tick's); $\bar\rho_{50}$ = EMA (0.1) over completed walks of ≥ 100 ticks. Charged on any protective stop with $n<T_w-5$.
- **Values:** $k_g$ = 3.0, barrier 0.3 from 11.5°, stop 13°, cap 2000, $k_p$ 0.134.

**Gait lock in the PPO loss (not a reward term).** `AnchoredPPO` adds a KL-style anchor to the frozen parent `v13_CL_clearance_3500k` on every minibatch:

```math
\mathcal L=\mathcal L^{\rm clip}+0.5\,\mathcal L^{V}+\beta\cdot\frac12\,\mathbb E_{s}\sum_{j=1}^{8}\Big(\frac{\mu_j(s)-\mu^{\rm par}_j(s)}{\sigma^{\rm par}_j}\Big)^2
```

$\beta$ adapted per rollout from the RMS joint-command deviation $\Delta=\deg(0.25\,\mathrm{RMS}(\mu-\mu^{\rm par}))$: ×2 if $\Delta>1.5^\circ$, ÷1.5 if $\Delta<1/1.5^\circ$, $\beta\in[1,10^4]$. **β stayed at 1.0** (deviation 0.07°, `checkpoints/g0_7200k_anchor.json`).

- Code: `experiments/friction_v50_20261212/v50.py:50-54, 57-60, 77-85, 92-109, 111-131, 143-180`; `train_v50.py:35, 70-78, 93-103`.
- **Changed vs parent:** the clearance parent's own reward on one fixed friction level, plus a total-tilt barrier and hard 13° stop, per-cycle gait bands vs the parent's gait, a stop charge for those costs, and a parent anchor in the loss.

## 6. V51 lock strength (no named model)

V50 env and loss with: friction level drawn **per walk** from {4, 6, 8, 10}; $\beta$ **fixed** per arm and $k_g$ per arm — `1in10` (β 0.1, $k_g$ 0.3), `1in30` (1/30, 0.1), `1in100` (0.01, 0.03), `off` (0, gait bands off). Start: V50.6 g1_19200k. Stopped at ~0.79M steps; its finals are the V52 starts. Code: `experiments/lock_v51_20261212/v51.py:43-48, 67, 75-77`; `train_v51.py:99, 185`.

## 7. V52: V50 env + the V41.2 straightness stack (`v52_lock_off` g2_2187k)

```math
r^{\rm V52}_t=r^{\rm V50}_t\big|_{k_g,\beta\ \text{per arm}}+\Big[r^{\rm V41.2\ stack}_t\ \text{of §3, with}\ k_p=0.134\Big]+\mathbf 1[\tau_t>13^\circ,\ n<T_w-5]\,\max\!\big(\rho\,(T_w-n),-5000\big)
```

- The env is switched to mode `foot` with exactly the V41.2 weights (`v52.line_W`): footprint line, foot / torso distance, hip roll, foot / torso direction and shaping, twist, launch, line stop charge; weak-hip robots L U(0.7,1), R U(0.35,1). The base stays the **clearance** objective.
- The V50 13° stop also pays the **line-cost-rate stop charge** of §3 (last term).
- $k_p$ is the untuned 0.134 (no `pitch_file` in `line_W`).
- **Values (lock_off g2_2187k):** β 0, $k_g$ 0 (gait bands off); $w_d$ tuned from 0.5, reached the cap **5.0** at 1.3M and stayed there (`runs/v52_lock_off/train_state.json`); V50 stop-charge cap 2000; friction per walk {4, 6, 8, 10}; fresh reward normaliser.
- Code: `experiments/lock_v52_20261212/v52.py:46-72, 94-116`; tuner `train_v52.py:245-268`.
- **Changed vs parent:** adds the whole V41.2 straightness stack (auto-tuned $w_d$) and weak-hip robots to the V51 env; the 13° stop also charges the line-cost rate.

---

## 8. V60 pitch band + longitudinal stability (`v60_2_pitch_8_13` g1_2162k)

V60.2 is the V50 env of its parent `v50_8` g0_7200k (clearance base, $r^{\rm pitch}$ $k_p$ 0.134, 13° stop, barrier, gait bands vs the V50 gait reference) with **every V50 cost × family scale $s$**, a pitch band and stability terms. Surfaces per walk: 50 % randomised rug, 50 % friction {4, 6, 8, 10}.

```math
r^{\rm V60}_t=r^{\rm V50}_t\big|_{k_g=3s,\ \text{barrier}\ 0.3s,\ C^{50}\ \text{cap}\ 50000s}+\mathbf 1[t\ge2\text{ s}]\big(r^{\omega}_t+r^{a}_t\big)+\mathbf 1[\text{cycle }k]\big(r^{\rm band}_k+r^{\rm osc}_k+r^{\rm os}_k\big)
```

**Pitch band (per gait cycle, cycle mean of $p$ over ticks after 2 s)**

```math
r^{\rm band}_k=-s\big(5e_k+5e_k^2+2e_k^3\big),\qquad e_k=(p_{\rm lo}-\bar p_k)^++(\bar p_k-13^\circ)^+
```

**Per tick (after 2 s)**

```math
r^{\omega}_t=-0.5\,s\Big(\frac{(|\bar\omega_{y,t}|-45)^+}{10}\Big)^2,\qquad r^{a}_t=-0.5\,s\Big(\frac{(|a_t|-2.5)^+}{0.5}\Big)^2
```

- $\bar\omega_y$ = torso pitch rate (deg/s) low-passed with τ = 0.1 s ($\bar\omega\leftarrow\bar\omega+\frac{0.02}{0.1}(\omega-\bar\omega)$); $\bar v$ = forward torso speed along the start heading low-passed the same way; $a_t=(\bar v_t-\bar v_{t-1})/0.02$ (m/s²).

**Per gait cycle (cycle means of the raw speed $\bar v_k$ and of $\bar p_k$, ticks after 2 s)**

```math
r^{\rm osc}_k=-s\Big[2\,\kappa_v\Big(\frac{(|\Delta\bar v_k|-0.025)^+}{0.01}\Big)^2+2\,\kappa_p\Big(\frac{(|\Delta\bar p_k|-2)^+}{0.5}\Big)^2\Big]
```

```math
r^{\rm os}_k=-2s\Big(\frac{(\bar v_k-1.15\,v^{\rm ref}_k-0.005)^+}{0.01}\Big)^2\quad(\text{from the 4th cycle}),\qquad v^{\rm ref}\leftarrow v^{\rm ref}+0.3(\bar v_k-v^{\rm ref})
```

- $\Delta$ = change vs the previous cycle; $\kappa=1.5$ when the change reverses sign vs the previous change (surge → correction), else 1.
- The band and stability costs are added to the V50 stop-charge rate $r^{50}$ (from the next tick), so stopping does not escape them.
- **Values (V60.2):** $s$ = 1, $p_{\rm lo}$ = 8°, $k_g$ = 3, barrier 0.3, $C^{50}$ cap 50,000; loss anchor **β = 0.01 fixed**, anchored to `v13_CL_clearance_3500k` (the V50.8 family's anchor; the docstring says "own parent", the code uses the original clearance walker), start + `ret_rms` from V50.8 g0_7200k.
- Code: `experiments/pitch_v60_20261212/v60.py:65-87, 94-99, 137-139, 151-156, 187-242`; `train_v60.py:23, 167-177`; scale `results/scale_v60.json`.
- **Changed vs parent:** adds a cubic cycle-mean pitch band [8°, 13°] and four longitudinal-stability costs (pitch rate, acceleration, speed overshoot, cycle-to-cycle oscillation); the lock becomes a fixed β = 0.01; surfaces become 50 % rug.

Variants with the same terms (not the named pick):
- **V60.3** band [10, 13].
- **V60.5 / V60.6** (`v41p2` family): env = line `straight` + the V41.2 stack at fixed $w_d$ = 5, $k_p$ = 0.536, weak-hip robots, gait reference `results/gait_ref_v41p2.json`, the V52 line-rate charge on the 13° stop, **$s$ = 130** (= round(471/3.63), ratio of |return| per cycle, `results/scale_v60.json`).
- **V60.7–9** (`w6000k` family, `experiments/pitch_v60w_20261212/v60.py:81-85, 120-125`): clearance base with V19 straightness B ($w_{\rm lat}$ 0.5, $w_{\rm head}$ 0.3, xt_free 3 mm, head_free 1.5°), gait reference w6000k, $s$ = 1.0, bands [6, 13] / [8, 13] / [10, 13].

---

## 9. V62 exact pitch target (`v62_1_pitch_13` g0_6858k)

V60.2's training env with four switches and one new term:

| V60.2 term | V62 |
|---|---|
| $r^{\rm pitch}$ (above 12°) | **off** |
| V60 band [8, 13] | **off** |
| V50 13° stop and 11.5° barrier | **off**, replaced by the Pi floor tilt rule below |
| env tilt stop (15°) | 20° |
| $C^{50}$ cap 50,000 | $2\times10^6$ |

```math
r^{\rm V62}_t=r^{\rm V60.2\,(switched)}_t+r^{\rm tgt}_t+r^{\rm Pi\,bar}_t+\mathbf 1[\tau_t>b_t]\Big(-50+C^{\rm R13}+\max\big(\rho_{50}(T_w-n),-2\times10^6\big)\Big)
```

```math
r^{\rm tgt}_t=-\lambda\cdot\tfrac12\big(e_t^2+e_t^4\big)\,\rho^{\rm cmd}_t,\qquad e_t=\frac{p_t-T}{2},\qquad \rho^{\rm cmd}_t=\mathrm{clip}_{[0,1]}\big(v^{\rm cmd}_t/0.025\big)
```

```math
b_t=\min\!\Big(20,\ 15+5\,\frac{(p_t^+)^2}{p_t^2+\varphi_t^2}\Big),\qquad r^{\rm Pi\,bar}_t=-0.3\,\big((\tau_t-(b_t-2))^+\big)^2
```

- $\tau_t>b_t$ (the robot's own safety rule: 20° pure forward, 15° roll or backward) terminates the walk. $\rho^{\rm cmd}$ = the startup command ramp (0 → 1 over the first 2.5 s). The pitch and barrier costs also feed the V50 stop-charge rate.
- **Values (V62.1):** $T$ = 13°, $\lambda$ = **0.6045** = V60.2's median positive walking reward per steady tick (progress + grip + straightness + steps; `results/lambda_v62.json`). All other V60.2 terms unchanged (gait bands $k_g$ 3, stability $s$ 1, β 0.01 to v13_CL_clearance_3500k). V62.2: $T$ = 14°.
- Code: `experiments/pitch_v62_20261212/v62.py:57-67, 73-82, 89-92, 105-140`.
- **Changed vs parent:** the asymmetric [8, 13] band and every fixed 13° limit are replaced by a symmetric quadratic + quartic penalty around an exact target and the Pi's own tilt-stop rule.

---

## 10. V63 pitch target 10° with clearance preservation (`v63_1_pitch_10` g0_5200k)

V62's switches + V62's target / Pi-rule terms, with three changes: (1) the measured Pi servo-bus timing model (bus A, one controller) in the env; (2) **robot-equivalent pitch** $p=\theta+3.2^\circ+c$, $c$ = 2.590° (V60.2's rug mean in this env 7.41° → its physical 10°), used in the target, the barrier and the Pi rule; (3) clearance-preservation costs.

```math
r^{\rm V63}_t=r^{\rm V62\,env}_t+\rho^{\rm cmd}_t\Big[-\lambda\tfrac12(e_t^2+e_t^4)-k_c\big(c^{\rm clr}_t+c^{\rm prem}_t+c^{\rm high}_t+c^{\rm asym}_t\big)-\lambda_c\textstyle\sum_{i\in\mathcal D_t}\min\big((n^{\rm low}_i-2)^+,5\big)-1.0\,\lambda\,\mathbf 1^{\rm drag}_t-2.0\,\lambda\,\mathbf 1^{\rm flight}_t\Big]
```

**Swings and touchdowns.** A swing = foot load ≤ 0.05 BW; a touchdown ends a swing of ≥ 3 ticks after 0.5 s. Per swing: lift = rise of the foot body above its lift-off height (mm); apex = highest point of the lowest sole point above the floor / pile top (mm); air = swing ticks. Per foot, at each touchdown, EMAs (α 0.15, initialised at V60.2's means) of lift, apex, air, and a slow EMA (α 0.05) of lift are updated, and the deficit

```math
\Delta_f=\max\big(0,\ \text{lift}^{\rm ref}_f-\widehat{\text{lift}}_f,\ \text{apex}^{\rm ref}_f-\widehat{\text{apex}}_f\big)\ [\text{mm}]
```

**Per-tick clearance costs** (from the current smoothed values; references per foot and per surface class rug / hard):

```math
c^{\rm clr}_t=\sum_f\tfrac12\,h(\Delta_f),\qquad h(d)=\begin{cases}d^2 & d\le4\\ 16+8(d-4) & d>4\end{cases}
```

```math
c^{\rm prem}_t=\sum_f\tfrac12\Big(\frac{(0.9-\widehat{\text{air}}_f/\text{air}^{\rm ref}_f)^+}{0.1}\Big)^2,\qquad c^{\rm high}_t=\sum_f\tfrac12\cdot0.1\,\big((\widehat{\text{lift}}_f-\text{lift}^{\rm ref}_f-6)^+\big)^2
```

```math
c^{\rm asym}_t=\Big(\big(|\widetilde{\text{lift}}_L-\widetilde{\text{lift}}_R|-(a^{\rm ref}+2)\big)^+\Big)^2
```

- **Streak (per touchdown):** $n^{\rm low}_i$ = consecutive steps of that foot with raw lift < V60.2's p25 lift or raw apex < its p25 apex.
- **Drag (per tick):** a foot with load ≤ 0.30 BW sliding > 0.10 m/s while the other foot carries > 0.5 BW, counted only while the running drag share (EMA over 100 ticks) exceeds 1.25 × V60.2's share on that surface class (rug 0.0723, hard 0.0203).
- **Flight (per tick, after 0.5 s):** both feet ≤ 0.05 BW.
- All costs are multiplied by the command ramp and fed into the V50 stop-charge rate (cap $2\times10^6$).

**Values (V63.1, `results/baseline_v63.json`):** $T$ = 10°, $\lambda$ = 0.5784 (V60.2's positive walking reward per steady tick in this env), $\lambda_c$ = 7.3667, $f_{\rm steps}$ = 3.926 touchdowns/s, $k_c=\lambda_c f_{\rm steps}/50$ = 0.5784, $c$ = 2.590°. References (mm; lift / apex / air ticks / p25 lift / p25 apex):

| class | left | right | $a^{\rm ref}$ |
|---|---|---|---|
| rug | 5.81 / 7.61 / 6.86 / 4.07 / 5.38 | 6.53 / 8.47 / 7.12 / 1.59 / 5.43 | 0.722 |
| hard | 9.83 / 11.49 / 8.78 / 5.67 / 8.06 | 10.19 / 12.10 / 9.05 / 6.64 / 9.00 | 0.355 |

Everything else as V62 (gait bands $k_g$ 3 vs the V50.8 gait, V60 stability $s$ 1, β 0.01 fixed to v13_CL_clearance_3500k, 50 % rug).

- Code: `experiments/pitch_v63_20261213/v63.py:63-91, 107-149, 181-187, 199-292`.
- **Changed vs parent (V62 recipe):** target 13° → 10° on a calibrated (+2.59°) pitch, actuation through the measured servo-bus model, plus per-foot clearance / premature-contact / high-step / asymmetry / streak / drag / flight costs against V60.2's own measured stepping.
- Note: the module docstring describes the clearance cost as per-touchdown $\lambda_c\,\text{deficit}^2\times$ a streak multiplier; the **code** (transcribed above) charges the smoothed deficit per tick plus a separate streak term.

## 11. V66 pitch band 8–12° (`v66_1_band_8_12` g0_1000k)

V63 recipe copied unchanged (target $T$ = 10°, same $\lambda$, $\lambda_c$, $c$, references) plus a band term on the same robot-equivalent pitch:

```math
r^{\rm V66}_t=r^{\rm V63}_t\big|_{T=10}-\lambda\,k_b\big(d_t^2+d_t^3\big)\,\rho^{\rm cmd}_t,\qquad d_t=\max\big(0,\ 8^\circ-p_t,\ p_t-12^\circ\big)
```

- **Values:** $k_b$ = **2** (V66.1), 8 (V66.2); $\lambda$ = 0.5784 (`results/baseline_v66.json`, same constants as V63).
- Code: `experiments/pitch_v66_20261213/v66.py:71-80, 217`.
- **Changed vs parent (V63 recipe):** adds a quadratic + cubic penalty outside [8°, 12°] on top of the 10° target.

---

## 12. Turn, stop and transitions: V61, V65, V67

These reuse the **V3 turn environment** (`Turn3Env`) reward; V65 and V67 add the V4 `rew4` terms. The base is summarised; added terms are exact.

**Trainer (all three):** the §0.2 PPO settings, `VecNormalize(norm_reward=True, γ 0.99, clip 10)` with `ret_rms` from the parent checkpoint, critic warm-up (`turn_v61_20261212/train_v61.py:22-23, 161-176`; `loco_v65_20261213/train_v65.py:26-27, 55-64`; `transition_v67_20261213/train_v67.py:56-65`). V61 also adds the loss anchor 0.01·½Σ((μ−μ_p)/σ_p)² to the V3 turn net (`train_v61.py:67-75`); V65 has none.

### 12.0 Shared base: V3 turn env

One signed policy runs walk → turn → K3 finish → brake → stand.

| phase | reward | code |
|---|---|---|
| walking (before the command) | V15 walking scorer = V13 base + V14 balance terms (pitch free 6.5°, full 13.5°, w_pitch 0.4, sustain 0.3, pitch rate 0.4, balance stop −50) | `experiments/stop_and_stand_v15/s15/common15.py:71-85`, `experiments/walk_v14/v14/reward14.py:42-66` |
| turn | $r_{\rm turn}$ below; fall / protective stop: −300 − 0.4·(ticks left) | `experiments/night_v17/n17/env_t17.py:204-264`; `experiments/night_v17/runs/v17_20261205/config_used.json` |
| after the stop request | $r_{\rm stop}$ below; once on reaching standing −30·$c_2$(travel; 0.05, 0.15 m); +100 if the V15 hold rules pass / +150 strict success; fall −100 − 1.0·(ticks left) | `experiments/stop_and_stand_v15/s15/env_s15.py:246-283`, `env_t17.py:269-287`, `experiments/turn_models/turn_90_v3/t3/train3.py:29-31, 53-56` |
| any | plan-anchored heading watchdog: $\lvert\psi-\psi_{\rm plan}(t)\rvert>20^\circ$ → protective stop | `experiments/turn_models/turn_90_v3/t3/env3.py:90-95` |

```math
r_{\rm turn}=0.5\,\frac{\operatorname{clip}(\Delta\pi_k,\pm0.05)}{\omega_{\rm turn}\Delta t}-0.1-0.2\,c_2(|e_{\rm ref}|;3,15)-0.3\,c_2(\lVert\boldsymbol\omega\rVert;0.8,2.5)-0.3\,c_2(\theta_{\rm tilt};6,13)-0.1\,c_2(v_{\rm slip};5,40)
```

```math
r_{\rm stop}=1-0.4\min\!\big(1,(\lVert\boldsymbol\omega\rVert/0.6)^2\big)-0.4\,c_2(\Delta\theta_{\rm hold};2,8)-1.0\min\!\big(1,(v/0.015)^2\big)-0.8\,c_2(v_{\rm slip};1,15)-0.5\,\mathbf 1_{\rm lift}+0.5\,\mathbf 1_{\rm standing}-0.4\,c_2(|e_\psi|;1,5)
```

$\omega_{\rm turn}$ = 15°/s × rate_scale; $\Delta\pi$ = progress toward the target heading this tick (rad); the speed term of $r_{\rm stop}$ applies from 1 s after the request.

### 12.1 V61 left 90° turn with a pitch band (`turn_v61_20261212`)

V3 reward unchanged (P50 profile, rate_scale 0.5; strict-success bonus only), left turns only, 1.839 kg, surfaces 50 % rug / 25 % friction 4–10 / 25 % V3 grips. Pitch $p=\theta+3.2^\circ$, scale **$s$ = 11** (turn-env reward per cycle 39.5 vs 3.63 in the V50 env, `results/scale_v61.json`), $t$ = time since reset, LOCO = {walk, turn, finish}.

```math
r^{\rm V61}=r^{\rm V3}+r_{\rm bar}+r_\omega+r_a+r_{\dot\psi}+r_{\rm past}+r_{\rm drag}+r_{\rm band}+r_{\rm osc}+r_{\rm os}
```

```math
r_{\rm bar}=-0.3\,s\,\big((\tau-11.5)^+\big)^2,\qquad r_{\dot\psi}=-0.5\,s\Big(\frac{(|\bar\omega_z|-1.3\,\dot\psi_{\rm plan}-5)^+}{5}\Big)^2,\qquad r_{\rm past}=-0.5\,s\Big(\frac{(\Delta\psi_{\rm prog}-93)^+}{2}\Big)^2
```

```math
r_{\rm drag}=-0.05\,s\sum_f\mathbf 1\big[\ell_f<0.05,\ z_f<4\,\text{mm}+m_{\rm rug},\ \lVert\dot{\mathbf x}_f\rVert>0.05\big]\cdot1000\,\lVert\dot{\mathbf x}_f\rVert\,\Delta t
```

- $r_\omega$, $r_a$ (every tick from 2 s, all phases), $r_{\rm band}$ (per cycle, LOCO only, $p_{\rm lo}$ per arm, max 13°), $r_{\rm osc}$, $r_{\rm os}$: exactly the V60 formulas of §8 with $s$ = 11.
- $\bar\omega_z$ = gyro z (deg/s) low-passed τ = 0.25 s; $r_{\dot\psi}$ and $r_{\rm past}$ apply in turn and finish.
- Hard 13° total-tilt stop: terminate, + (−10) (`cfg2.rewards.termination`, unscaled).
- Arms (differ only in $p_{\rm lo}$): `v61_1_pitch_6_13` g0_1000k, `v61_2_pitch_8_13` g0_1600k, `v61_3_pitch_10_13` g0_1000k. REPORT_V61 makes no pick (no arm beat the parent).
- Code: `experiments/turn_v61_20261212/v61.py:53-73, 80-85, 103-107, 221-317`.
- **Changed vs parent:** V3 reward untouched; adds the V60 band and stability terms ×11, yaw-rate / heading overshoot, foot drag, a tilt barrier from 11.5° and a hard 13° stop.

### 12.2 V65 turn / stop loop (`c8_R1454k`, LATE_SLOW4 profile, 30 s)

Base `Pres4Env` (`experiments/turn_models/turn_90_v4/t4/env4.py:83`): V3 reward + `rew4`, one continuous episode of segments; a frozen V60.2 walker and frozen S17 stop run inside `reset()` (unrewarded); the learner turns from rest (90 %) or while walking (10 %). Strict-success bonus only. $e_s$ = signed heading error past the final target (deg), $x=\tau/T_{\rm turn}$.

```math
r_{\rm plan}=-w_{\rm plan}\,c_2\big(|\psi-\psi_{\rm plan}(t)|;\,f_{\rm plan},\,15\big)
```

```math
r_{\rm over}=-0.6\,c_2\big(e_s^+;1,8\big)\ \ \text{if remaining}\le20^\circ\ \text{or}\ x\ge1,\qquad r_{\rm spin}=-0.4\,c_2(|\omega_z|;4,20)\ \ \text{if}\ x\ge1
```

```math
r_{\rm reach}=+30\ \text{once}\ (x\ge1,\ |e_s|\le3^\circ,\ |\omega_z|\le5^\circ/\text{s}),\qquad r_{\rm partial}=-100\ \text{once if braking starts with}\ |e_s|>10^\circ,\qquad r_{\rm in5}=\pm0.3\ \text{per standing tick}
```

```math
r_{\rm extra}=W\Big[-k_{hi}\big((p-P_{HI})^+\big)^2-k_{lo}\big((P_{LO}-p)^+\big)^2-k_{\rm drag}\textstyle\sum_f\mathbf 1[\ell_f<0.05,\ z_f-m<4\,\text{mm},\ v_f>0.05]\,1000\,v_f\Delta t\Big],\qquad p=\theta+3.2+2.6
```

Defaults $P_{HI}$ 12, $k_{hi}$ 0.2, $P_{LO}$ 4, $k_{lo}$ 0.2, $k_{\rm drag}$ 0.5 (`v65.py:50, 53, 63-67, 135-169`, applied on every learner tick, `v65.py:210-214`). $r^{\rm V65}=r^{\rm V3}+r^{\rm rew4}+r_{\rm extra}$ (`env4.py:361-397`).

Lineage of `c8_R1454k` (per-run `config.json`):

| cycle | run → checkpoint | parent | profile | surfaces rug / fric / grips | $w_{\rm plan}$, $f_{\rm plan}$ | $W$ |
|---|---|---|---|---|---|---|
| 1 | c1_R_plan_rug → 584k | V3 ckpt_15418k | LATE_SLOW (18 s) | .60 / .25 / .15 | 1.0, 2° | 1 (defaults) |
| 2 | c2_R_cont584 → 365k | c1 R584k | LATE_SLOW | .60 / .25 / .15 | 1.0, 2° | 1 |
| 3 | c3_J_both → 241k | c2 R365k | LATE_SLOW | .60 / .25 / .15 | 1.0, 2° | 1 |
| 4 | c4_L_noshape_slow30 → 1490k | c3 J241k | LATE_SLOW4 (30 s) | .60 / .25 / .15 | 1.0, 2° | **0** |
| 8 | c8_R_rugonly → **1454k** | c4 L1490k | LATE_SLOW4 | **1.0** / 0 / 0 | 1.0, 2° | **0** |

- **Changed vs parent:** vs V3, plan tracking $w_{\rm plan}$ 0.3 → 1.0 with a 2° free zone (env4 default 0.3 / 3°); the pitch cap / floor / drag shaping was on in cycles 1–3 and **off** in cycles 4 and 8. c8 and its parent c4 L1490k have the same reward; only direction (left → right) and surfaces (rug 0.6 → 1.0) changed.

### 12.3 V67 stop / turn transitions (`transition_v67_20261213`)

Base = V65 `Pres4Env` with V65's `_extra` off. Turn arms keep `rew4` ($w_{\rm plan}$ 1.0 / 2°); stop arms act from each Stop_and_Stand request through the hold, base = the V3 stop scorer. Not reward terms: servo dead time 40–90 ms, servo strength 0.85–1.10, torso pitch pushes, hold authority `k_post`.

Pitch $p=\theta+3.2+2.6+\Delta(\text{phase},t_s)$, rate $\dot p\leftarrow0.5\dot p+0.5(p_k-p_{k-1})/0.02$; $t_s$ = time since the segment start, $t_r$ = stop-request time, $S(x)=x^2(3-2x)$ on clip$_{[0,1]}(x)$, $p_0$ = clip($p$ at request, 4, 14) (`pmap_v67.py:45-74`):

```math
\Delta=\begin{cases}0 & \text{walk}\\ 3.1(1-S(t_s/3)) & \text{restart}\\ 3.1\,S((t_s-t_r)/1.5) & \text{brake / stand (also after a turn)}\\ 3.1+1.6\,S(t_s) & \text{turn start},\ t_s<1\\ 4.7(1-S((t_s-1)/5)) & \text{turn},\ t_s\ge1\end{cases}
```

```math
(T,h)=\begin{cases}(10,2) & \text{walk}\\ (6+4u,\,1+u),\ u=S(t_s/3) & \text{restart}\\ (p_0+(6-p_0)u,\,2-u),\ u=S((t_s-t_r)/1.5) & \text{brake / stand}\\ (7+3u,\,1+u),\ u=S((t_s-3)/3) & \text{turn}\end{cases}
```

```math
e=\frac{p-T}{h},\quad v=\min\big(3,(|e|-1)^+\big),\quad \sigma=\min(3,1+n_{\rm out}/25),\quad v_p=\min\Big(3,\Big(\Big|\frac{p+0.15\dot p-T}{h}\Big|-1\Big)^+\Big)
```

```math
\text{raw}=w_1e^2+w_2e^4+\sigma(w_3v^2+w_4v^4)+w_pv_p^2+w_b(|e|-0.7)\tfrac{|\dot p|}{20}\mathbf 1[|e|>0.7,e\dot p>0]+w_r\Big(\tfrac{(|\dot p|-\omega_\phi)^+}{\omega_\phi}\Big)^2+w_a\Big(\tfrac{(|\ddot p|-800)^+}{800}\Big)^2+w_s\tfrac{|\dot p|+|\dot r|}{5}\mathbf 1[\text{first 1 s of a stand}]
```

```math
r_{\rm shape}=-\text{cap}\cdot\tanh(\text{raw}/\text{cap}),\qquad r_{\rm ready}=r_{\rm rdy}\Big(1-\tfrac{|p-6|}{2}\Big)^+\Big(1-\tfrac{|\dot p|}{10}\Big)^+\ \text{(once per learner hold ending in stand, no fall)}
```

```math
r_{\rm foot}=-\sum_f 1000\,v_f\Delta t\Big(k_{\rm drag}\mathbf 1[\ell_f<0.05,\ z_f<4\,\text{mm},\ v_f>0.05]+k_{\rm slip}\mathbf 1[\text{else}\ \ell_f>0.5,\ v_f>0.01]\Big),\qquad r^{\rm V67}=r^{\rm V3}+r^{\rm rew4}+r_{\rm shape}+r_{\rm foot}+r_{\rm ready}+r_{\rm seq}
```

- $n_{\rm out}$ = consecutive ticks with $v>0$; $\omega_\phi$ = 5°/s (stand), 25°/s (brake, turn-brake, turn start, restart), 40°/s (walk, turn); $r_{\rm seq}$ once if every segment completed without a protective stop.
- Weights: **strong** $w_1$ 0.05, $w_2$ 0.05, $w_3$ 1, $w_4$ 1, $w_p$ 0.5, $w_b$ 0.5, $w_r$ 0.3, $w_a$ 0.1, $w_s$ 0.2, cap 10 (`pmap_v67.py:35`); **moderate** = same with $w_3=w_4=0.3$, cap 3.

| rank | bundle | arm | learner from | k_post | shaping | $k_{\rm drag}$ | $k_{\rm slip}$ | $r_{\rm rdy}$ | $r_{\rm seq}$ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2a_T1391 | T2a turn | c4 L1490k | 0.15 | strong | 0.02 | 0.02 | – | 0 |
| 2 | 2b_T887 | T2b turn | L1490k | 0.15 | moderate | 0.02 | 0.02 | – | 0 |
| 3 | 2c_T1475 | T2c turn (80 % pushes) | L1490k | 0.15 | strong | 0.02 | 0.02 | – | 0 |
| 4–6 | 1a_S288 / 1c_S329 / 1b_S344 | S1a / S1c / S1b stop | S17 3500k | 0.15 / 0.15 / 0.60 | strong / moderate / strong | 0.05 | 0.02 | 20 | 0 |
| 7–9 | 3_pair, 3S_441, 3T_2012 | S3 / T3 | S1b 344k / T2a 1391k | 0.60 | strong | 0.05 / 0.02 | 0.02 | 20 / – | **100** |

- Code: `experiments/transition_v67_20261213/v67.py:42-61, 73-124, 259-273, 376-377`; `pmap_v67.py:35, 45-74, 98-143`.
- **Changed vs parent:** V65's fixed pitch cap / floor and drag terms (already off for L1490k) are replaced by a phase-mapped pitch-target shaper with a soft per-tick cap, light drag / slip costs, a readiness bonus (stop arms) and a sequence bonus (V67.3).

---

## 13. Doubts and ambiguities

1. **Walk length.** The original V13 parents trained on 10 s walks; every model here uses 30 s ($T_w$ = 1500), which changes the T-dependent base constants (table in §0.3) but not the per-swing / per-touchdown weights.
2. **Tuned weights.** $w_d$ and $k_p$ are tuned online. V41.2 40.8M and V52 lock_off trained at the caps (5.0, 0.536 / 0.134); **V41.4 60.8M** trained at 5.0 until 59.1M, then at a weight backing off to 0.671 — its last 1.7M steps saw a much weaker straightness stack. V31 13514k ended at 0.23–0.37.
3. **V60–V66 anchor.** The V60 docstring says "KL anchor to the arm's own parent"; the code anchors the v50_8 family (V60.2, V62, V63, V66) to `v13_CL_clearance_3500k`. V50.8 was within 0.07° of it, so the difference is small.
4. **V63 docstring vs code.** The docstring describes a per-touchdown deficit² cost with a streak multiplier; the code charges the smoothed deficit per tick plus a separate streak term (transcribed from code).
5. **Stop-charge quirks.** The line stop charge (§3) does not clamp the rate to ≤ 0 (V50's does); V50's rate includes the 13° stop penalty of the stopping tick itself; V60 band / stability costs enter the V50 rate one tick late.
6. **V52 pitch cost** stays at 0.134 (not V41.2's tuned 0.536), because `line_W` does not pass the pitch file.
7. **V61** has no recommended arm (REPORT_V61 makes no pick); its 13° stop adds only the env's −10, unscaled, while V3's own −300 / −100 fall penalties apply inside turn / stop phases.
8. **V65 / V67** use pitch calibration 2.6 in training; REPORT_V67's "+2.24" is the evaluation calibration.
9. Not covered as named models: the `dir` / `pow2` / `accum` line arms, V37 / V38 / V41.1 / V41.3 side branches, and the F1 speed-curriculum stages (a per-cycle speed reward $3(1-\min(1,|v_c-v^*|/0.05))$, `line.py:575-576`; F1.1–F1.3 never advanced the command, F1.10+ never started).
