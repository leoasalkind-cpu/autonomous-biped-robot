# Reward functions of the main improvements

The exact per-tick training reward behind each main step of the [lineage tree](README.md), transcribed from the environment code.
The coefficients are the values in effect for the named checkpoint: run configs, hot-reload histories and resumed settings, not
code defaults. This page gives the main equation of each improvement. The detailed files define every symbol and list every
coefficient, termination rule and code line:

| Era | Detailed file |
|---|---|
| V1 → V23 (11-19 → 12-08) | [`reward_functions_detailed/1_early_V1-V23.md`](reward_functions_detailed/1_early_V1-V23.md) |
| V13 line → V67 (12-09 → 12-13) | [`reward_functions_detailed/2_middle_V13line-V67.md`](reward_functions_detailed/2_middle_V13line-V67.md) |
| V80 → V131 (12-13 → 12-20) | [`reward_functions_detailed/3_late_V80-V131.md`](reward_functions_detailed/3_late_V80-V131.md) |

## Conventions

**Timing**
- One policy tick is $\Delta t = 0.02$ s (50 Hz, 20 physics sub-steps). Every reward is per tick.

**Notation**
- $(x)_+=\max(x,0)$, and $\mathbf 1[\cdot]$ is 1 if true.
- $c_2(x;f,F)=\min\big(1,((x-f)_+/(F-f))^2\big)$ is the bounded "free up to $f$, full at $F$" cost used by the scorers.

**Robot state**
- $\theta$ = torso pitch, $\phi$ = roll, $\psi$ = heading error, $\omega$ = gyro (rad/s), $\omega_{xy}$ = tilt rate.
- $q$ = the 8 joint angles, $u$ = the 8 servo targets, $a\in[-1,1]^8$ = the PPO action.
- BW = body weight.

**Reward normalisation** (every run). stable-baselines3 `VecNormalize` divides each reward by the running standard deviation of
the discounted return and clips it to $\pm10$. The discount is $\gamma=0.99$, and 0.98 from V120 on.

## How the reward evolved

| Models | What the network outputs | Reward family |
|---|---|---|
| V1 | joint offsets from the home pose | task terms gated by speed tracking × $e^{-\sum 29\text{ penalties}}$ |
| Goal V2 → V05 | a residual on a stepping reference gait | imitation, contact, clearance, steps, speed, goal progress × $e^{-\sum\text{penalties}}$, plus V04 touchdown costs and V05 pace terms |
| V06 → V8 | a correction added to frozen networks (composites) | the parent's reward plus startup / effort costs, then the bounded R8 walking objective |
| V9 → V13 | the same correction, continued | the "scorer" rewards: progress, grip and straightness × hardware factor $e^{-H}$, plus step credit and clearance / alignment terms |
| V21 → V23 | – | + human-gait reference curriculum, then Pi-feasible timing and stop rules |
| V13 line → V41 | – | + footprint-line and heading terms for straight walking |
| V50 → V66 | – | + friction randomisation, an anchor to the parent, a body-pitch band and a clearance gate |
| V65 / V67 | turn and stop networks | turn / stop task rewards in a self-improving loop |
| V80 → V113 | – | the speedster rewards replace the environment reward: speed pay, Pi-stop margins, posture target, heading, imitation of a real walk, running terms |
| V120 / V122 | joint targets on a teacher-gait reference (new network) | imitation of hand-built teacher gaits: pose, velocity, contacts, lean, heading, speed |
| V124 → V131 | – | imitation of a speed-blended teacher family + balance, straightness, top-speed, impact and fall costs, then recovery freedom, the back-to-walk bonus and the three V131 strategies |

---

## 1. V1: the first reward (11-19)

Joint targets were offsets from the home pose, $u=\mathrm{clip}(q^{home}+0.5\,\bar a_t)$. The reward multiplies task terms, gated by
speed tracking $T_t$ and a stepping gate $G_t$, by one exponential of 29 penalties:

```math
r_t=\Big(0.2+T_t\,G_t\big[\,2.0+R^{latyaw}_t+R^{head}_t+R^{contact}_t+R^{clear}_t\big]\Big)\exp\!\Big(-\sum_{i=1}^{29}P_{i,t}\Big)-10\cdot\mathbf{1}[\text{fall or break}]
```

```math
T_t=0.7\,e^{-\epsilon_t^2/0.25}+0.3\,e^{-\epsilon_t^2/1.0},\qquad \epsilon_t^2=\frac{(v_x-v^{cmd}_x)^2+(v_y-v^{cmd}_y)^2}{\max(|v^{cmd}_x|,\,0.05)^2}
```

**Why it failed:** the break rule (raw 1 ms foot force > 3 BW) ended almost every real footstep, so V1 never learned to walk.

## 2. Goal V2: a residual on a stepping reference (11-20)

**New design.** A parametric stepping gait $q^{ref}$ (period 0.5135 s, lift 8.57 mm) does the walking. The network adds a small,
low-passed correction:

```math
u_t=\operatorname{clip}\!\big(q^{ref}(\varphi_t,v^{cmd}_t,t;\,A)+0.25\,\bar a_t,\ q^{lo},\ q^{hi}\big),\qquad \bar a_t=0.6\,a_t+0.4\,\bar a_{t-1},\qquad A=0.7325
```

```math
r_t=\Big(0.3+R^{im}_t+R^{cm}_t+R^{clr}_t+R^{step}_t+R^{trk}_t+R^{up}_t+R^{adv}_t+R^{prog}_t+R^{succ}_t+R^{stay}_t\Big)\exp\!\Big(-\sum_i P_{i,t}\Big)-10\cdot\mathbf{1}[\text{stop}_t]
```

```math
R^{im}_t=0.465\,\exp\!\Big(-\tfrac18\lVert q_t-q^{ref}_t\rVert^2/0.02\Big),\qquad R^{trk}_t=\exp\!\big(-((\bar v_x-v^{cmd})/0.03)^2\big),\qquad R^{up}_t=0.4\,\exp\!\big(-(g_x^2+g_y^2)/0.01\big)
```

**The other task terms:**
- $R^{step}=3$ per new alternating real step.
- $R^{adv}$ pays each step's forward advance.
- $R^{prog}=3\,\mathrm{clip}\big((d_{t-1}-d_t)/(0.05\,\Delta t),-1,1.5\big)$: progress toward the goal.
- $R^{succ}=50$ once, on arrival.

**Penalties.** There are 13, including slip, heading, servo load and overload, and the impact of the 5 ms-filtered foot force.

**Stop rules:**
- the break rule uses the 5 ms-filtered foot force;
- the Pi floor rules: tilt > 15°, $\lVert\omega\rVert$ > 3 rad/s, $\lvert\psi\rvert$ > 20°.

## 3. V04 → V05: impact-robust touchdowns and safe acceleration (11-22)

**V04: per-touchdown costs.** They are measured at physics rate and subtracted outside the exponential, against hard landings, too-short
double support and fast sole descent. Bounded pitch and stance-slip penalties are added inside the exponential.

```math
C^{td}_e=10\,\operatorname{clip}\!\Big(\frac{\hat F^{peak}_e-2.0}{1.0},0,1\Big)^2+4\,\operatorname{clip}\!\Big(\frac{40-DS_e}{40},0,1\Big)+1\,\operatorname{clip}\!\Big(\frac{-v_{z,e}-350}{200},0,1\Big)
```

- $\hat F^{peak}_e$: peak foot force (BW).
- $DS_e$: double support (ms).
- $v_{z,e}$: sole descent speed (mm/s).

**V05.** It draws a cruise speed per episode, up to 0.065 m/s, and normalises progress by it. Pace terms $R^{pace}$, $P^{ssslip}$
and $P^{inplace}$ are switched on:

```math
r^{V05}_t=\Big(0.3+\textstyle\sum R^{GV2}_t+R^{SU}_t+R^{pace}_t\Big)\exp\!\Big(-\textstyle\sum P^{GV2}_t-P^{ank}_t-P^{SU}_t-\lambda_{04}P^{pitch}_t-\lambda_{pace}\big(P^{ssslip}_t+P^{inplace}_t\big)\Big)-\lambda_{04}\textstyle\sum_{e}C^{td}_e-10\cdot\mathbf{1}[\text{stop}_t]
```

## 4. V06 → V8: composites on a frozen walker (11-22 → 11-30)

V05-A is frozen. A second network adds a startup correction $\delta$ (V06-A2, first 2.5 s), then a cruise residual $\rho$ (V06-B3).
From V7 on, a whole-episode correction $e$ is added:

```math
a_t=\operatorname{clip}\!\big(a^{V05A}_t+w(t)\,\delta^{A2}_t+0.5\,e_t,\,-1,\,1\big),\qquad w(t)=\begin{cases}1&t\le1.5\text{ s}\\ \tfrac12\big(1+\cos(\pi(t-1.5))\big)&1.5<t<2.5\\0&t\ge2.5\end{cases}
```

**V06-A2.** The learner's reward is V05's, minus startup costs, plus the frozen walker's discounted return over the next 3.5 s,
paid at the hand-over:

```math
r_t=r^{V05}_t-\Big[C^{vel}_t+C^{disp}_t+C^{back}_t+C^{att}_t+C^{flight}_t+C^{lift}_t+C^{stall}_t+C^{eff}_t+5\cdot\mathbf{1}[t=2.5\,\text{s}\wedge n_{alt}<2]\Big]+\mathbf{1}[t=2.5\,\text{s}]\sum_{k=1}^{175}0.99^{k}\,r^{V05}_{t+k}\big(a^{V05A}\big)
```

**V8: the bounded R8 walking objective.** The objective is an alive allowance minus capped costs for lagging or leading the command,
slip, toe drag, drift, heading and late attitude, plus a bonus per clean alternating step. The Pi's return-to-crouch is rewarded.
Branches A/B/C differ only in friction.

```math
r_t=r^{V05}_t-C^{A2}_t\,\mathbf{1}[t<2.5\,\text{s}]+1.0-\min\!\Big(1,\ \sum_i c^{8}_{i,t}\Big)+0.5\,n^{clean}_t-10\cdot\mathbf{1}[\text{Pi stop}]+\mathbf{1}[\text{walk done}]\big(5\cdot\mathbf{1}[\text{return ok}]-10\cdot\mathbf{1}[\text{return failed}]\big)
```

## 5. V9 → V13: the scorer rewards (12-01 → 12-03)

**What replaced the old reward.** The inherited reward is dropped. A "scorer" returns a per-tick part and an event part:

```math
r_t = R^{tick}_t\, e^{-H_t} + R^{event}_t + r^{term}_t
```

- **The hardware factor $e^{-H}$ survives every later scorer.** $H$ adds up impact, servo overload and load, joint-limit, leg-contact,
  back-drive and V04 touchdown costs, plus $0.02\,\overline{(e_t-e_{t-1})^2}$.
- **A stop costs $r^{term}=-50$.** A completed walk earns ±1 for the Pi's return to crouch.

**V9 (R9) shares.** Progress, grip and straightness are paid per tick, with step credit per touchdown and startup credit once:

```math
r^{V9}_t = \big(s_p\,q^{prog}_t + s_g\,q^{grip}_t + s_s\,q^{str}_t\big)\,e^{-H_t} + k_{step}\,\big[\min(N_{exp},C_{t-1}+\kappa_t)-C_{t-1}\big] + k_{start}\,U_t + r^{term}_t
```

| V9 shares of the walking reward | steps | progress | grip | straight | startup |
|---|---|---|---|---|---|
| branches A, B, C | 0.35 | 0.30 | 0.15 | 0.15 | 0.05 |
| branches D, E (named model V9-D) | 0.3132 | 0.2684 | 0.1342 | 0.1342 | 0.15 |

**V10.** Step credit uses the foot placement and is paid on the weaker foot of each pair. Straightness is stride-averaged:

```math
q^{str}_t=1-\min\!\Big(1,\ c(\bar y_t;0.005,0.020)+c(\dot y_t;0.002,0.006)+0.5\,c(\psi_t;3,12)\Big)
```

**V11.** Bounded penalties are added: swing clearance gated by a clean landing, stance foot down, straightness, stance width and
leg lean.

```math
r^{V11}_t = R^{tick,V10}_t e^{-H_t} + R^{event,V10}_t - \sum_{\text{swings}} k_c\,(1-q_k g_k) - P^{st}_t - P^{str}_t - \sum_{\text{touchdowns}}\big(k_w\,c_w + k_l\,c_l\big) + r^{term}_t
```

**V12.** A cost on the common-mode frontal leg lean ("V-legs") is added in double support:

```math
r^{V12}_t=r^{V11}_t-\mathbf{1}[\text{DS}_t]\;w_{cm}\,\min\!\Big(1,\big(\tfrac{(|\delta^{cm}_t|-3^\circ)_+}{7^\circ}\big)^2\Big),\qquad \delta^{cm}_t=\tfrac12\big(d_{L,t}+d_{R,t}\big)
```

**V13: ten single-objective children of V12.** The named model is `v13_cl_str_4000k`, the root of the straight-line branch:

```math
r^{CL\_str}_t=r^{V12\text{-}AL}_t\Big|_{w_{lat}=0.5,\,w_{head}=0.3}-0.2\,c_2\big(|y_t|;\,0.01,\,0.05\big)-\mathbf{1}[t>1\,\text{s}]\;0.3\Big(1-\min\!\Big(1,\frac{(v^{stride}_t)_+}{0.5\cdot0.08202\cdot\operatorname{smoothstep}(t/1\,\text{s})}\Big)\Big)
```

**V13.2 (12-08).** A cubic cost on forward lean above 13° (robot-equivalent pitch) is added:

```math
r^{V13.2}_t=r^{CL\_str}_t-0.134\,\big(\theta^{sim}_t+3.2^\circ-13^\circ\big)_+^3+\mathbf{1}[\text{cycle wrap}]\;0.25\,q^{c}\,\tfrac12\Big[\big(1-c_2(|\psi|;2,10)\big)+\big(1-c_2(|y|;0.01,0.05)\big)\Big]
```

## 6. V21 → V23: human-like gait, then Pi-feasible timing (12-06 → 12-08)

**V21.** The reference gait follows a curriculum toward 40 mm lift and longer strides. It adds toe-height and step-length credit and
an upright-torso cost:

```math
r^{V21}_t=r^{V13\,clr}_t-0.4\,c_2(|\theta_t|;6^\circ,20^\circ)+\sum_{f\,\in\,\text{swing}}\frac{0.6}{25}\min\!\Big(1,\frac{(z^{toe}_{f,t})_+}{h^{\ast}(L)}\Big)+\sum_{f\,\in\,\text{touchdown}}1.5\,\min\!\Big(1,\frac{(\ell_f)_+}{\ell^{\ast}}\Big)
```

**V22.** The gait is retimed toward a Pi-feasible cadence, and the Pi's own stops (target step > 0.12 rad, joint lag > 6° for 0.6 s)
are added, with dense shaping. Every stop pays the full remaining shaping, which closed the cheap-stop loophole of the first run.

```math
r^{V22}_t=r^{V21}_t+0.05\,\operatorname{clip}\!\Big(\frac{\Delta x_t}{v^{cmd}\Delta t},-1,1.5\Big)-0.10\,c_2(|y_t|;0.005,0.06)-0.10\,c_2(|\psi_t|;2,15)-0.30\,c_2(\hat F_t;2.5,5)-0.30\,c_2(\Delta u_t;4.5,6.88)-0.20\big[c_2(\bar\theta_t;8,14)+c_2(\bar\phi_t;8,14)\big]+\dots
```

**Outcome:** 0 of 160 walks completed under the Pi's limits. The branch ended at V23.

## 7. Straight walking: V13 line → V31 → V41.2 (12-09 → 12-11)

All of these wrap the V13 straight walker's reward $r^B$ (the R13 scorer, now on 30 s walks) and add terms. The real robot crabbed
about 21–24° to the right, so the simulation also gets robots with a randomly weak right hip roll.

**V13 line (`v13_line30p_slope` 6258k).** A forward-pitch cost above 12° per tick, and a squared travel-slope cost per gait cycle:

```math
r_t=r^{B}_t-k_p\big((p_t-12^\circ)_+\big)^2-\mathbf 1[\text{cycle }k\text{ ends}]\;w_s\min(\sigma_k,15^\circ)^2,\qquad \sigma_k=\operatorname{atan2}\!\Big(|\bar y_k-\bar y_{k-3}|,\ \max(\bar x_k-\bar x_{k-3},\,0.005\text{ m})\Big)
```

**V31: footprint line.** The slope cost becomes a per-touchdown cubic cost on the angle $\vartheta_i$ of each foot's footprint line,
with a bonus for a straight forward step:

```math
r^{\rm FL}_i=-w_d\,u(\vartheta_i)+0.5\cdot\mathbf 1\big[\vartheta_i<1^\circ\wedge x_i-x_{i-1}>0.01\text{ m}\big],\qquad u(\vartheta)=\begin{cases}(\vartheta/2)^3 & \vartheta\le10^\circ\\ 125+37.5\,(\vartheta-10) & \vartheta>10^\circ\end{cases}
```

**V32 → V41.2: the straightness stack.**
- **Per-touchdown costs:** footprint angle, distance from the start line $d_i$ (cm), hip-roll asymmetry, foot yaw and foot shift.
- **Per-cycle costs:** cycle-level versions of the same.
- **Plus:** twist and launch costs, and a stop charge so that stopping never escapes the line costs.
- **The weight $w_d$ is auto-tuned during training.**

V41.2 made both distance costs linear + quadratic, so they are felt from the first centimetre:

```math
r_t=r^{B}_t+r^{\rm pitch}_t+r^{\rm twist}_t+r^{\rm launch}_t+\sum_{i\in\text{touchdowns}}\big(r^{\rm FL}_i+r^{\rm fd}_i+r^{\rm hip}_i+r^{\rm fyaw}_i+r^{\rm fsh}_i\big)+\mathbf 1[\text{cycle}]\big(r^{\rm td}_k+r^{\rm tyaw}_k+r^{\rm tsh}_k\big)+\mathbf 1[\text{stop}]\,C^{\rm line}
```

```math
r^{\rm fd}_i=-w_d\Big[1.5\,d_i+0.2\min(d_i,20)^2+8\,(d_i-20)_+\Big],\qquad r^{\rm hip}_i=-w_d\Big[\min(|\delta_i|,10)^2+2\,\mathbf 1[\text{other leg landed}]\min\big(|\bar\delta^{L}_{4}-\bar\delta^{R}_{4}|,10\big)^2\Big]
```

**V41.4: lean fix.** It adds a fixed tilt cost above 12°, about 100 times V41.2's tuned pitch cost: $r^{\rm V41.4}_t=r^{\rm V41.2}_t-\big[10\,e_t+20\,e_t^2\big]$ with $e_t=(p_t-12^\circ)_+$.

## 8. Friction and gait lock: V50 → V52 (12-12)

**V50.** Training is on fixed friction levels, using the clearance walker's own reward, plus:
- a total-tilt barrier from 11.5°;
- a hard 13° stop;
- per-cycle gait bands (stride $s_k$, foot path $e_{f,k}$ and stance height $\bar z_k$) around the parent's measured gait;
- an anchor to the parent's actions in the PPO loss (the "lock").

```math
r_t=r^{B,\rm clr}_t+r^{\rm pitch}_t-0.3\big((\tau_t-11.5^\circ)_+\big)^2+\mathbf 1[\text{cycle},\,t\ge2\text{ s}]\,r^{\rm gait}_k+\mathbf 1[\tau_t>13^\circ]\big(-50+C^{\rm R13}\big)+\mathbf 1[\text{stop}]\,C^{50}
```

```math
r^{\rm gait}_k=-k_g\Big[U\!\Big(\tfrac{(|s_k/s^*-1|-0.15)_+}{0.10}\Big)+\operatorname{mean}_f U\!\Big(\tfrac{e_{f,k}}{0.10}\Big)+U\!\Big(\tfrac{(|\bar z_k-z^*|-0.005)_+}{0.005}\Big)\Big],\qquad U(x)=\begin{cases}x^2 & x\le2\\ 4+4(x-2) & x>2\end{cases}
```

**V51** varies only the lock strength. **V52** adds the whole V41.2 straightness stack and weak-hip robots to the V50 world. Its best
arm was `lock_off`.

## 9. Body pitch: V60 → V66 (12-12 → 12-13)

**V60.2 (the hub).** It adds two groups of terms with a common scale $s$:
- a cubic band on the cycle-mean pitch $\bar p_k$, between 8° and 13°;
- longitudinal-stability costs: pitch rate, acceleration, speed overshoot and cycle-to-cycle oscillation.

Half the training floors are rugs.

```math
r^{\rm V60}_t=r^{\rm V50}_t+\mathbf 1[t\ge2\text{ s}]\Big(-0.5\,s\Big(\tfrac{(|\bar\omega_{y}|-45)_+}{10}\Big)^2-0.5\,s\Big(\tfrac{(|a_t|-2.5)_+}{0.5}\Big)^2\Big)+\mathbf 1[\text{cycle}]\big(r^{\rm band}_k+r^{\rm osc}_k+r^{\rm os}_k\big),\qquad r^{\rm band}_k=-s\big(5e_k+5e_k^2+2e_k^3\big),\quad e_k=(8^\circ-\bar p_k)_++(\bar p_k-13^\circ)_+
```

**V62: exact pitch target.** The band becomes a quadratic + quartic cost around an exact target $T$, paid while walking. The fixed
13° limits are replaced by the Pi's own tilt-stop boundary $b_t$:

```math
r^{\rm tgt}_t=-\lambda\cdot\tfrac12\big(e_t^2+e_t^4\big)\,\mathrm{clip}_{[0,1]}\big(v^{\rm cmd}_t/0.025\big),\quad e_t=\frac{p_t-T}{2^\circ},\qquad b_t=\min\!\Big(20^\circ,\ 15^\circ+5^\circ\frac{(p_t)_+^2}{p_t^2+\varphi_t^2}\Big),\qquad r^{\rm Pi\,bar}_t=-0.3\,\big((\tau_t-(b_t-2^\circ))_+\big)^2
```

**V63.1: target 10° without losing foot clearance.** It adds per-foot costs against V60.2's own measured stepping:
- the clearance deficit $\Delta_f$ (lift or apex below the reference);
- premature contact, high steps and asymmetry;
- low-step streaks, drag and flight.

```math
r^{\rm V63}_t=r^{\rm V62\,env}_t+\rho^{\rm cmd}_t\Big[-\lambda\tfrac12(e_t^2+e_t^4)-k_c\big(c^{\rm clr}_t+c^{\rm prem}_t+c^{\rm high}_t+c^{\rm asym}_t\big)-\lambda_c\textstyle\sum_i\min\big((n^{\rm low}_i-2)_+,5\big)-\lambda\,\mathbf 1^{\rm drag}_t-2\lambda\,\mathbf 1^{\rm flight}_t\Big],\qquad c^{\rm clr}_t=\sum_f\tfrac12\,h(\Delta_f)
```

**V66** adds a quadratic + cubic cost outside 8–12° on top of the 10° target: $-\lambda k_b(d_t^2+d_t^3)$, with $d_t=\max(0,\ 8^\circ-p_t,\ p_t-12^\circ)$.

## 10. Turning and stopping: V61, V65, V67 (12-12 → 12-13)

**The V3 turn / stop base.** Turning pays heading progress against the plan. Stopping pays standing still and upright.

```math
r_{\rm turn}=0.5\,\frac{\operatorname{clip}(\Delta\pi_k,\pm0.05)}{\omega_{\rm turn}\Delta t}-0.1-0.2\,c_2(|e_{\rm ref}|;3,15)-0.3\,c_2(\lVert\omega\rVert;0.8,2.5)-0.3\,c_2(\theta_{\rm tilt};6,13)-0.1\,c_2(v_{\rm slip};5,40)
```

```math
r_{\rm stop}=1-0.4\min\!\big(1,(\lVert\omega\rVert/0.6)^2\big)-0.4\,c_2(\Delta\theta_{\rm hold};2,8)-\min\!\big(1,(v/0.015)^2\big)-0.8\,c_2(v_{\rm slip};1,15)-0.5\,\mathbf 1_{\rm lift}+0.5\,\mathbf 1_{\rm standing}-0.4\,c_2(|e_\psi|;1,5)
```

**V61** adds V60's pitch band and stability terms, yaw-rate and heading-overshoot costs, foot drag, and a tilt barrier from 11.5°.

**V65: a self-improving turn / stop loop.** It tracks a heading plan $\psi_{\rm plan}(t)$ more tightly. Its extra terms are overshoot and
spin costs, a +30 bonus for reaching the target heading, and a −100 cost for braking early:

```math
r^{\rm V65}=r^{\rm V3}-1.0\,c_2\big(|\psi-\psi_{\rm plan}(t)|;\,2^\circ,\,15^\circ\big)-0.6\,c_2\big(e_s^+;1,8\big)-0.4\,c_2(|\omega_z|;4,20)+30\cdot\mathbf 1[\text{reached}]-100\cdot\mathbf 1[\text{brake with }|e_s|>10^\circ]
```

**V67.** It replaces V65's fixed pitch limits with a pitch target $T$ and tolerance $h$ that follow the phase: walk, brake, stand,
restart, turn start, turn. A soft per-tick cap applies, plus readiness and sequence bonuses. The detailed file has the phase maps.

## 11. The speedsters V80 → V113 (12-13 → 12-16)

Both lines start from V60.2. The **runner** reward replaces the environment reward entirely, and the **precise** reward adds to it.

**Runner (V100 → V113).** The terms are: speed pay, a short-of-target cost, the Pi joint-step cost, margins to the Pi's tilt / gyro /
heading stops, heading, backward-lean guard, posture band, exact angle, imitation of a real walk, and running terms.

```math
r_t = r^{\mathrm{pay}}_t + \mathrm{ALIVE} - c^{\mathrm{short}}_t - c^{J}_t - c^{M}_t - c^{H}_t - c^{B}_t - c^{P}_t - c^{PX}_t + r^{\mathrm{im}}_t + r^{S}_t + r^{F}_t + r^{BO}_t - c^{LF}_t + r^{HO}_t + r^{KN}_t - c^{LN}_t
```

```math
r^{\mathrm{pay}}_t = W_V\,\frac{\min(v_t,V_{\mathrm{CAP}})}{V_0}\min\!\Big(1,\frac{t}{T_{\mathrm{pay}}}\Big),\qquad
c^{J}_t = K_J\min\!\Big(1,\Big(\frac{(\Delta^J_t-4.5^\circ)_+}{2.38^\circ}\Big)^2\Big)+K_{JX}(\Delta^J_t-6.88^\circ)_+,\qquad
c^{H}_t = K_H\min\!\Big(4,\Big(\frac{(\lvert\psi_t\rvert-H_{DB})_+}{H_{SC}}\Big)^2\Big)
```

```math
c^{M}_t = K_M\Big[\min(1.5,m_\tau)^2+\min(1.5,m_\omega)^2+\min(1.5,m_\psi)^2\Big],\qquad
c^{P}_t = K_P\min\!\Big(6,\Big(\frac{\lvert\theta^{\mathrm{imu}}_t-T_R\rvert}{2^\circ}\Big)^2\Big),\qquad
r^{\mathrm{im}}_t = w(t)\Big[W_{IQ}e^{-\overline{(q-\hat q)^2}/\sigma_Q^2}+W_{IC}e^{-\overline{(u-\hat u)^2}/\sigma_C^2}+W_{IP}e^{-((\theta^{\mathrm{imu}}-\hat\theta)/\sigma_P)^2}\Big]
```

An early stop pays $\mathrm{FALL}$ = 3000 plus the remaining angle and line costs, so stopping never escapes them.

| Run | What it added (coefficients) |
|---|---|
| V100 | speed pay $W_V$ 1 over $V_0$ 0.065 m/s, ALIVE 2, joint step $K_J$ 5 / $K_{JX}$ 100, stop margins $K_M$ 15 |
| V101 | heading $K_H$ 0.5 (2° dead band, 8° scale), backward-lean guard $K_B$ 1 below 4° |
| V102 | "perfect angle" posture band $K_P$ 0.6 around a target simulated-IMU pitch $T_R$ = 8.7° (raised step by step to 11° by V107, toward the 11.5° lean that worked on the robot) |
| V104 | exact-angle cost $\mathrm{PX}_K$ 0.5 |
| V107 | imitation of the real held V101 walk: $W_{IQ}$ 3, $W_{IC}$ 1, $W_{IP}$ 1.5; $T_R$ 11° |
| V109R | GAIT25 running terms: flight $W_F$ 6, bounce $W_{BO}$ 3, foot handover $W_H$ 20, launch-lunge cost $K_{LF}$ 40 (first 4 s), random backward pushes |
| V113 | stride pay $W_S$ 20, knee drive $W_{KN}$ 15, footprint line $K_{LN}$ 0.12, flight $W_F$ 12; posture costs loosened ($K_P$ 0, $\mathrm{PX}_K$ 0.1); heading cost raised to 1.5 / 1° / 4° at 17:10 |

**Precise walkers (V80 → V83).** These add to the V60.2 reward: a cubic pitch cost $P_{80}$ around the posture target, an exact-angle
cost, a margin to the Pi tilt boundary $\beta$, clearance, and staged speed pay:

```math
r_t = r^{V60.2}_t-\lambda\,P_{80}(\theta^{\mathrm{imu}}_t)\,w(t)-\lambda\,\mathrm{PX}_K\,\lambda_{LO}\,g(e)\,w(t)-0.3\,\big(\tau_t-(\beta_t-2^\circ)\big)_+^2-C^{\mathrm{clear}}_t-c^{\mathrm{short}}_t+r^{\mathrm{pay}}_t-\lambda\,c^{J}_t
```

## 12. V120 / V122: imitation restart (12-17)

**What changed.** The network was trained **from random weights** to imitate hand-built running "teacher" gaits (from a Muybridge
photo series), under the real servo speed limits. The environment reward is discarded. $\hat q,\hat{\dot q},\hat s,\hat\theta$ are
the teacher's joint angles, joint velocities, contact schedule and lean at gait phase $\varphi$:

```math
r_t=0.40\,r^{\mathrm{pose}}+0.05\,r^{\mathrm{vel}}+0.15\,r^{\mathrm{con}}+0.05\,r^{\mathrm{lean}}+0.05\,r^{\mathrm{head}}+0.30\,r^{\mathrm{spd}}-c^{J}
```

```math
r^{\mathrm{pose}}=e^{-2\sum_j(q_j-\hat q_j(\varphi))^2},\qquad r^{\mathrm{vel}}=e^{-0.1\sum_j(\dot q_j-\hat{\dot q}_j(\varphi))^2},\qquad r^{\mathrm{con}}=\tfrac12\sum_{i\in\{L,R\}}\mathbf 1\big[\mathbf 1[F_{z,i}>0.05\,mg]=\hat s_i(\varphi)\big],\qquad r^{\mathrm{lean}}=e^{-20(\theta-\hat\theta)^2},\qquad r^{\mathrm{head}}=e^{-(\psi/0.15)^2}
```

$c^J$ is a soft cost on joint-target steps above 4.5° (V120) or 6° (V122 on).

## 13. V124 → V126: walk → run ramp from standing (12-17 → 12-18)

**The reference.** It is a **speed-blended family of 7 teachers** (0.10 … 0.58 m/s), blended at the plan speed $v^s$. The plan
either ramps in time, or, from V124c on, follows a self-paced governor on the robot's own leg-speed estimate. The governor is also
on the Pi:

```math
v^s\leftarrow\mathrm{clip}\Big(v^s+\mathrm{clip}\big(\mathrm{clip}(\hat v^{\mathrm{leg}}+0.03,\,0.10,\,0.53)-v^s,\,-0.3\Delta t,\,0.3\Delta t\big),\,0.10,\,0.53\Big)
```

**The added terms:** balance, a wide speed band, linear and top-speed pay, and straightness:

```math
r_t \mathrel{+}= -c^{\mathrm{bal}}_t + r^{\mathrm{wide}}_t + r^{\mathrm{lin}}_t + r^{\mathrm{top}}_t - c^{\mathrm{st}}_t
```

```math
c^{\mathrm{bal}}=0.02(\omega_{xy}-1.5)_+^2+2\big(\lvert\theta-\hat\theta\rvert-8^\circ\big)_+^2+2\big(\lvert\phi\rvert-6^\circ\big)_+^2,\qquad
r^{\mathrm{wide}}=0.15\,e^{-((v^*-\bar v)_+/0.20)^2},\qquad r^{\mathrm{lin}}=0.05\min\!\Big(1,\frac{(\bar v)_+}{v^*}\Big),\qquad r^{\mathrm{top}}=0.08\min\!\Big(1,\frac{(\bar v)_+}{0.53}\Big)
```

```math
c^{\mathrm{st}}=0.025\min\!\Big(16,\Big(\frac{(\lvert\psi\rvert-1^\circ)_+}{4^\circ}\Big)^2\Big)+0.02\min\!\Big(9,\Big(\frac{\bar v_{\mathrm{lat}}}{0.03}\Big)^2\Big)+0.008\min\!\Big(16,\Big(\frac{y}{0.05}\Big)^2\Big)
```

(angles in rad inside $c^{\mathrm{bal}}$; $\bar v_{\mathrm{lat}}$ sideways velocity, $y$ sideways distance from the start line)

**V125 stable** adds an impact cost above 2.4 BW and a fall cost $k_{\mathrm{fall}}$ = 30. **V126** changes only the friction.

```math
r_t \mathrel{+}= -1.0\,(I_t-2.4)_+^2-30\cdot\mathbf 1[\text{terminated early}]
```

## 14. V127: recovery from pushes, trips, slips and leg sags (12-18)

Random disturbances are applied during training, with an adaptive strength. For 0.8 s after each one, the imitation terms are scaled
down to 30 %, so the robot may leave the reference to recover:

```math
r_t \mathrel{+}= (0.3-1)\,\mathbf 1[t\le t_d+0.8\,\text{s}]\,\big(0.40\,r^{\mathrm{pose}}+0.05\,r^{\mathrm{vel}}+0.15\,r^{\mathrm{con}}\big)
```

## 15. V130: back-to-walk bonus (12-19)

A dense upright term applies in the recovery window. A one-off bonus is paid if, 1 s after a disturbance, the 0.3 s means are back in
balanced walking. The weights are those of `v130_b`: $k_{\mathrm{back}}$ = 2, $k_{\mathrm{up}}$ = 0.1.

```math
r_t \mathrel{+}= 0.1\,\exp\!\Big(-\Big(\frac{\Delta\theta_{\deg}+\lvert\phi\rvert_{\deg}}{10}\Big)^2\Big)\mathbf 1\big[t\le t_d+0.8\,\text{s}\big]+2\cdot\mathbf 1\Big[\overline{\Delta\theta}\le10^\circ\wedge\overline{\lvert\phi\rvert}\le10^\circ\wedge\overline{\omega_{xy}}\le2.4\wedge\bar v\ge0.6\,v^{*}\Big]_{t=t_d+1\,\text{s}}
```

(Exploration also changed in V130, with log-std +0.4 and entropy 0.001. That is a PPO setting, not a reward term.)

## 16. V131: three strategies against "one wrong step" on soft floors (12-19 → 12-20)

**The world changed.** All three arms train on soft, sinking floors in 60 % of episodes, 40 % after a 02:25 change. A softness
$s\sim U(0,L)$ sets the contact time constant 0.02 → 0.06 s, a sink of 1 → 6 mm and a pile of 0 → 6 mm, and the level $L$ adapts
up to 1. The back-to-walk bonus is off. Each arm adds one strategy:

**Steps: capture point.** In single support, the extrapolated centre of mass $\xi$ should land 1 cm behind to 14 cm ahead of the
stance sole and at least 2 cm inside it laterally:

```math
C^{\mathrm{steps}}_t = 0.3\,\min\!\big(4,\ e_x^2+e_y^2\big),\qquad \xi=p^{\mathrm{com}}_{xy}+\frac{\dot p^{\mathrm{com}}_{xy}}{\omega_0},\quad \omega_0=\sqrt{\frac{9.81}{\max(z_{\mathrm{com}}-z_{\mathrm{pile}},\,0.05)}},\quad e_x=\frac{(-0.01-s_f)_++(s_f-0.14)_+}{0.03},\quad e_y=\frac{(s_l+0.02)_+}{0.03}
```

**Calm: near-fall barrier + near miss.** The fall cost is also raised from 30 to 50:

```math
C^{\mathrm{calm}}_t = 0.4\,\min\!\Big(4,\ \Big(\frac{(\Delta\theta_{\deg}-10)_+}{5}\Big)^2+\Big(\frac{(\lvert\phi\rvert_{\deg}-13)_+}{4}\Big)^2+(\omega_{xy}-3.2)_+^2\Big)+5\cdot\mathbf 1\big[(\Delta\theta_{\deg}>18\vee\lvert\phi\rvert_{\deg}>20)\wedge\text{armed}\big]
```

The near-miss cost re-arms only after 0.5 s back inside 10° / 13°.

**Smooth: gentle commands.** The cost is on servo-target changes $\Delta u$ and joint accelerations $\ddot q$, averaged over the 8
joints. The impact allowance is also lowered from 2.4 to 1.9 BW:

```math
C^{\mathrm{smooth}}_t = 0.04\,\min\!\Big(4,\ \frac{\tfrac18\sum_j\Delta u_j^2}{0.06^2}\Big)+0.02\,\min\!\Big(4,\ \frac{\tfrac18\sum_j\ddot q_j^{\,2}}{75^2}\Big)
```

**The full V131 reward:**

```math
r_t=\rho_t\big(0.40\,r^{\mathrm{pose}}+0.05\,r^{\mathrm{vel}}+0.15\,r^{\mathrm{con}}\big)+0.05\,r^{\mathrm{lean}}+0.05\,r^{\mathrm{head}}+0.30\,r^{\mathrm{spd}}-c^{J}-c^{\mathrm{bal}}+r^{\mathrm{wide}}+r^{\mathrm{lin}}+r^{\mathrm{top}}-c^{\mathrm{st}}-k_{\mathrm{imp}}(I-I_{\mathrm{free}})_+^2-k_{\mathrm{fall}}\mathbf 1[\mathrm{term}]-C^{\mathrm{steps}}-C^{\mathrm{calm}}-C^{\mathrm{smooth}}
```

- $\rho_t$ = 0.3 for 0.8 s after a disturbance, else 1.
- $k_{\mathrm{fall}}$ = 30 (50 for calm). $k_{\mathrm{imp}}$ = 1, with $I_{\mathrm{free}}$ = 2.4 BW (1.9 for smooth).
- Each arm pays only its own strategy cost.
- The episode ends early on tilt > 30°, a servo-target step > 0.24 rad, or a fall or breakage (an impact > 3 BW or an overloaded
  joint). It is truncated at 12 s.
