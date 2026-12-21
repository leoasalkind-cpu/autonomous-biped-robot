# Full model tree (V1 → V131)

Every trained model, each under the checkpoint it was trained from (its first parent). `(+ X)` = also built from X (a frozen part it was composed with, e.g. a stop or turn network, or a second parent). `┄┄ new start` = a model trained from random weights that continued the project after the named model.

Marks (from the run reports): **★** best of its round / promoted / recommended, **◆** ran on the real robot (deployed to the Pi or floor/rug tested), **·** not better than its parent, superseded or abandoned. Dates are 2026.

226 models. Details (folder, checkpoint, outcome, sources) for each: [`lineage.csv`](lineage.csv) / [`lineage.json`](lineage.json).

```text
V1  2026-11-19  · — Juan-style asymmetric actor-critic PPO, 8 joint-position actions from home crouch, multiplicative reward, sta…

┄┄ new start after V1 (trained from random weights, not from its checkpoint) ┄┄
V2  2026-11-19  · — servo target = home + ref_amp*(ref(phase)-home) + 0.25 rad * lowpass(action); stepping reference period 0.51 …
└── V2-SC  2026-11-20  ◆ — v2 policy with speed-command training (details not mirrored)
    └── V2-R5M  2026-11-20  ◆· — robust hardware model: single-bus 50 Hz timing, 65-110 ms servo delay, per-servo stiffness, backlash, frictio…
        └── GoalV1  2026-11-20  · — target reaching 0.25/0.5/1.0 m with open-loop goal controller, true-position progress reward, real floor stop…
            └── GoalV2  2026-11-20  ★◆ — goal env version 2: fitted backward-fall case (CoM -30 mm, kp x0.7), physics level, mixed-distance curriculum…
                ├── GoalV3  2026-11-20  · — velocity sequences + stopping on top of Goal V2, lr 3e-4
                ├── GaitFT  2026-11-21  · — slower, longer steps (up to 20 % slower, 15 % longer stride), Goal V2 reward unchanged
                ├── GoalSU  2026-11-21  · — stable-first-steps startup terms, 40 % short startup episodes, 20 % Goal V2 rehearsal
                ├── GoalV3.1  2026-11-21  · — bounded speed-control/stop terms introduced by level, conservative PPO (lr 3e-5, clip 0.1, KL 0.01), protecte…
                ├── GoalV4  2026-11-21  · — posture / foot-placement terms, stride x1.15; adaptive 30-60M budget; PPO-health monitor (reused later)
                ├── JI  2026-11-21  · — Juan-derived reference (9 mm crouch), Goal V2 reward; mass 1.69-2.15 kg (v1) or measured 1.66-1.76 kg
                │   └── Juan500K  2026-11-21  · — Juan reference + measured mass long run (up to 50M allowed); 500k checkpoint used
                │       ├── SS10M  2026-11-21  · — 3-stage 10M fine-tune: startup+CoM robustness, controlled acceleration (V3.1 terms), efficient walking; gated…
                │       ├── V03  2026-11-22  · — correlated stiff/slow actuator randomization, CoM -35..+25 mm, pitch kicks, SU terms; att_* arms +3 attitude …  (+ GoalV2)
                │       └── V04-B  2026-11-22  · — same V04 objective on the Juan reference (9 mm crouch)
                └── V04-A  2026-11-22  ★ — per-touchdown hard-landing / transfer / descent costs, bounded pitch + slip terms, V03 correlated actuator ra…
                    ├── V05-B  2026-11-22  · — gated speed curriculum to 0.08 m/s
                    └── V05-A  2026-11-22  ★ — per-episode walking target up to 0.065 m/s with 5 s ramps, progress normalised by target, SS10M pace terms
                        └── V06-A  2026-11-22  · — composite: frozen V05-A + startup correction active 0-2.5 s
                            └── V06-A2  2026-11-22  ★◆ — gain K 1.0, early-motion / weight-transfer objective  (+ V05-A)
                                ├── V06-B2  2026-11-22  · — trainable cruise residual gated by 1-w(t), speed stages 0.065 -> 0.070 -> 0.075
                                │   ├── V06-B3-A  2026-11-23  ★ — continued cruising residual at 0.070 m/s
                                │   │   ├── V06-C  2026-11-23  · — mastery-gated speed ladder 0.070 -> 0.090 with in-episode speed transitions
                                │   │   ├── SAS-V1  2026-11-27  · — scripted brake + amplitude fade + stand PD controller (Pi-portable NumPy); PPO pilot trains a stand residual …
                                │   │   ├── TIP-A1  2026-11-27  ★ — learned turn residual for pivot-on-planted-feet turning (scripted baseline failed 15/45/90 deg)
                                │   │   │   ├── TC-A2  2026-11-28  · — phase-2 pivot controller (fade 0.6 s, blend 0.4 s)
                                │   │   │   └── T90-P90  2026-11-28  · — 90 deg pivot with pace guard
                                │   │   ├── TC-B1  2026-11-27  · — walk a 20 cm arc by rotating the heading target
                                │   │   │   └── TC-B2  2026-11-28  · — phase-2 stop handling (inplace 0.3 s, fade after brake)
                                │   │   ├── TC-C1  2026-11-27  · — walk a 30 cm arc
                                │   │   │   └── TC-C2  2026-11-28  ★ — phase-2 stop handling
                                │   │   │       └── T90-C90  2026-11-28  · — 90 deg arc with brake on heading
                                │   │   │           └── T91-C91  2026-11-28  · — new C91 reward (progress, hold bonus, unsafe -200) on the unchanged C90 controller
                                │   │   └── V7  2026-11-29  · — only change: mass model 1.755-1.855 kg (measured 1,806 g with covers, LiDAR, camera)
                                │   └── V06-B3-C  2026-11-23  · — B2 150K + failure-prioritised actuator randomisation
                                ├── V06-B3-B  2026-11-23  · — fresh cruising residual from V06-A2
                                ├── V8-A  2026-11-30  · — floor friction fixed mu 0.40; 1.806 kg; 60 % Pi floor-launcher episodes (0.025 m/s + simulated return to crou…
                                ├── V8-B  2026-11-30  · — floor friction fixed mu 0.60; 1.806 kg; 60 % Pi floor-launcher episodes (0.025 m/s + simulated return to crou…
                                └── V8-C  2026-11-30  ◆ — floor friction bands 0.40-0.50 / 0.50-0.725 / 0.725-1.2; 1.806 kg; 60 % Pi floor-launcher episodes (0.025 m/s…
                                    ├── V9-A  2026-12-01  · — new reward (steps 35 % / progress 30 % / grip 15 % / straight 15 % / startup 5 %), control: full credit at 3 …
                                    ├── V9-B  2026-12-01  ◆ — new reward (steps 35 % / progress 30 % / grip 15 % / straight 15 % / startup 5 %), doubled step targets 6 mm …
                                    │   ├── V11-V9B-A25  2026-12-02  · — V11 tree stage: clearance target 25 mm (3M steps, fresh Adam)
                                    │   │   ├── V11-V9B-B1  2026-12-02  · — V11 tree stage: straightness (3M steps, fresh Adam)
                                    │   │   │   └── V11-V9B-C1  2026-12-02  ★ — V11 tree stage: width after straightness (3M steps, fresh Adam)
                                    │   │   │       ├── V12-AC  2026-12-02  · — alignment + clearance curriculum; 14M steps
                                    │   │   │       ├── V12-AL  2026-12-02  ★ — stronger leg alignment (25 mm clearance unchanged); 14M steps
                                    │   │   │       │   ├── V13-AL_clearance  2026-12-03  · — objective: clearance; 4M steps
                                    │   │   │       │   ├── V13-AL_speed  2026-12-03  · — objective: speed; 4M steps
                                    │   │   │       │   ├── V13-AL_step_length  2026-12-03  · — objective: step length; 4M steps
                                    │   │   │       │   ├── V13-AL_straight  2026-12-03  · — objective: straight; 4M steps
                                    │   │   │       │   └── V13-AL_width  2026-12-03  · — objective: width; 4M steps
                                    │   │   │       └── V12-CL  2026-12-02  ★ — clearance curriculum 20 -> 25 -> 35 -> 50 mm (only 20 mm trained; ceiling 32.6 mm); 14M steps
                                    │   │   │           ├── V13-CL_clearance  2026-12-03  ★◆ — objective: toe clearance; 4M steps
                                    │   │   │           │   ├── V14-B  2026-12-04  ★◆ — clearance curriculum 30..75 mm + balance terms; 30M steps (70/75 mm infeasible)
                                    │   │   │           │   │   ├── V15-v14_clearance  2026-12-04  ★◆ — Stop_and_Stand(): v1 brake / amplitude fade / stand PD + learned parent residual with 5 zero-init stop inputs…  (+ SAS-V1)
                                    │   │   │           │   │   ├── V16-B_3cm  2026-12-04  · — reward toward 3 cm mean ankle lift (infeasible above ~3.5 cm)
                                    │   │   │           │   │   ├── V16-B_4cm  2026-12-04  ◆· — reward toward 4 cm mean ankle lift (infeasible above ~3.5 cm)
                                    │   │   │           │   │   ├── V16-B_5cm  2026-12-04  · — reward toward 5 cm mean ankle lift (infeasible above ~3.5 cm)
                                    │   │   │           │   │   ├── V17-L  2026-12-05  · — L_orig = V16 B setup; L_relax = shaping costs x0.25; L_wide = +-0.25 rad extra authority; L_explore = L_relax…
                                    │   │   │           │   │   ├── V18-Lref13  2026-12-05  ◆· — V16 B setup with stepping-reference lift 8.57 -> 13 mm (needs Pi ref_override)
                                    │   │   │           │   │   └── V18-Lref16r  2026-12-05  · — reference lift 16 mm ramped in 3-5 s after startup
                                    │   │   │           │   ├── V15-v13_clearance  2026-12-04  · — Stop_and_Stand(): v1 brake / amplitude fade / stand PD + learned parent residual with 5 zero-init stop inputs…  (+ SAS-V1)
                                    │   │   │           │   ├── V19-walk  2026-12-06  · — V16 trainer, per-foot mean ankle-lift target 13.1/12.9 mm
                                    │   │   │           │   │   ├── V19-sess-w6000k  2026-12-06  ◆ — same recipe as v19_sess_v3late with the walk policy replaced by C_L125 6000k  (+ V17-Sres, TurnV3)
                                    │   │   │           │   │   │   ├── V19.2  2026-12-09  · — cross-track / heading / final-offset straightness shaping, w_sym 0
                                    │   │   │           │   │   │   ├── V19.2-sym  2026-12-09  · — cross-track / heading / final-offset straightness shaping, stance-share symmetry 0.05
                                    │   │   │           │   │   │   │   └── V19.4  2026-12-09  · — same campaign shaping with stronger early (first-second) tilt margin
                                    │   │   │           │   │   │   ├── SS-x3  2026-12-09  · — cycle-averaged signed offset-from-line penalty w_drift 0 / 0.25 / 1.0 per cm per cycle; speed ladder; 1.839 k…
                                    │   │   │           │   │   │   ├── Surf-high  2026-12-09  · — surface/contact randomisation (high) at 1.839 kg, 2 h
                                    │   │   │           │   │   │   ├── Surf-medium  2026-12-09  · — surface/contact randomisation (medium) at 1.839 kg, 2 h
                                    │   │   │           │   │   │   ├── Surf-rug  2026-12-09  · — surface/contact randomisation (rug) at 1.839 kg, 2 h
                                    │   │   │           │   │   │   ├── V60.7  2026-12-12  · — V60 pitch band 6-13 + stability terms on the V19 session walk
                                    │   │   │           │   │   │   ├── V60.8  2026-12-12  · — V60 pitch band 8-13 + stability terms on the V19 session walk
                                    │   │   │           │   │   │   └── V60.9  2026-12-12  · — V60 pitch band 10-13 + stability terms on the V19 session walk
                                    │   │   │           │   │   └── V19-walk-pilot  2026-12-06  · — lift credit x2
                                    │   │   │           │   ├── V19-sess-v3late  2026-12-06  ★◆ — frozen recombination (no new weights)  (+ V17-Sres, TurnV3)
                                    │   │   │           │   ├── V19-sess-t17p50  2026-12-06  ★◆ — live s/w/l/r session controller (Pi), existing pieces only  (+ V17-Sres, V17-T, V18-stop-turn)
                                    │   │   │           │   │   └── V20  2026-12-06  · — frozen target blends B1/B2, then a learned 3-dim symmetric sagittal correction (+-0.05 rad, 0-2.5 s), 1.04M s…
                                    │   │   │           │   ├── V21  2026-12-07  · — reference curriculum to 40 mm lift, stride gain 2.5, 0.06 m/s; stop barriers relaxed (35 deg tilt etc.)
                                    │   │   │           │   │   ├── V22-run1  2026-12-07  · — Pi-feasible retimed pattern R1 (1.15 s period) under Pi limits
                                    │   │   │           │   │   ├── V22  2026-12-08  · — every V22 stop pays the stack terminal charge; curriculum c 0 -> 1 (timing R0 -> R1 and stop thresholds toget…
                                    │   │   │           │   │   │   └── V23-A  2026-12-08  · — Pi-feasible high-step pattern: lift 38 mm, period 1.08 s, start level 0.5; stopped at 10M (compute moved to C)
                                    │   │   │           │   │   ├── V23-B  2026-12-08  · — Pi-feasible high-step pattern: lift 31 mm, period 0.92 s; stopped at 10M
                                    │   │   │           │   │   └── V23-C  2026-12-08  · — Pi-feasible high-step pattern: lift 28 mm, period 0.84 s, 0.02 m/s, balance/straightness x2; 23.9M steps, lev…
                                    │   │   │           │   ├── V50-10  2026-12-12  ★ — fixed friction level 10 (mu = 0.45 + 0.205 x level), gait lock (KL anchor + gait bands), hard 13 deg tilt sto…
                                    │   │   │           │   ├── V50-4  2026-12-12  · — fixed friction level 4 (mu = 0.45 + 0.205 x level), gait lock (KL anchor + gait bands), hard 13 deg tilt stop…
                                    │   │   │           │   ├── V50-6  2026-12-12  ★ — fixed friction level 6 (mu = 0.45 + 0.205 x level), gait lock (KL anchor + gait bands), hard 13 deg tilt stop…
                                    │   │   │           │   │   ├── V51-1in10  2026-12-12 — weaker gait lock (1in10 of V50 strength, fixed beta), friction 4/6/8/10 drawn per walk
                                    │   │   │           │   │   │   └── V52-1in10  2026-12-12 — V51 arm + V41.2 straightness penalty (footprint line, distances, direction, auto-tuned wd 0.5 -> 5) + weak hi…
                                    │   │   │           │   │   ├── V51-1in100  2026-12-12 — weaker gait lock (1in100 of V50 strength, fixed beta), friction 4/6/8/10 drawn per walk
                                    │   │   │           │   │   │   └── V52-1in100  2026-12-12 — V51 arm + V41.2 straightness penalty (footprint line, distances, direction, auto-tuned wd 0.5 -> 5) + weak hi…
                                    │   │   │           │   │   ├── V51-1in30  2026-12-12 — weaker gait lock (1in30 of V50 strength, fixed beta), friction 4/6/8/10 drawn per walk
                                    │   │   │           │   │   │   └── V52-1in30  2026-12-12 — V51 arm + V41.2 straightness penalty (footprint line, distances, direction, auto-tuned wd 0.5 -> 5) + weak hi…
                                    │   │   │           │   │   └── V51-off  2026-12-12 — weaker gait lock (off of V50 strength, fixed beta), friction 4/6/8/10 drawn per walk
                                    │   │   │           │   │       └── V52-off  2026-12-12  ★ — V51 arm + V41.2 straightness penalty (footprint line, distances, direction, auto-tuned wd 0.5 -> 5) + weak hi…
                                    │   │   │           │   │           ├── V53-one  2026-12-12  ★ — same rewards as V52, trained on the measured one-controller servo bus
                                    │   │   │           │   │           └── V53-two  2026-12-12  · — same rewards, trained on the simulated two-controller bus
                                    │   │   │           │   └── V50-8  2026-12-12  · — fixed friction level 8 (mu = 0.45 + 0.205 x level), gait lock (KL anchor + gait bands), hard 13 deg tilt stop…
                                    │   │   │           │       ├── V60.2  2026-12-12  ★◆ — pitch band 8-13 deg (cubic cost per gait cycle) + longitudinal-stability terms, 50 % rug / 50 % friction 4-10
                                    │   │   │           │       │   ├── V62.1  2026-12-12  ★◆ — exact pitch target 13 deg (symmetric e^2 + e^4 penalty), Pi floor tilt rule instead of the 13 deg stop
                                    │   │   │           │       │   ├── V62.2  2026-12-12  · — exact pitch target 14 deg
                                    │   │   │           │       │   ├── V63.1  2026-12-13  ★ — calibrated robot-equivalent pitch target 10 + foot-clearance preservation, measured servo bus A
                                    │   │   │           │       │   ├── V63.2  2026-12-13  · — target 11 deg
                                    │   │   │           │       │   ├── V66.1  2026-12-13  ★ — V63 recipe + pitch band 8-12 deg (band_k 2)
                                    │   │   │           │       │   ├── V66.2  2026-12-13  · — band_k 8
                                    │   │   │           │       │   ├── V100  2026-12-13  ◆ — "remove the constraints": speed (rising target) + do not fall; anchor 0, lr 1e-4, log_std +0.4; margin cost f…
                                    │   │   │           │       │   │   ├── V101  2026-12-14  ◆ — speed floor at V100 speed, launch pay ramp, margin K_M 20, heading cost; backward-lean guard from w1
                                    │   │   │           │       │   │   │   ├── V102  2026-12-14  ★ — runner pitch band, sim IMU target 8.7 (= 11.5 real minus the runner gap)
                                    │   │   │           │       │   │   │   │   ├── V104  2026-12-15 — exact-angle PX cost, sim target 8.0
                                    │   │   │           │       │   │   │   │   └── V107  2026-12-15  ◆ — same imitation reward, no wire
                                    │   │   │           │       │   │   │   │       ├── V108  2026-12-15  · — 2 h alone for speed: W_V 1.5, K_T 2, JUMP_STOP, v_tgt 1.06x every 20 min (goal 25 cm/s real)
                                    │   │   │           │       │   │   │   │       ├── V109R  2026-12-15  ★ — alternating-flight running reward + handover term + same guards
                                    │   │   │           │       │   │   │   │       │   ├── V111  2026-12-16  · — massive squared footprint-line penalty (feet on their start lines) + heading cost
                                    │   │   │           │       │   │   │   │       │   ├── V112  2026-12-16  · — looser constraints + running-like reward + walk command 0.05
                                    │   │   │           │       │   │   │   │       │   └── V113  2026-12-16  ★ — both (footprint line + loose/running, command ramp to 0.045)
                                    │   │   │           │       │   │   │   │       │       ├── V121  2026-12-17  · — IM_REF imitation of expert B on its own clock, on the V113 Pi stack
                                    │   │   │           │       │   │   │   │       │       └── V123  2026-12-17  · — IM_REF imitation of A7 on the V113 stack (+-7 deg authority)
                                    │   │   │           │       │   │   │   │       ├── V109S  2026-12-15  · — stride reward (foot advance per swing 0.09 -> 0.14 m) + back-lean guard, launch-lunge cost, backward pushes
                                    │   │   │           │       │   │   │   │       ├── V110R  2026-12-15  · — running reward
                                    │   │   │           │       │   │   │   │       └── V110S  2026-12-15  · — stride reward
                                    │   │   │           │       │   │   │   └── V106  2026-12-15 — imitate the held V101 w1 rug walk (26 phase bins of joints/commands/IMU pitch 11.7) + 2 N wire fading 0.25 N …
                                    │   │   │           │       │   │   └── V103  2026-12-14 — sim IMU target 7.0, back-fall guard
                                    │   │   │           │       │   │       └── V105  2026-12-15  · — exact-angle PX cost, sim target 6.8
                                    │   │   │           │       │   └── V80  2026-12-13  ★◆ — pitch exactly 10 deg (zero loss at 10), lift floor, speed target +20 % per 3 h, KL anchor 0.01, lr 3e-5
                                    │   │   │           │       │       └── V81  2026-12-14  ◆ — KL anchor 0.002 -> 0.0005 (to V80 final), speed target 1.25x, JUMP_STOP after w2
                                    │   │   │           │       │           ├── V82A  2026-12-14  ★ — no backward lean (LO_X 2), +10 % speed, JUMP_STOP, anchor 0.0002, sim IMU pitch target 12.5
                                    │   │   │           │       │           │   └── V83a  2026-12-15  · — exact-angle PX cost, target 14.6 sim (ramped)
                                    │   │   │           │       │           └── V82B  2026-12-14 — as V82a with higher lean target
                                    │   │   │           │       │               └── V83b  2026-12-15 — exact-angle PX cost, target 14.6 sim (gated)
                                    │   │   │           │       └── V60.3  2026-12-12  · — pitch band 10-13 deg
                                    │   │   │           ├── V13-CL_speed  2026-12-03  · — objective: speed vs command; 4M steps
                                    │   │   │           ├── V13-CL_step_length  2026-12-03  · — objective: step length; 4M steps
                                    │   │   │           ├── V13-CL_straight  2026-12-03  ★◆ — objective: walk along the start line / heading; 4M steps
                                    │   │   │           │   ├── V14-A  2026-12-04  ★◆ — balance primary (pitch terms, balance-stop penalty, pitch kicks), 1.76 kg, 15 s Pi profile; 30M steps
                                    │   │   │           │   │   ├── V15-v14_straight  2026-12-04  · — Stop_and_Stand(): v1 brake / amplitude fade / stand PD + learned parent residual with 5 zero-init stop inputs…  (+ SAS-V1)
                                    │   │   │           │   │   ├── V16-A_4cm  2026-12-04  ◆ — reward toward 4 cm mean ankle lift (infeasible above ~3.5 cm)
                                    │   │   │           │   │   └── V16-A_5cm  2026-12-04  · — reward toward 5 cm mean ankle lift (infeasible above ~3.5 cm)
                                    │   │   │           │   ├── V15-v13_straight  2026-12-04 — Stop_and_Stand(): v1 brake / amplitude fade / stand PD + learned parent residual with 5 zero-init stop inputs…  (+ SAS-V1)
                                    │   │   │           │   │   ├── V17-S  2026-12-05  · — hybrid stop: V15 braking + handoff (both feet >= 0.25 BW for 0.1 s) to the v1 stand controller; untrained hyb…  (+ SAS-V1)
                                    │   │   │           │   │   └── V17-Sres  2026-12-05  ★◆ — hybrid stop with post-handoff learned residual 0.15  (+ SAS-V1)
                                    │   │   │           │   │       ├── V18-stop-turn  2026-12-05 — stop: fixed 0.8 s handoff delay (Pi has no load sensing); turn: K3 = PI heading correction + switch to S_hybr…  (+ V17-T)
                                    │   │   │           │   │       ├── V67.1a  2026-12-13  · — stop/stand fine-tune, hold authority k_post 0.15, strong pitch map
                                    │   │   │           │   │       ├── V67.1b  2026-12-13  · — stop fine-tune with hold authority k_post 0.6 (bundle controller.json)
                                    │   │   │           │   │       │   └── V67.3S  2026-12-13  · — combined transitions, stop side
                                    │   │   │           │   │       ├── V67.1c  2026-12-13  · — k_post 0.15, moderate shaping
                                    │   │   │           │   │       └── V65-S818  2026-12-13 — stop network adapted to V63.1 walking (prefix walker V63.1 g0_5200k), rug-heavy
                                    │   │   │           │   ├── V17-T  2026-12-05  ★ — one signed turn policy, 9 extra zero-init inputs, heading reference <= 15 deg/s lead-limited to 10 deg; V15 s…
                                    │   │   │           │   │   └── TurnV3  2026-12-05 — Pi plan-anchored heading watchdog; frozen P50 (half-speed) profile selected on DEV, then 3 h child training a…  (+ V17-Sres, V18-stop-turn)
                                    │   │   │           │   │       ├── TurnV4  2026-12-06  · — continuous multi-segment presentation env with soft restart, LATE profile, 0.015 m/s arc
                                    │   │   │           │   │       │   └── TurnV4-Pslip  2026-12-06  · — one variable: hold sole-slide weight 0.8 -> 1.6
                                    │   │   │           │   │       ├── V61.1  2026-12-12  · — left 90 deg turns with pitch minimum 6 deg (max 13), yaw-overshoot + foot-drag costs, 50 % rug
                                    │   │   │           │   │       ├── V61.2  2026-12-12  · — left 90 deg turns with pitch minimum 8 deg (max 13), yaw-overshoot + foot-drag costs, 50 % rug
                                    │   │   │           │   │       ├── V61.3  2026-12-12  ◆· — left 90 deg turns with pitch minimum 10 deg (max 13), yaw-overshoot + foot-drag costs, 50 % rug
                                    │   │   │           │   │       └── V65-c1R584  2026-12-13 — right turns only + plan tracking x3, LATE_SLOW profile, 60 % rug
                                    │   │   │           │   │           └── V65-R365  2026-12-13 — continue right-turn recipe
                                    │   │   │           │   │               └── V65-J241  2026-12-13 — both directions alternating, lr 3e-5
                                    │   │   │           │   │                   └── V65-L1490  2026-12-13  ★◆ — left only, 30 s LATE_SLOW4 profile, no extra shaping
                                    │   │   │           │   │                       ├── V65-R700  2026-12-13 — right only from L1490k, shaping off
                                    │   │   │           │   │                       │   └── V65-J1728  2026-12-13 — both directions, 36 s profile, backward-pitch floor only
                                    │   │   │           │   │                       │       └── V65-J293  2026-12-13  ★ — continue both directions, backward floor
                                    │   │   │           │   │                       ├── V65-R1454  2026-12-13  ★ — right only, 30 s, RUG ONLY
                                    │   │   │           │   │                       ├── V67.2a  2026-12-13  · — turn initiation (L/R alternating), strong pitch shaping
                                    │   │   │           │   │                       │   └── V67.3T  2026-12-13  · — combined transitions, turn side
                                    │   │   │           │   │                       ├── V67.2b  2026-12-13  · — turn initiation, moderate shaping
                                    │   │   │           │   │                       └── V67.2c  2026-12-13  · — strong shaping + 80 % pushes
                                    │   │   │           │   ├── V13.2  2026-12-09  ★ — cubic pitch cost above 13 deg on sim pitch + 3.2 deg offset (shaping only); 8M steps
                                    │   │   │           │   │   └── V13.3  2026-12-09  ★ — train at 1.839 kg with jittered converter, stress (IMU roll/pitch, bus delay) p 0.5, heading / Pi-rule margin…
                                    │   │   │           │   ├── V13-line-pow2/accum  2026-12-09  · — torso distance-from-start-line penalty (power 2 / accumulating), 15 s walks
                                    │   │   │           │   ├── V13-line30-slope(x2)  2026-12-09  · — path-slope cost (+ distance for _pos), 30 s walks
                                    │   │   │           │   ├── V13-line30p-slope  2026-12-09  ◆ — 30 s walks, path-slope cost + pitch cost above 12 deg (est)
                                    │   │   │           │   │   ├── V13-dir(x2)  2026-12-09  · — 'dir' mode: cubic cost on fitted travel angle over last 4 strides, auto-tuned weight; heading reward loosened  (+ V13-line30p-slope_pos)
                                    │   │   │           │   │   ├── V13-foot-rand  2026-12-10 — 'foot' mode: footprint-line cost per touchdown (cubic, auto-tuned) + pitch cost; hardware: L/R hip-roll kp ra…
                                    │   │   │           │   │   │   └── V31  2026-12-10  ★ — same footprint recipe, randomised L/R hip-roll hardware
                                    │   │   │           │   │   │       ├── F1.1_15  2026-12-10  · — speed curriculum +5 cm/s over v31 (command ramp, speed reward), straightness + <13 deg kept
                                    │   │   │           │   │   │       │   └── F1.2_20  2026-12-10  · — speed curriculum +10 cm/s over v31 (command ramp, speed reward), straightness + <13 deg kept
                                    │   │   │           │   │   │       │       └── F1.3_25  2026-12-10  · — speed curriculum +15 cm/s over v31 (command ramp, speed reward), straightness + <13 deg kept
                                    │   │   │           │   │   │       ├── V31.2  2026-12-10  · — stronger footprint penalty (w0 0.5, cap 5) + distance term pos_w 0.1
                                    │   │   │           │   │   │       ├── V32  2026-12-10 — v31.2 recipe (stronger straight-stepping penalty + distance from green line), target drift <= 1 cm/m
                                    │   │   │           │   │   │       │   └── V32.2  2026-12-10  · — V32 + foot/torso forward-vector parallel to the line + move-away cost / move-back pay (fixed weights)
                                    │   │   │           │   │   │       ├── V33  2026-12-10  · — V32 recipe + per-foot start-line cost (recipe inherited from V32, weights start from V31)
                                    │   │   │           │   │   │       └── V34  2026-12-10 — V33 recipe + hip-roll-at-touchdown-vs-home cost (fresh start from V31, NOT a fork of V33)
                                    │   │   │           │   │   │           └── V35  2026-12-10  · — V34 + foot/torso direction + distance terms at fixed weights
                                    │   │   │           │   │   │               └── V36  2026-12-10 — V35 with the vector terms scaled by the tuned weight wd
                                    │   │   │           │   │   │                   ├── V37  2026-12-10  · — distance cost biting from 2 cm (3d + 0.2 d^2) for feet and torso
                                    │   │   │           │   │   │                   │   └── V38  2026-12-10 — V37 + stronger torso/feet direction costs (6|h| + 1.5 h^2, 1.35 psi^2)
                                    │   │   │           │   │   │                   └── V39  2026-12-11  · — V36 + stop charge for remaining ticks + launch tilt/gyro/heading costs
                                    │   │   │           │   │   │                       └── V40  2026-12-11  ★◆ — V39 + twist (yaw-rate) cost + stop-charge cap 5000
                                    │   │   │           │   │   │                           ├── V41.1  2026-12-11  · — feet 0.6 d^2 / torso 0.3 d^2 x wd (stronger quadratic distance)
                                    │   │   │           │   │   │                           ├── V41.2  2026-12-11  ★◆ — distance cost from the first cm (feet 1.5d + 0.2 d^2, torso 1.5d + 0.1 d^2)
                                    │   │   │           │   │   │                           │   ├── V41.4  2026-12-11  · — fixed tilt cost 10e + 20e^2 above 12 deg est pitch
                                    │   │   │           │   │   │                           │   ├── V60.5  2026-12-12  · — pitch band 8-13 deg on the V41.2 line walker (scale x130)
                                    │   │   │           │   │   │                           │   └── V60.6  2026-12-12  · — pitch band 10-13 deg on the V41.2 line walker (scale x130)
                                    │   │   │           │   │   │                           └── V41.3  2026-12-11  · — both: 3d + 0.6 d^2 / 3d + 0.3 d^2
                                    │   │   │           │   │   └── V13-foot-rweak  2026-12-10 — 'foot' mode: footprint-line cost per touchdown (cubic, auto-tuned) + pitch cost; hardware: weak right hip rol…
                                    │   │   │           │   │       └── V31-rweak  2026-12-10  · — fixed footprint cost (cubic to 10 deg then linear), weak-right hw
                                    │   │   │           │   └── V13-line30p-slope_pos  2026-12-09  ★ — as line30p_slope + pow2 distance-from-line term
                                    │   │   │           └── V13-CL_width  2026-12-03  ★◆ — objective: leg alignment from the front; 4M steps
                                    │   │   │               └── V15-v13_width  2026-12-04  · — Stop_and_Stand(): v1 brake / amplitude fade / stand PD + learned parent residual with 5 zero-init stop inputs…  (+ SAS-V1)
                                    │   │   └── V11-V9B-B2  2026-12-02  · — V11 tree stage: stance width (3M steps, fresh Adam)
                                    │   │       └── V11-V9B-C2  2026-12-02 — V11 tree stage: straightness after width (3M steps, fresh Adam)
                                    │   └── V11-V9B-A50  2026-12-02  · — V11 tree stage: clearance target 50 mm (3M steps, fresh Adam)
                                    ├── V9-C  2026-12-01  · — new reward (steps 35 % / progress 30 % / grip 15 % / straight 15 % / startup 5 %), B + swing-path (figure-eig…
                                    ├── V9-D  2026-12-01  · — new reward (steps 35 % / progress 30 % / grip 15 % / straight 15 % / startup 5 %), B + startup share 15 %
                                    │   ├── V10-A  2026-12-01 — forward gap / hip-relative landing / straightness block; friction as V9
                                    │   └── V10-B  2026-12-01 — as V10-A with expanded friction
                                    │       └── V11-V10B  2026-12-02  · — same tree as the V9B run; shared A = A25@2000k; C1 <- B1 3000k, C2 <- shared A (B2 had no eligible gain)
                                    └── V9-E  2026-12-01  · — new reward (steps 35 % / progress 30 % / grip 15 % / straight 15 % / startup 5 %), B + C path factor + D star…

┄┄ new start after V113 (trained from random weights, not from its checkpoint) ┄┄
V120  2026-12-17  · — new policy (asymmetric mirror-symmetric actor-critic) on imit120.RunImitEnv; reward pose/contact/speed imitat…

┄┄ new start after V120 (trained from random weights, not from its checkpoint) ┄┄
V122  2026-12-17  ◆ — scratch student on teacher A7, knee 85 deg (sim), gyro-stop curriculum 6 -> 3 rad/s (reached only 4.0)
└── V124  2026-12-17 — fine-tune from standing with a 7-teacher speed family at <= 4.3 rad/s (real servo speed), balance, real servo…
    └── V124b  2026-12-17 — resume + no-saturation heading, lateral-velocity and offset terms, weak right hip roll p 0.5, gentler ramp ac…
        └── V124c  2026-12-17 — self-paced speed (speed_gov LegSpeed + Governor, 25 % timed fallback), top curriculum to 0.53
            ├── V125-run60  2026-12-17 — top 0.60, k_speed_top, flight reward (k_flight up to 1.0)
            └── V125-stable  2026-12-17  ★ — top 0.53 fixed, fall cost k_fall 30, impact cost above 2.4 bw, weak hip p 0.65; gov lead 0.03 / p_ramp 0.9 af…
                ├── V126-fric1  2026-12-18 — fixed sliding friction mu 1.0 (condim 4 + torsion), cfg of the pick at 34000k
                │   └── V127a  2026-12-18  ★ — random disturbances (push / trip / slip / sag) with adaptive level + recovery freedom, friction band 0.9-1.8
                │       ├── V130a  2026-12-19 — V127 world + exploration: log_std +0.4, entropy 0.001, cap -1.8
                │       └── V130b  2026-12-19  ★ — as V130a + back-to-walk bonus k_back 2 + dense upright term k_up_rec 0.1
                │           ├── V131-calm  2026-12-19  ★ — shared soft-floor world (rug_p 0.6 -> 0.4 at 02:25, adaptive rug level, mu 0.9-2.2 -> 2.0) + near-fall barrie…
                │           ├── V131-smooth  2026-12-19  ★ — shared soft-floor world (rug_p 0.6 -> 0.4 at 02:25, adaptive rug level, mu 0.9-2.2 -> 2.0) + gentle commands:…
                │           └── V131-steps  2026-12-19  ★ — shared soft-floor world (rug_p 0.6 -> 0.4 at 02:25, adaptive rug level, mu 0.9-2.2 -> 2.0) + capture-point re…
                ├── V126-fric1p5  2026-12-18 — fixed sliding friction mu 1.5 (condim 4 + torsion), cfg of the pick at 34000k
                ├── V126-fric2  2026-12-18 — fixed sliding friction mu 2.0 (condim 4 + torsion), cfg of the pick at 34000k
                │   └── V127b  2026-12-18  · — same disturbances, friction band 1.3-2.2 (k_tilt 5 tried 01:35-04:40, reverted)
                └── V126-fric2p5  2026-12-18 — fixed sliding friction mu 2.5 (condim 4 + torsion), cfg of the pick at 34000k
```
