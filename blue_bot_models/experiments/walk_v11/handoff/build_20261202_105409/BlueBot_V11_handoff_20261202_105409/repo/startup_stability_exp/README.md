# Startup stability experiment (optional, isolated) — 2026-11-21

**Status: analysis complete; environment variants implemented and smoke-tested; NOT trained.**

Isolation:
- Everything is in this folder, and it writes only to `results/`.
- The live 50M run (`runs_v2/juan_50m_measured`) never imports anything here.
- No file in `blue_bot_rl/`, `juan_imitation/`, `deploy/`, the checkpoints, the calibration or the Pi was changed.

All simulations ran single-process or on 2 workers at low priority, a few seconds of CPU each.

## 1. Diagnosis of the 22:14:32 floor trial (`pi_floor_logs/ppo_floor_20261121_221432.json`)

Figure: `results/startup_pitch_real_vs_sim.png`

| # | Question | Finding | Evidence | Status |
|---|---|---|---|---|
| 1 | Excessive pitch / weight transfer at startup? | **Yes, sagittal.** Pitch rose +13.0° by 0.90 s (peak rate 61°/s), then swung back to −5.5° by 2.0 s. Roll stayed ≤ 3.4°, so lateral weight transfer was not the problem. | IMU gravity, cross-checked by integrating the gyro: +13.4° vs +13.0° at 0.9 s | **Measured** |
| 1b | Where the pitch came from | **The policy, not the reference.** In simulation, the reference alone (zero residual) drifts slowly *backward*: −2.5° nominal, CoM 10–22 mm behind the sole centre. Goal V2 adds a **forward lunge**: knees about 6° straighter and ankles about 4° toe-down than the reference, giving +8° at 0.42 s nominal. **The robot applied the same correction**: mean offsets over 0.1–0.9 s were knee −5.9/−5.5°, ankle +4.4/+3.4° on the robot vs −5.4/−6.2° and +4.1/+3.1° in simulation; per-joint correlation 0.57–0.94. | `trace_startup.py`, `--zero-action`, residual comparison | **Measured** (robot) + simulated |
| 1c | Is the lunge feedback or pre-emptive? | **Pre-emptive.** The early correction is almost the same for CoM −30 to +25 mm, and even grows slightly as the CoM moves forward. With CoM +25 mm, simulated Goal V2 **falls forward** (+13.4° at 0.46 s), while the reference alone stays up (+2.6°). | `results/com_sweep.json` | Simulated |
| 1d | Why the policy learned that | Goal V2 trained with a **backward-biased CoM** (−35 to +10 mm) and a fitted backward-fall case (CoM −30 mm, 10–25% of episodes). A pre-emptive forward throw is the right answer for a backward CoM and the wrong one for a nominal or forward one. Across 40 randomized seeds, the CoM offset is the strongest driver of the forward peak (rank correlation +0.60). | training config; `sensitivity_scan.py` | Config fact + simulated |
| 2 | First swing placement too late / too small? | At startup the stride scales with the commanded speed (≤ 0.02 m/s in the first 2 s), so the reference stride is only about 3 mm. Steps cannot arrest a pitch excursion by landing further ahead. Simulated first touchdowns land 3–10 mm ahead. **The robot has no foot sensors or side video for this trial**, so real placement is unmeasured. | reference parameters; `startup_ab.py` | Reference: fact. Robot: **unmeasured** |
| 3 | Does the simulation reproduce the 70–100 ms delay? | **Yes.** Goal V2 trained with 30–70 ms bus dead time (65–110 ms effective), and the robot measured 70–100 ms. In simulation the dead time barely affects the startup pitch (rank correlation +0.10 forward peak, +0.28 range). Servo stiffness drives the rocking range (+0.57). | `env_robust.py` defaults; log `servo_delay_estimate`; scan | **Measured** match; delay ruled out as main cause |
| 3b | Is the simulated *response* the same? | **No.** Same policy commands, but the robot's pitch rises about 2× slower (peak at 0.9 s vs 0.42–0.6 s) and its backward swing is larger (18.6° range vs 13.3° maximum in 40 randomized seeds). | figure | Measured difference; cause **hypothesis** (pitch inertia with covers, servo compliance under load, foot or sole compliance) |
| 4 | CoM, foot contact, friction | **Foot contact: measured.** The leg's summed pitch joint angles (hip + knee + ankle) stay within ±6°, while the IMU shows +13°, so the stance foot itself rotated on the floor (rolling onto an edge). Simulation shows the same toe-edge contacts during the lunge. **Friction: negligible** in simulation (rank correlation about 0.1). **CoM: strongest simulated driver.** The real behaviour resembles CoM +15 to +25 mm in simulation. | joint sums vs IMU; sim contacts; scan | Foot rotation measured; **real CoM position = hypothesis** (not measured) |
| 5 | Reference / reward / observation issues | **Reference:** not the cause of the forward lunge; it is mildly backward-unstable on its own. **Reward:** Goal V2 has no startup or pitch-specific terms, and the Juan run adds none (it builds on Goal V3.1's environment, not Goal SU's). **Observation:** consistent, since the robot's commanded corrections match simulation (correlation up to 0.94). | code; residual comparison | Measured / code facts |
| 6 | Fall during powered control or after release? | **Not during policy control:** the full 2 s ran, the maximum was 11.6°, under the 15° stop, with no fault. At handover (1.98 s) the robot was pitched back about 7° with almost no pitch rate, but **rolling sideways at about 57°/s**. Then came a **2 s open-loop return to the crouch** (joints tracked within about 2°), then torque off. **No IMU was logged during the return or after release**, so whether it fell during the return or when limp cannot be told from the log. A limp 1.7 kg biped falls if unsupported. | `events`, `cycles`, last ticks | Measured up to 2.0 s; afterwards **unknown** (needs side video, or IMU logging through the return and release) |

### Simulated startup A/B, Goal V2 vs Juan zero-shot (quick set)

Both policies at 1.711 kg, identical seeds; physics identical in all 68 episodes (`results/ab_quick_*.txt`).
- **Juan zero-shot does not fix the startup.** Its forward pitch is equal or slightly larger (5–8°).
- **Both stop backward in the first 2 s** in 2 of 6 episodes (1/3) with CoM −15 mm, and in 2 of 6 with stiff servos (×1.15) plus 80 ms dead time.
- **Juan walks further:** +15–19% forward travel in the unstressed cells.

## 2. Mechanism and the chosen correction

The failure is a **pre-emptive startup lunge learned under a backward-biased CoM distribution**. It is open-loop in the first 0.5 s, so it overshoots when the real robot's CoM or dynamics differ from that distribution. Approaches considered:

| Approach | Verdict |
|---|---|
| Longer speed ramp | **Rejected.** The lunge happens at a command of about 0.005 m/s, and the reference alone at that speed is stable. |
| New startup reference / stabilization phase | **Not supported.** The reference is not the destabilizer; the policy residual is. A settle phase does not remove a learned pre-emptive residual. |
| More actuator-delay randomization | **Not supported.** The delay is already modelled and matches, and the simulated sensitivity is weak. |
| **A. Extend the CoM fore-aft range forward** (−35 to +25 mm; backward side and backward-fall case unchanged) | **Smallest justified change.** It removes the training bias that makes a pre-emptive forward throw optimal. Reward, reference, observation and limits are identical to the Juan run. |
| **B. A + sagittal startup terms** (the existing Goal SU terms with pitch caps 0.03/0.02 raised to 0.08/0.06) | Only if A is insufficient. It directly rewards a startup with little pitch and pitch rate. Roll/lateral terms, budget, no-step guard and rehearsal are unchanged. |

Both variants:
- **Initialisation:** from the best Juan imitation checkpoint (same observation/action interface).
- **Mass:** the measured robot, 1.66–1.76 kg, CAD-scaled and cover-shell placements.
- **Unchanged:** joint limits, the −19.8° ankle floor, the 15° tilt stop, the IMU and hardware model, and the e-stop. None of this touches the robot.

## 3. Files

| File | Purpose |
|---|---|
| `trace_startup.py` | Simulated startup trace matched to the floor trial: pitch, sole tilt, toe/heel contacts, CoM relative to the support. `--zero-action` runs the reference only. |
| `sensitivity_scan.py` | Rank correlation of startup pitch with the sampled dead time, CoM, mass, friction and servo stiffness. |
| `startup_ab.py` | **The A/B evaluator for Task 4.** Identical cells and seeds. Walking metrics come from `ji_eval`; it adds startup metrics: backward/forward stop within 2 s, first-step success, peak pitch and pitch rate, CoM fore-aft excursion, edge contacts, slip. Stress cells: CoM ±15 mm, stiff + slow servos, backfall. It checks that both runs used identical physics. |
| `env_juan_startup.py` | Variant A `make_juan_com` (use with `BlueBotJuanEnv`) and variant B `make_juan_startup` + `GoalSSEnv`. |
| `smoke_env.py` | 9 checks on variant B (all pass); variant A checked inline (CoM −33.8 to +24.4 mm, Juan reference, no startup terms). |
| `plot_diagnosis.py` | The figure (run with `/opt/anaconda3/bin/python`). |

## 4. Task 4 protocol (after the 50M run finishes; nothing here runs automatically)

1. **Best Juan checkpoint:** select by independent evaluation with `juan_imitation/ji_select.py` on the measured cells, not the final checkpoint.
2. **Startup A/B on identical conditions:**
   ```
   .venv/bin/python startup_stability_exp/startup_ab.py --set final --workers 6 \
     --policy goal_v2=runs_v2/walk_v2_goal2_5m/best_goal_policy,v2 \
     --policy juan_zero_shot=runs_v2/walk_v2_goal2_5m/best_goal_policy,juan \
     --policy ji_best=<checkpoint.zip>,<checkpoint_vecnormalize.pkl>,juan
   ```
3. **Decision rule.** The startup fix is UNNECESSARY if the best Juan checkpoint, relative to Goal V2 and zero-shot, meets all of the following:
   - backward + forward stops within 2 s are no higher in **every** cell, including `com_fwd15`, `com_back15` and `stiff_slow`;
   - forward pitch peak is lower in `m_shell` / `com_fwd15` by at least 2° (meaningful vs the about 1° SE);
   - first-step success is no lower;
   - forward travel and 0.5 m success are no lower.
4. **Otherwise:** pilot variant A, then B only if A fails, each initialized from the best Juan checkpoint. **This needs your approval before any training.** The launcher (a copy of the `ji_train.py` setup that imports these makers) will be written then, against the chosen checkpoint.
5. **Selection** on the same `startup_ab.py --set final` cells. A fix is adopted only if it:
   - lowers the startup stops and the forward pitch peak beyond 2 SE;
   - does not reduce forward travel by more than 10% or the 0.5 m success by more than 0.05;
   - does not increase unsafe stops.

   A higher mean reward is not a criterion.

## 5. Measurements that would turn hypotheses into facts (no motors needed)

- **Real CoM fore-aft position, robot unpowered, in the home crouch.** Use two kitchen scales under heels and toes, or find the tip-over angle on the sole edges. The simulation predicts that a CoM about 15–25 mm forward of the model reproduces the real lunge.
- **Side-view video of the next trial.** Shows foot placement, toe/heel rolling, and whether the fall happens during the return to the crouch or after the torque release.
- **For a future deployment package (logging only, after approval):** keep logging the IMU through the post-PPO return and for 1 s after torque-off. Today's log stops at 2.0 s.
