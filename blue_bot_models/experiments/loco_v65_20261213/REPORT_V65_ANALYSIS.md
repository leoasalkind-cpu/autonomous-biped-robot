# Turning, stopping and standing: analysis and overnight plan (V65, 12-13)

Written for: the BlueBot team, for the morning review. All numbers are from simulation unless marked **[physical]**. Nothing was sent to the Pi or the robot.

## 1. How turning works today

- **One network for both directions.** There are no separate left and right networks and no mirroring. The turn network (V17 `T_signed`, refined as V3 child `ckpt_15418k`, the one in every session bundle) is a single *direction-conditioned* walking residual. It takes the walker's 116 inputs, 5 stop inputs and 4 turn inputs: turn active, angle / 90° (the sign gives the direction), sin(yaw − final heading) and profile progress.
- **A turn is an arc walk.** When Turn_Left / Turn_Right is commanded, the heading target rotates along a profile (deployed: LATE, 65° in 7 s then the last 25° over 7 s) while the walker keeps a small forward speed (deployed 0.015 m/s). The turn network steers by stepping. Then:
  1. a K3 finish (a PI heading correction)
  2. its own brake through the V15 stop latch (handoff to the stand controller)
  3. the standing hold
- **The Pi only accepts a turn from the standing hold.** So in the session every turn starts *from rest* after a Stop_and_Stand.
- **The Pi's heading watchdog** stops the run if |yaw − plan(t)| > 20°. The plan is anchored at the command and advanced by the clock.

### Strongest historical turning checkpoints

| checkpoint | where | result |
|---|---|---|
| V3 child `ckpt_15418k` (deployed) | turn_90_v3 | held-out 23/64 L, 19/64 R (turn while walking, 1.76 kg, parquet / mat) |
| V3 frozen P50 = V17 T_signed 2500k at half speed | turn_90_v3 | 15/64 L, 18/64 R; V3's formal pick |
| V4 main `ckpt_1049k` | turn_90_v4 | from rest, new seeds: 37/64 L, 37/64 R (V3 frozen 37 / 33): the only one trained from rest |
| V61.1–3 | turn_v61 | no gain over V3: 11–12% of turns, 0% on rug (turn while walking, 13° stop) |

None of these was ever trained on the rug or at today's 1.839 kg.

### Baseline tonight: the deployed networks after a V60.2 walk and stop

| test | rug | parquet | friction 8 |
|---|---|---|---|
| left turn from standing | 25% | 67% | 33% |
| right turn from standing | 17% | 100% | 33% |
| stop + stand + restart | 96% | 100% | 83% |
| full target sequence | 0% | 67% | 0% |

Conditions: 1.839 kg, the measured Pi bus timing and the Pi tilt rule. The full target sequence is walk, stop, left turn, right turn, walk, stop.

## 2. Physical findings, walking vs turning

- **Walking failure [physical].** V61.3's test used the w6000k walk, which needed support from behind. That is a walking failure, not a turning one. In simulation w6000k walks at about 4.4° (sim + 3.2) on the rug, about 3° less forward lean than V60.2. The V17-stack walker in the turn environment also falls backward at launch: 12 of 32 rug attempts end in a backward tilt stop within 0.9–3.1 s of starting to walk. **Fix: walk with V60.2** (your V64 plan is right).
- **Turning failure [physical].** The left turn started at 8.04 s and ended at 12.98 s at pitch +20.3° (the forward tilt rule), with support needed from the front. In simulation on the rug, 15 of 18 turn-phase failures are the heading watchdog (the robot rotates too slowly for the plan) and 3 are tilt. In both cases the feet drag 160–270 mm per turn. Simulation and the robot point to the same mechanism: **on the high-friction rug the feet catch instead of pivoting.** The robot then either falls behind the plan (heading watchdog) or keeps its forward momentum over a stuck foot (forward pitch).
- **V61.3 made forward lean worse.** It was trained with a 10° *minimum* pitch and leaned forward to 20° on the robot. Pushing the minimum pitch up is the wrong lever for turning.

## 3. What actually limits the turns (evidence)

| mechanism | evidence | limiting? |
|---|---|---|
| **Yaw rate demanded vs what the feet can deliver on high friction** | rug / friction-8 failures are mostly the heading watchdog; a **slower profile alone lifts left turns from 42% to 75% on the rug and from 17% to 83% on friction 8** (frozen network) | **yes, the main one for LEFT** |
| **Right-turn asymmetry of the network** | the right turn stays at 17% on the rug for every profile and speed tried; still heading watchdog | **yes, the main one for RIGHT**: needs training |
| Foot dragging / clearance | 160–270 mm dragged per rug turn; high torsional friction on the rug | yes, contributes to both |
| Forward pitch during the turn | physical +20.3° stop; 3 of 18 sim rug turn failures; V61's pitch minimum pushed it the wrong way | yes physically; secondary in sim |
| Walking before the turn (backward lean at launch) | 12 of 32 sim rug attempts with the V17-stack walker; physical support from behind | yes, but it is the WALKER: fixed by V60.2 |
| Training conditions | turn networks trained at 1.76 kg, never on rug, mostly turn-while-walking | yes: tonight's training fixes all three |
| Servo delay / feedback latency | the 12-11 dual-controller study: no gain for current policies unless the joint speed is over 55 ms | not the main limit |
| Joint limits / action authority | no saturation evidence in the logs available; untested | unknown |
| Braking / hold after the turn | V4: hold failures from sole slide 13–19 of 64; tonight only 1 hold failure in 24 rug L/R | minor |
| Transition from standing into turning | tonight's tests all start from standing and reach the turn; failures happen mid-turn | minor |

## 4. Stopping and standing

- **Architecture (V17 S_hybrid_res).** A learned stop residual (152 inputs) brakes and steps out. Once both feet carry at least 25% body weight for 0.1 s (and at least 0.3 s after the request), its authority fades to k_post 0.15 over a fixed handoff, into the scripted v1 stand controller. On the Pi the handoff is a fixed 0.8 s.
- **Strengths:** reliable. 94% of stop + stand + restart sequences succeed after V60.2 walking (rug 96%, parquet 100%, friction 8 83%), and the launch checks gave 27–29 of 32.
- **Weaknesses:**
  - the fixed handoff ignores gait phase and pitch
  - the stand controller is scripted (no learned balance)
  - it was trained after a less forward-leaning walker at 1.76 kg
  - the remaining failures are a backward tilt on friction 8 and a hold failure on the rug
- **Recommendation:** fine-tune the existing stop residual on V60.2 walking states (any gait phase, after restarts, rug-heavy, 1.839 kg, Pi bus). This is training only; the controller structure stays the same.
  - **Why not more:** a dedicated balance policy, or adaptive stabilizing steps before the hold (an adaptive handoff), would need changes to the Pi runtime. That is outside tonight's scope and conflicts with "leave the deployed Pi configuration untouched".
  - **Recommended for later:** an adaptive handoff, triggered by low torso speed and low pitch rate instead of a fixed 0.8 s. It is the most promising unconventional change once Pi code changes are allowed.

## 5. Overnight plan (running now, autonomous)

**Quick win, no training:** `pi_install/v19_sess_v65q_v602_v3_slowturn` contains V60.2 walking, the V17 stop, the deployed V3 turn network, the slower `LATE_SLOW` profile (65° in 10 s, the last 25° over 8 s; 18 s in total) and 0.025 m/s during the turn. The Pi's turn.py supports this profile kind from the bundle (no Pi code change), and the exporter's parity check passed. In simulation it should roughly double left turns on rug and friction 8; right turns stay weak.

**Cycles:** 1-hour blocks, three tracks in parallel, each followed by an evaluation of every 15-minute checkpoint against its parent on the same new seeds. Then I decide per track: keep improving from the best checkpoint, or change the idea. This repeats until about 13:00.
- **L (left turn) and R (right turn):** separate fine-tunes of the deployed signed network, each on its own direction. They are trained from standing after a real V60.2 walk and stop, at 1.839 kg, on 60% rug / 25% friction 4–10 / 15% the original grips, with the measured Pi bus timing.
  - **Extra terms:** a forward-pitch cap (robot-equivalent above 12°), a backward floor (below 4°) and a foot-drag penalty. The R track also gets 3× stronger plan tracking.
  - **Separate or joint:** the session bundle holds ONE turn network, so separate specialists are for learning what works. The plan is to merge the best of both into one bidirectional network for the final cycles. A merge is a joint fine-tune or a mirror-symmetric one; mirroring would need a Pi change, so it is out of scope.
- **S (stop):** the stop fine-tune described in section 4.
- **Selection score:** (2 × rug + parquet + friction 8) / 4 success share; ties go to fewer Pi tilt stops. After each cycle the FULL target sequence is also run for the best networks.
- **V63:** ends after its third selection round (about 03:07; 2 h 15 min of training, at least V62's budget), then gets its final evaluation and bundles.

## 6. Computing resources

| item | value |
|---|---|
| machine | Apple M4: 10 CPU cores (4 performance + 6 efficiency), 10-core GPU (not used: MuJoCo and these small networks are CPU-bound), 24 GB |
| load at 01:36 | about 40 (V63 2 × 8 simulations + V65 cycle 1 3 × 3 + evaluations), 36% memory free |
| tonight's capacity | three V65 tracks (3–4 simulations each) in parallel. More would only slow every run proportionally: the machine is CPU-bound, so parallel and sequential give the same total steps. Parallel gives three answers per hour. |

## 7. Unconventional ideas worth considering

- **Slower, deployable turn profiles.** This is the biggest lever found tonight, at zero training cost.
- **A turn-in-place curriculum on high friction:** pivot steps with high clearance, then widen. This needs the arc radius (forward speed during the turn) explored per surface.
- **Mirror symmetry:** train left only and mirror the network for right turns. This requires a mirrored observation / action map in the Pi runtime, a small code change for a guaranteed symmetric turn.
- **Adaptive stop handoff** (Pi change), as in section 4.
