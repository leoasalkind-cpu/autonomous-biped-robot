# V05 Safe Acceleration

Simulation only. Both arms start from **V04-A 500K** (`runs_v2/v04_A_v2/checkpoints/checkpoint_500k`, sha256 `113a9519…`): its weights, its own VecNormalize statistics, curriculum state and saved config. Nothing in V04 or earlier is modified.

## 1. V04 locked-final analysis (V04_FINAL, 40 seeds × 13 cells = 520 episodes per policy)

| | Goal V2 | Juan 500K | **V04-A** | V04-B |
|---|---|---|---|---|
| full-walk unsafe | 0.150 | 0.254 | **0.138** | 0.242 |
| stiff/slow unsafe (n 40) | 0.225 | 0.525 | **0.200** | 0.575 |
| 3 BW stops / episode | 0.002 | 0.113 | **0.000** | 0.088 |
| hard landings > 2.5 BW / touchdown | 0.1 % | 4.1 % | **0.2 %** | 3.7 % |
| peak force median / p99 / max [BW] | 1.46 / 2.25 / 3.22 | 1.75 / 2.74 / 3.59 | **1.48 / 2.25 / 2.91** | 1.75 / 2.73 / 3.46 |
| double support median / share < 30 ms | 43 ms / 10.0 % | 40 ms / 15.2 % | **43 ms / 10.1 %** | 41 ms / 14.9 % |
| startup failures / late failures | 0.094 / 0.056 | 0.073 / 0.181 | **0.081 / 0.058** | 0.077 / 0.165 |
| startup forward / backward pitch | 5.25° / 2.72° | 5.66° / 2.31° | **5.47° / 2.52°** | 5.65° / 2.33° |
| first-step success | 0.827 | 0.887 | **0.827** | 0.869 |
| forward [m] / avg speed [m/s] | 1.069 / 0.045 | 1.101 / 0.058 | **1.089 / 0.047** | 1.091 / 0.056 |
| step length [mm] / cadence [steps/s] | 11.6 / 3.27 | 13.2 / 3.40 | **12.9 / 3.22** | 13.2 / 3.39 |
| 1 m success / time [s] | 0.388 / 17.3 | 0.431 / 14.9 | **0.412 / 17.2** | 0.427 / 15.2 |

Paired 95 % CIs on identical episodes. V04-A minus Goal V2:

| metric | difference [95 % CI] | significant? |
|---|---|---|
| unsafe | −0.012 [−0.027, +0.004] | no |
| stiff/slow | −0.025 [−0.111, +0.061] | no |
| hard landings per episode | +0.017 [−0.031, +0.064] | no |
| 1 m success | +0.025 [−0.000, +0.050] | borderline |
| step length | +1.3 mm [+0.5, +2.2] | yes |
| forward distance | +2.0 cm [+0.4, +3.6] | yes |
| average speed | +0.002 m/s [+0.001, +0.003] | yes |
| 1 m time | −0.19 s [−0.24, −0.14] | yes |
| startup forward pitch | +0.22° [+0.19, +0.25] | yes (worse) |
| startup backward pitch | −0.20° [−0.29, −0.12] | yes (better) |

V04-A vs Juan 500K, unsafe: −0.115 [−0.147, −0.084]; stiff/slow: −0.325 [−0.488, −0.162].

**Verdict: V04-A stayed within the acceptance margins of Goal V2; it is not a material safety improvement over Goal V2.** It is a Goal V2 fine-tune that kept Goal V2's safety and touchdown quality, walked slightly longer steps, and is decisively safer than Juan 500K. V04-B (Juan gait) fixed nothing: hard landings fell only from 4.1 % to 3.7 %, so it is correctly not advanced.

**Touchdown and double-support margin for speed.** V04-A keeps Goal V2's touchdown profile:
- median double support 43 ms;
- 10 % of touchdowns under 30 ms;
- p99 peak 2.25 BW;
- no 3 BW stop in 520 episodes.

The gait runs at a fixed cadence: the reference period is 0.5135 s and the stride is proportional to the commanded speed. A faster target therefore lengthens the step without changing the swing or double-support timing. The zero-shot probe below confirms it: double support (about 42 ms) and hard landings stay flat from 0.05 to 0.10 m/s.

**Why 1 m success is about 0.4.** It is not because the robot is slow. In safe episodes that fail the 1 m goal, V04-A ends a median 28 cm off to the side and 40 cm past the target. The goal controller is open loop: the robot has no position sensor and walks about 10 % faster than commanded. Earlier analysis found the sideways drift is crabbing, which the policy cannot observe. A faster target helps only indirectly, because less time on the walk means less drift: success among safe episodes went from 0.36 to 0.53 at 0.08 m/s, zero-shot. V05 therefore treats 1 m success and time as outcomes, not as levers.

## 2. Speed capability evidence (`diag_speed.py` → `results/diag_speed.json`, evaluation only)

**Reference kinematics** (Goal V2 gait):

| target | step length | % of the 125 mm sole | reference joint-speed demand (% of no-load) |
|---|---|---|---|
| 0.05 | 12.8 mm | 10 % | 60 % |
| 0.065 | 16.7 mm | 13 % | 60 % |
| 0.08 | 20.5 mm | 16 % | 61 % |
| 0.10 | 25.7 mm | 21 % | 62 % |

The demand barely changes because stride is a small part of the joint motion; sway and lift dominate.

**Zero-shot closed loop**: V04-A at higher commands, 7 stress-heavy cells × 10 seeds per target.

| target [m/s] | 0.05 | 0.065 | 0.08 | 0.10 |
|---|---|---|---|---|
| unsafe | 0.200 | 0.186 | 0.229 | 0.286 |
| Δ unsafe vs 0.05 [95 % CI] | – | −0.014 [−0.08, +0.05] | +0.029 [−0.04, +0.10] | +0.086 [−0.00, +0.17] |
| late failures | 0.143 | 0.129 | 0.171 | 0.229 |
| cruise speed [m/s] | 0.055 | 0.067 | 0.074 | 0.083 |
| tracking ratio | 1.11 | 1.03 | 0.92 | 0.83 |
| hard landings / touchdown | 0.2 % | 0.3 % | 0.2 % | 0.4 % |
| torque-clipped samples | 0 | 0 | 0 | 0 |
| p99 joint speed / no-load | 0.76 | 0.76 | 0.76 | 0.77 |
| p99 torque / stall | 0.45 | 0.45 | 0.45 | 0.45 |

Goal V2 at 0.08: Δ unsafe +0.086 [+0.02, +0.15], significant.

**Targets.** The servos are not the limiting factor in this range; stability, especially late walking failures, is.
- **V05-A: 0.065 m/s (+30 %).** V04-A already walks at this speed when commanded, with no safety change.
- **V05-B: 0.08 m/s (+60 %).** Tracking starts to fall off and late failures start to rise here, so this arm needs training and tight monitoring.
- **0.10 m/s is excluded:** clear degradation, with tracking at 0.83 and late failures up by 9 points.

## 3. Design

V05 keeps everything V04-A had (`v05_env.py`):
- the Goal V2 gait with its 12.8 mm crouch;
- the V04 touchdown costs, pitch and slip penalties;
- V03's correlated stiff-and-slow servos;
- centre-of-mass and lean randomisation, torque–speed limits and friction;
- the 15° tilt and 3 BW stops, joint limits and the −19.8° ankle floor.

The preflight checks that at speed cap 0.05 with pace off, the V05 env gives bit-identical physics and reward to V04-A's.

Added:
- **Per-episode walking target.** 30 % of episodes use exactly 0.05 m/s, so the original target stays in training. The rest draw uniformly from 0.05 up to the current cap. Every target uses the same 5 s ramps (acceleration = 0.01 × v/0.05).
- **Progress normalised by the episode's target.** Walking at the command earns what it did in V04 at every speed, so the critic's reward scale is unchanged. With V04's fixed 0.05 normaliser, the term would saturate at 0.075 m/s.
- **SS10M's existing pace term** (its level rises from 0 to 1 over the first 100k steps). It pays up to +0.25 for tracking the command, but only while the robot is upright and really stepping. The same level switches on the stepping-in-place penalty and SS10M's slip penalty. SS10M's slip penalty uses the same formula as V04's slip penalty, which turns off at that point, so slip is not counted twice.

The arms run in sequence with identical PPO and budget:
- lr 3e-5, clip 0.1, target KL 0.01;
- the checkpoint's own policy std of 0.08;
- 500k steps each.

They differ only in the speed curriculum and in how tightly it is monitored:

| | V05-A conservative | V05-B higher speed |
|---|---|---|
| speed cap | 0.05 for 50k, then linear to **0.065** at 300k | 0.05 for 50k, then toward **0.08** over 300k advancing steps |
| transition | always advances | **frozen** while the last checkpoint is WARN or BAD |
| development seeds per cell | 6 | 8 |
| BAD margins (vs V04-A at 0.05) | unsafe +0.10, unsafe at target +0.12, stiff/slow +0.20, hard landings +2 %, 3 BW stops +0.04 | +0.07, +0.08, +0.15, +1 %, +0.02 |
| actuator limits | torque-clipped > 1 %, p99 joint speed > 92 % of no-load | > 0.5 %, > 88 % |
| PPO stop (median approx. KL) | 0.08 | 0.04 |

Both arms also count a checkpoint as BAD on any of these:
- forward distance at 0.05 below 0.8× V04-A's;
- cadence below 0.7× V04-A's (refusing to walk);
- cruise speed at the target below 0.9× V04-A's;
- any NaN metric.

Two BAD checkpoints in a row stop the run.

## 4. Evaluation (`v05_eval.py`, `v05_post.py`)

The seed sets are new: V05_DEV (4.1M), V05_SELECT (4.3M) and V05_FINAL (4.6M). V04's locked V04_FINAL seeds are not used anywhere.

The locked final evaluates Goal V2, Juan 500K, V04-A 500K, V05-A and V05-B at all three targets:
- 0.05 m/s, the original target: 13 cells;
- 0.065 and 0.08 m/s: the 12 goal cells. The fixed sequence test does not depend on the target, so it runs at 0.05 only.

That is 40 seeds per cell. The selection is written to `results/FINAL_LOCK.json` before the final set is touched, and a second run is refused.

The report keeps stiff/slow, hard landings, startup failures, late failures, actuators and speed tracking separate.

**Promotion gate** (`promotion_decision`; fixed thresholds). "Not credibly worse" means: the paired CI lower bound is ≤ 0, the mean is ≤ +0.02, and the CI upper bound is ≤ +0.05. A V05 arm is promoted only if every condition holds:
- **Safety, all "not credibly worse":**
  - V05 at 0.05 vs V04-A at 0.05;
  - V05 at its target vs V04-A at 0.05;
  - V05 at its target vs Goal V2 at 0.05.
- **Stiff/slow servos:** CI lower bound ≤ 0 and mean ≤ +0.05.
- **Impacts:** 3 BW stops ≤ 2 % of episodes and hard landings ≤ 1 % of touchdowns at both targets, with hard landings at most V04-A's + 0.3 %.
- **Startup and late failures:** each ≤ V04-A's + 0.02.
- **Actuators:** torque-clipped samples ≤ 0.5 %, p99 joint speed ≤ 90 % of no-load.
- **Still a proper walk:** first-step success ≥ V04-A − 0.05, cadence ≥ 0.8× V04-A.
- **A meaningful improvement**, any one of:
  - cruise speed ≥ 1.15× V04-A's, with CI lower bound > 0;
  - 1 m success +0.05 or more, with CI lower bound > 0;
  - 1 m time ≤ 0.85× V04-A's, with success no worse than V04-A − 0.03.

## 5. Commands (from `~/Downloads/blue_bot_rl_mac`)

```bash
# preflight + dry runs (no training, ~4 min)
.venv/bin/python v05_safe_acceleration/v05_preflight.py --out /tmp/v05_preflight_$(date +%H%M%S)
for arm in A_cons B_fast; do .venv/bin/python v05_safe_acceleration/v05_train.py --arm $arm --run-dir /tmp/v05_dry_$arm --dry-run | tail -1; done

# everything: preflight -> V05-A -> V05-B -> selection + locked final + reports + registry + videos
nohup caffeinate -i -m -s bash v05_safe_acceleration/run_v05.sh > runs_v2/v05_sequence.log 2>&1 &

# progress
grep -h "V05 dev\|STOPPING\|saved\|\[V05\]\|best\|review ->" runs_v2/v05_sequence.log | tail -30
```

Outputs:
- **Reports:** `v05_safe_acceleration/results/review_<time>/REVIEW.md` and `review.json`. The exact path is in `results/LATEST_REVIEW.txt`.
- **Videos:** `<review>/video_operating/walk_1m.mp4` (Goal V2, Juan 500K and V04-A at 0.05; V05 at its own target) and `<review>/video_same/walk_1m.mp4` (all four at the V05 target). Each folder also has `startup_0.25x.mp4`.
- **Registry:** `model_registry/V05_safe_acceleration.json`.

Deployment is not part of V05. A promoted model would also need the Pi goal controller's `v_max` raised from 0.05.
