# SPEEDSTERS REAL -> SIM IMITATION (12-15, simulation only): decision log

**Request (user 12-15 ~13:55):** "what about taking the exact signals from the good walk i had of 101 w1 and make the simulator learn to copy that
motion exactly (the motion i supported with the wire to hold 11 degrees?) ... keep one of each of your proposed (one from 83 A/B and one from
104/105 ...) and then change the other two to implement this new strategy of real to sim imitation learning"

## Source walk
experiments/physical_campaign/floor_logs_20261214/ppo_floor_v19_sess_v101_w1_g0_48800k_20261214_200448.json:
- 20.2 s on the rug. User: "very good: walked the full 2 m with a slight constant pull up so it does not swing".
- Steady window used: 3.0-17.5 s, 725 ticks, 28 gait cycles of 0.514 s.
- IMU pitch mean 11.7, sliced by phase between 10.5 and 13.0.
- The stride repeats closely: measured-joint sd per phase bin is about 0.01 rad.

## Reference
results/imit_ref_v101w1.json, built by build_imit_ref.py. 26 phase bins hold:
- the measured joints, corrected for bus read age;
- the commanded joints;
- the IMU pitch.

The Pi's phase is the sim's command.phase. Checked: the sim reference and the Pi's q_ref agree within 0.002 rad per joint, so the joint order is the same.

## Baseline: V101 w1 in the sim, deterministic
- Joint error rms 0.05-0.09 rad.
- IMU lean 9.5-10.9; error against the real pitch curve 1.5-2.6 deg rms.

## Reward (runner branch, speed.py IM_*)
| term | weight | form |
|---|---|---|
| joints | 3.0 | exp(-mean sq err / 0.07^2): sim joints vs the real measured joints at the same phase |
| commands | 1.0 | exp(-mean sq err / 0.07^2): sim commands vs the real commands |
| pitch | 1.5 | exp(-(err / 2 deg)^2): pitch vs the real per-phase pitch |

- The weights ramp in over 1-3 s.
- Plus the PX exact-angle cost (0.5, at the real mean). It ramps 9.5 -> 11.7, lead-gated at 1.5 deg, because the parents lean 8.5-9.2 and PX would otherwise be 12-19 per tick.
- Speed pay is capped at 0.12 m/s. The speed floor is 0.06 m/s, so it cannot shuffle in place, and it is not ratcheted.
- Unchanged from the runners: ALIVE 2, FALL 3000 plus the PX stop charge, margin, heading, JUMP_STOP.
- Low-grip share 0.2.
- Critic warm-up: the policy is frozen for the first 150k steps.

## The angle is not gap-corrected
The sim is asked to reproduce the real signals themselves. If the sim's motion and lean match the real walk, the policy sees real-like observations in training. The open question is whether that transfers better than the gap-corrected targets of V83b / V104. Only the rug can tell.

## Arms
- **V106**, from V101 w1 g0_48800k, the policy that made the walk. It has a simulated wire: a 2 N vertical pull at the top of the torso, 0.45 m above the torso origin, about 11 % of the weight. It steps down 0.25 N every 30 min and reaches 0 after about 4 h (~18:00).
  - Smoke test: with the wire, the lean drops from about 10.8 to 9.2, the same "holds it up" effect as the user's hand.
- **V107**, from V102 final g0_66476k, the more reliable V101-line runner. No wire.

## Schedule
- Started 13:57:10. Controller PID 16674, caffeinate 16675, trainers 16678 / 16679 with 6 envs each.
- Windows every 2.2 h: ~16:09, ~18:21, ~20:33. They avoid the exact-angle windows at 16:38 and 19:38.
- Deadline 21:52, then the final eval. Preparation waits for the exact-angle all.done, then the zip BlueBot_speedsters_imit_<date>.zip.
- Score = runner score + 150 x share within 1 deg of 11.7 - 20 |mean - 11.7| - 20 x in-walk sd.

## 15:52: run ends early at 17:38 (sprint)

**User 12-15 15:38:** "in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life."

What changes for this run:
- At 17:38 speedsters/sprint_20261215/orchestrate_sprint.py (PID 21300) stops this run's training arms through control.json (ids `sprint_stop_<arm>_1215`).
- It then ends this controller and runs this run's own FINAL right away (same seeds and score; bundles deferred).
- This run's later windows and deadline are cancelled.
- The pick continues alone as V108. Decision log: sprint_20261215/REVIEWS.md.

## Window 1 (16:16; 32 held-out walks: rug 16, parquet 8, friction 8)

| model | score | good | falls | steady cm/s | rug steady | pitch (target 11.7) | in +-1 deg |
|---|---|---|---|---|---|---|---|
| V106 w1 g0_52400k | 62.1 | 0.62 | 0.16 | 20.2 | 19.3 | 10.1 | 0.26 |
| V101 w1 (its parent) | 47.3 | 0.59 | 0.28 | 21.4 | 20.5 | 9.9 | 0.22 |
| V107 w1 g0_70000k | 42.9 | 0.59 | 0.28 | 20.3 | 19.1 | 9.6 | 0.24 |
| V102 final (its parent) | 36.4 | 0.69 | 0.22 | 20.4 | 19.4 | 9.0 | 0.20 |

- V106 beats its parent: falls 0.28 -> 0.16, the lean is closer to the real walk's, and it gave up 1 cm/s.
- V107 is level with its parent: the score is higher on lean, but falls are 0.22 -> 0.28.
- The wire on V106 is now 1.0 N.

No change: the run stops at 17:38 for the sprint, and both arms go to their FINAL there.
