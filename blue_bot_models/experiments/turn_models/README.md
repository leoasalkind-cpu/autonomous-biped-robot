# Turn experiments: index

Every turn experiment so far, in order. All are simulation-only unless noted. Older experiments stay at their original paths, so existing scripts and links keep working; only V3 lives under `turn_models/`.

| Experiment | Path | Parent | What it does | Result |
|---|---|---|---|---|
| Turn in place V1 | `experiments/turn_in_place_v1/` | the goal_v2-era walker | Pivots on the planted feet, then takes a reset step | Scripted baseline fails at 15°, 45° and 90° (wanders, 21–23 % protective stops). The PPO pilot was prepared but never run. |
| Turn compare V1 | `experiments/turn_compare_v1/` | the same walker (A1 = turn_in_place pilot) | A1 turns in place; B1 / C1 walk a 20 / 30 cm arc by rotating the heading target | Phase 1 trained and compared; Phase 2 prepared (`REPORT_PHASE2.md`). |
| Turn 90 V1 | `experiments/turn_90_v1/` | turn_compare_v1 A1 / C2 | 90° from rest: P90 pivot, C90 30 cm arc | Baseline evaluated; P90 / C90 checkpoints in `candidates/`. |
| Turn 90 V2 | `experiments/turn_90_v2/` | turn_90_v1 p90_0k / c90_0k | P90 settle probe, C90 diagnosis, one C91 training run | C91 finished 2026-11-28 by plateau at 2.0M steps (best gate 61 % at ±90°). Confirmation on 360 starts (T91_CONFIRM): step 0 left 47 %, right 49 %. Nothing active. |
| Night V17 turn | `experiments/night_v17/` (arm `T_signed`) | V13 `v13_cl_str_4000k` (the V8-stack composite walker deployed on the Pi) | One signed policy for Turn_Left / Turn_Right while walking; heading target on a minimum-jerk profile at 15°/s, lead-limited to 10°; V15 stop | `T_signed/checkpoints/checkpoint_2500k` is the selected checkpoint. |
| V18 turn follow-up | `experiments/v18_followups/` (`runs/turn`) | V17 T_signed 2500k | Finish variants | K3 = PI heading correction before the brake + the S_hybrid_res stop with a 0.8 s handoff. Fresh seeds: 44 / 96 left, 50 / 96 right (V17's lead-limited heading watchdog). |
| **Turn 90 V3** | `experiments/turn_models/turn_90_v3/` | V17 T_signed 2500k + K3 + 0.8 s handoff (below) | Slower command profiles (frozen weights), then a trained child at the selected profile, all under the Pi's plan-anchored heading watchdog | Held-out (FINAL block, 64/direction): V17 original 0/64 L, 3/64 R; frozen P50 15/64 L, 18/64 R; child best (ckpt_15418k) 23/64 L, 19/64 R; child final 20/64 L, 22/64 R. Selected: **frozen P50** (child not better on its weaker direction, McNemar p = 0.5). See `turn_90_v3/results/REPORT_V3.md`. |

## V3 parent (exact)
- **Turn policy:** `experiments/night_v17/runs/v17_20261205/T_signed/checkpoints/checkpoint_2500k.zip`
  - sha256 `5c6ffcfe5701d5abeb7bf0dee8a51afa6653766e2ebbc31e8d3c43b7d5b2fdbf`
  - vecnormalize sha256 `105f62f3f0218c5dd0400ba94626b8ddcd8fafeb530b580d54e6fb51a0dc2120`
- **Finish:** V18 `K3_PI+hybrid_stop` (`experiments/v18_followups/runs/turn/fresh_variants.json`).
- **Stop:** `experiments/night_v17/runs/v17_20261205/S_hybrid_res/checkpoints/checkpoint_3500k.zip`
  - sha256 `37310a42d998937dd0459dd57142242e3d2d1ccce16895df0bd6504cfb9dcd80`
  - Fixed 0.8 s handoff to k_post 0.15.
- **The same policy on the Pi:**
  - `v17_turn_k3_2500k`: original profile, 15°/s.
  - `v17_turn_k3_2500k_p50`: same weights, half-speed profile.

## Why V2 is not in the V3 comparison
V2 addresses the same task, a ±90° turn followed by a quiet hold. But its plant and controller are different:
- the goal_v2-era walker, a scripted arc controller, and a BNO055 fused-heading model;
- the robot now has an ISM330 IMU, and its heading is gyro-integrated.

V2 can't be run on V3's episodes or on the current Pi stack. So its published numbers (above) are reported for reference only.

## V3 frozen-profile comparison (DEV seeds, block 24100000; 48 attempts per direction; plan watchdog active)
| Profile | Left | Right | Stopped by the plan watchdog |
|---|---|---|---|
| 100 % (V17, 15°/s) | 5 / 48 | 2 / 48 | 84 / 96 |
| 75 % | 9 / 48 | 1 / 48 | 66 / 96 |
| **50 % (selected for training)** | **23 / 48** | **11 / 48** | 35 / 96 |

Details: `turn_90_v3/results/frozen_dev_summary.json` and `frozen_dev_selection.json`.
