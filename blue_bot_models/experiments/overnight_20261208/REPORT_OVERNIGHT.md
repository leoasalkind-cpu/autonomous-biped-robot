# Overnight walking campaign 2026-12-08 -> 09 (SIMULATION ONLY)

Generated 2026-12-09 09:39. Code: `evalc.py` (evaluation), `campaign.py` (phases), `supervise.py` (overnight supervisor), `report_c.py` (this report). Parent records: `parents.json`. Raw rows and summaries: `results/`.

## Robot mass used in this report

- **Measured walking configuration: 1.839 kg** (your measurement, 2026-12-09). This is the **primary** evaluation condition for every parent and child below.
- The simulator was **checked before changing it**: the assembled robot was 1.760 kg in both evaluation harnesses and both cover placements.
  The difference (79 g) is modelled as the converter: a single 79 g block merged into the torso (mass, inertia and centre of mass updated).
- Converter placement: torso-frame (forward, left, up) = (11.7, -0.1, 359.2) mm, block (60, 40, 25) mm. **All three coordinates are ESTIMATED**: the CAD model has no controller-shelf geometry,
  so the block sits at the CAD torso centre of mass, where the electronics have always been lumped. A ±50 mm error in the shelf height moves the whole-robot CoM by about ±2 mm.
- Verified (`results/hardware_model_1839.json`, `PASS`): placed total 1.76 -> 1.839 kg in both harnesses and both placements; whole-robot CoM [12.84, -0.05, 244.19] -> [12.79, -0.06, 249.13] mm (forward, left, up). Each seed then applies the same physics randomization as before (per body x0.95-1.05, total and torso ±2 %), identical at both masses.
- 1.760 kg is kept as a **paired comparison** (identical seeds, surfaces, placements and friction draws).
- Training masses (unchanged; the runs active tonight kept their physics): V13 lineage 1.755-1.855 kg (1.839 kg is inside); V19 lineage 1.71-1.81 kg (**1.839 kg is 29 g above its training range**).
- Future training jobs should use the 1.839 kg model (`evalc.MASSES` / `install_converter`). No new training job was queued tonight.

## Parent vs child (FINAL held-out seeds, never used for selection; nominal; Pi protections; 10 s walk at 0.025 m/s)

Evaluation mass **1.839 kg** unless stated. Counts are "all (parquet / mat)". Falls = simulated falls or broken hardware; watchdog stops = Pi protective stops (tilt rule 15.0-15.5°, rotation, heading, joint lag, target step) listed by reason; completions = unassisted 10 s walks with no stop.

| model | role | training mass | eval mass | walks | completions | falls (95 % CI) | watchdog stops by reason | all failures (95 % CI) | forward distance at 10 s, median (m) | sideways drift at 10 s: signed mean / abs median (cm, + = left) | V13: pitch raw median / peak (deg); time > 13° estimated physical (s) | V19 session: braking -> standing hold ok | V19: standing hold -> Walk_Forward 5 s -> braking: walks completed / falls / hold ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | parent (frozen) | 1.755-1.855 kg | 1.839 kg | 160 | 155 (77 / 78) | 0 (0 / 0) (0.0-2.3 %) | tilt (Pi rule) 4, heading 1 | 5 (1.3-7.1 %) | 0.717 | 2.7 / 5.4 | 5.9 / 8.6; 0.83 (raw 0.01) | - | - |
| v13.2_strait_improved | child of v13_cl_str_4000k | 1.755-1.855 kg | 1.839 kg | 160 | 156 (78 / 78) | 0 (0 / 0) (0.0-2.3 %) | heading 3, tilt (Pi rule) 1 | 4 (1.0-6.3 %) | 0.710 | 3.0 / 5.4 | 4.7 / 7.3; 0.31 (raw 0.00) | - | - |
| v19_sess_w6000k | parent (frozen) | 1.71-1.81 kg | 1.839 kg | 160 | 148 (73 / 75) | 0 (0 / 0) (0.0-2.3 %) | heading 5, tilt (Pi rule) 5, gyro 2 | 12 (4.3-12.7 %) | 0.917 | 2.7 / 6.6 | - | 148/148 | 144/148 / 0 / 144 |
| v19.2_straiter | child of v19_sess_w6000k | 1.71-1.81 kg | 1.839 kg | 160 | 144 (71 / 73) | 0 (0 / 0) (0.0-2.3 %) | tilt (Pi rule) 13, gyro 2, heading 1 | 16 (6.2-15.6 %) | 0.959 | 2.9 / 5.8 | - | 143/144 | 140/144 / 0 / 137 |
| v19.2_straiter_sym | child of v19_sess_w6000k | 1.71-1.81 kg | 1.839 kg | 160 | 144 (71 / 73) | 0 (0 / 0) (0.0-2.3 %) | tilt (Pi rule) 13, gyro 3 | 16 (6.2-15.6 %) | 0.983 | 3.3 / 6.4 | - | 144/144 | 141/144 / 0 / 141 |

## Fall-rate target (one tenth of the parent) - 1.839 kg, FINAL nominal, both surfaces

- **v13.2_strait_improved**
  - falls: parent 0/160 (0.0-2.3 %) vs child 0/160 (0.0-2.3 %): INSUFFICIENT EVIDENCE for a tenfold claim (parent has only 0 falls in 160; a tenfold reduction cannot be resolved on these seeds)
  - all failures (falls + watchdog stops): parent 5/160 (1.3-7.1 %) vs child 4/160 (1.0-6.3 %): INSUFFICIENT EVIDENCE for a tenfold claim (parent has only 5 failures in 160; a tenfold reduction cannot be resolved on these seeds)
  - earned a floor test on the 1.839 kg robot: **YES**
- **v19.2_straiter**
  - falls: parent 0/160 (0.0-2.3 %) vs child 0/160 (0.0-2.3 %): INSUFFICIENT EVIDENCE for a tenfold claim (parent has only 0 falls in 160; a tenfold reduction cannot be resolved on these seeds)
  - all failures (falls + watchdog stops): parent 12/160 (4.3-12.7 %) vs child 16/160 (6.2-15.6 %): no reduction
  - earned a floor test on the 1.839 kg robot: **NO** (more failures than the parent (16 vs 12); braking / standing hold worse (143 vs 148))
- **v19.2_straiter_sym**
  - falls: parent 0/160 (0.0-2.3 %) vs child 0/160 (0.0-2.3 %): INSUFFICIENT EVIDENCE for a tenfold claim (parent has only 0 falls in 160; a tenfold reduction cannot be resolved on these seeds)
  - all failures (falls + watchdog stops): parent 12/160 (4.3-12.7 %) vs child 16/160 (6.2-15.6 %): no reduction
  - earned a floor test on the 1.839 kg robot: **NO** (more failures than the parent (16 vs 12); sideways drift (cross-track at gait-cycle ends) not reduced on both surfaces; braking / standing hold worse (144 vs 148))

## Hardware candidates ranked by reliability on the current robot (1.839 kg)

Order: nominal failures, then falls, then failures under stress (grip ×0.8, +20 ms delay, IMU roll ±2°, IMU pitch +2°), all at 1.839 kg.

| rank | model | family | nominal failures / walks | falls | stress failures / walks | distance median (m) |
|---|---|---|---|---|---|---|
| 1 | v13.2_strait_improved | v13 | 4/160 | 0 | 14/200 | 0.710 |
| 2 | v13_cl_str_4000k | v13 | 5/160 | 0 | 4/200 | 0.717 |
| 3 | v19_sess_w6000k | v19 | 12/160 | 0 | 18/200 | 0.917 |
| 4 | v19.2_straiter | v19 | 16/160 | 0 | 15/200 | 0.959 |
| 5 | v19.2_straiter_sym | v19 | 16/160 | 0 | 15/200 | 0.983 |

## 1.839 kg vs the original 1.760 kg (paired: same model, seed, surface, placement, friction)

Differences are 1.839 minus 1.760, mean (95 % CI). "Failures only at" counts seeds that fail at one mass and not the other.

| model | eval mass | failures @1.839 / @1.760 | falls @1.839 / @1.760 | failures only at 1.839 / only at 1.760 | Δ peak roll (deg) | Δ peak forward pitch (deg) | Δ abs sideways drift at 10 s (cm) | Δ distance (m) |
|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | 1.839 vs 1.760 | 5 / 3 | 0 / 0 | 3 / 1 | -0.09 (-0.19 to +0.00) | +0.28 (+0.07 to +0.49) | +0.19 (-0.15 to +0.54) | +0.000 (-0.018 to +0.019) |
| v13.2_strait_improved | 1.839 vs 1.760 | 4 / 4 | 0 / 0 | 0 / 0 | -0.07 (-0.15 to +0.01) | +0.29 (+0.06 to +0.52) | +0.11 (-0.29 to +0.50) | +0.005 (-0.003 to +0.012) |
| v19_sess_w6000k | 1.839 vs 1.760 | 12 / 13 | 0 / 1 | 7 / 8 | -0.05 (-0.15 to +0.05) | +0.29 (+0.06 to +0.52) | -0.10 (-0.41 to +0.21) | +0.013 (-0.018 to +0.045) |
| v19.2_straiter | 1.839 vs 1.760 | 16 / 16 | 0 / 0 | 6 / 6 | -0.00 (-0.15 to +0.14) | +0.26 (+0.04 to +0.48) | +0.13 (-0.25 to +0.50) | +0.014 (-0.007 to +0.036) |
| v19.2_straiter_sym | 1.839 vs 1.760 | 16 / 15 | 0 / 0 | 6 / 5 | +0.01 (-0.12 to +0.13) | +0.38 (+0.12 to +0.64) | -0.21 (-0.65 to +0.23) | +0.015 (-0.013 to +0.044) |

### V19: restart from the standing hold (after walk 10 s -> brake -> hold 3 s: Walk_Forward 5 s from standing -> brake -> hold 2 s)

| model | eval mass | restarts reached | restart walks completed | falls | watchdog stops by reason | hold ok after | peak roll, median / max (deg) | peak forward pitch, median / max (deg) | first 1 s peak roll / pitch, median (deg) | sideways drift at 5 s: signed mean / abs median (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 1.839 kg | 148 | 144 | 0 | gyro 3, heading 1 | 144 | 8.5 / 11.9 | 6.8 / 13.7 | 6.9 / 6.4 | -0.5 / 3.3 |
| v19_sess_w6000k | 1.760 kg | 146 | 144 | 0 | heading 2 | 144 | 8.6 / 11.8 | 6.7 / 11.5 | 7.1 / 6.4 | -0.4 / 3.3 |
| v19.2_straiter | 1.839 kg | 144 | 140 | 0 | heading 2, tilt (Pi rule) 2 | 137 | 8.1 / 15.3 | 7.2 / 13.9 | 7.4 / 6.9 | 0.1 / 3.5 |
| v19.2_straiter | 1.760 kg | 144 | 139 | 1 | heading 2, tilt (Pi rule) 2 | 133 | 8.1 / 13.7 | 6.9 / 12.9 | 7.4 / 6.6 | 0.2 / 3.6 |
| v19.2_straiter_sym | 1.839 kg | 144 | 141 | 0 | tilt (Pi rule) 2, gyro 1 | 141 | 8.4 / 11.5 | 6.6 / 13.6 | 7.2 / 6.2 | -0.2 / 3.6 |
| v19.2_straiter_sym | 1.760 kg | 144 | 135 | 1 | gyro 5, tilt (Pi rule) 3 | 134 | 8.4 / 11.9 | 6.6 / 13.0 | 7.1 / 5.8 | -0.0 / 3.7 |

Paired restart differences (1.839 - 1.760):
- v19_sess_w6000k: restart failures 4 vs 2; Δ peak roll -0.08 (-0.15 to -0.01, n 139); Δ peak pitch +0.19 (-0.07 to +0.46, n 139); Δ abs drift cm +0.02 (-0.14 to +0.17, n 139)
- v19.2_straiter: restart failures 4 vs 5; Δ peak roll -0.03 (-0.16 to +0.10, n 138); Δ peak pitch +0.27 (+0.05 to +0.48, n 138); Δ abs drift cm -0.06 (-0.30 to +0.18, n 138)
- v19.2_straiter_sym: restart failures 3 vs 9; Δ peak roll -0.05 (-0.18 to +0.08, n 138); Δ peak pitch +0.19 (-0.10 to +0.48, n 138); Δ abs drift cm +0.11 (-0.07 to +0.30, n 138)

## Stress at 1.839 kg (FINAL seeds, both surfaces; reported separately from nominal)

| model | condition | completions | falls | watchdog stops by reason | failures (95 % CI) | distance median (m) | abs drift median (cm) |
|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | grip_x0.8 | 40/40 | 0 | none | 0 (0.0-8.8 %) | 0.743 | 8.3 |
| v13_cl_str_4000k | delay_+20ms | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.719 | 5.7 |
| v13_cl_str_4000k | imu_roll_+2 | 40/40 | 0 | none | 0 (0.0-8.8 %) | 0.746 | 5.8 |
| v13_cl_str_4000k | imu_roll_-2 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.731 | 9.1 |
| v13_cl_str_4000k | imu_pitch_+2 | 40/40 | 0 | none | 0 (0.0-8.8 %) | 0.726 | 6.7 |
| v13.2_strait_improved | grip_x0.8 | 37/40 | 0 | heading 2, tilt (Pi rule) 1 | 3 (2.6-19.9 %) | 0.736 | 8.2 |
| v13.2_strait_improved | delay_+20ms | 36/40 | 0 | heading 3, gyro 1 | 4 (4.0-23.1 %) | 0.731 | 7.4 |
| v13.2_strait_improved | imu_roll_+2 | 35/40 | 0 | gyro 2, heading 2, tilt (Pi rule) 1 | 5 (5.5-26.1 %) | 0.732 | 6.5 |
| v13.2_strait_improved | imu_roll_-2 | 39/40 | 0 | heading 1 | 1 (0.4-12.9 %) | 0.751 | 8.2 |
| v13.2_strait_improved | imu_pitch_+2 | 39/40 | 0 | heading 1 | 1 (0.4-12.9 %) | 0.721 | 6.8 |
| v19_sess_w6000k | grip_x0.8 | 36/40 | 0 | heading 2, gyro 2 | 4 (4.0-23.1 %) | 0.880 | 10.7 |
| v19_sess_w6000k | delay_+20ms | 40/40 | 0 | none | 0 (0.0-8.8 %) | 0.889 | 10.6 |
| v19_sess_w6000k | imu_roll_+2 | 36/40 | 1 | gyro 3 | 4 (4.0-23.1 %) | 0.886 | 10.5 |
| v19_sess_w6000k | imu_roll_-2 | 34/40 | 0 | gyro 6 | 6 (7.1-29.1 %) | 0.894 | 15.9 |
| v19_sess_w6000k | imu_pitch_+2 | 36/40 | 0 | gyro 4 | 4 (4.0-23.1 %) | 0.893 | 11.0 |
| v19.2_straiter | grip_x0.8 | 33/40 | 1 | heading 4, gyro 2 | 7 (8.7-32.0 %) | 0.913 | 10.6 |
| v19.2_straiter | delay_+20ms | 38/40 | 0 | heading 1, tilt (Pi rule) 1 | 2 (1.4-16.5 %) | 0.962 | 10.7 |
| v19.2_straiter | imu_roll_+2 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.936 | 12.1 |
| v19.2_straiter | imu_roll_-2 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.935 | 12.8 |
| v19.2_straiter | imu_pitch_+2 | 38/40 | 0 | gyro 1, tilt (Pi rule) 1 | 2 (1.4-16.5 %) | 0.925 | 12.6 |
| v19.2_straiter_sym | grip_x0.8 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.954 | 12.7 |
| v19.2_straiter_sym | delay_+20ms | 35/40 | 1 | gyro 4 | 5 (5.5-26.1 %) | 0.899 | 12.1 |
| v19.2_straiter_sym | imu_roll_+2 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.934 | 9.5 |
| v19.2_straiter_sym | imu_roll_-2 | 36/40 | 0 | gyro 4 | 4 (4.0-23.1 %) | 0.934 | 13.0 |
| v19.2_straiter_sym | imu_pitch_+2 | 38/40 | 0 | gyro 2 | 2 (1.4-16.5 %) | 0.949 | 10.7 |

## Recommendation: first physical A/B test

**A/B: v13_cl_str_4000k (A, the frozen parent) vs v13.2_strait_improved (B, `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip`)** on the 1.839 kg robot, same floor, alternating A/B trials, same Pi limits. In simulation at 1.839 kg the child had 4/160 failures vs the parent's 5/160 and passed every keep-parent check.

What to measure on the floor: completions, falls and watchdog stops by reason per trial (with the trial count); forward distance at 10 s; sideways offset at 10 s from the start line (tape); for V19 sessions also standing hold -> Walk_Forward restart: the first second's roll and pitch peaks from the Pi log, and whether the braking reaches a still stand. Also record the robot's standing pitch, to check the +3.2° sim-to-robot lean offset at the new mass.

## Selected checkpoints (DEV seeds at 1.839 kg; FINAL seeds never used for selection)

- **v19.2_straiter** (training mass 1.71-1.81 kg; selected and evaluated at 1.839 kg, paired at 1.760 kg): best `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter/best/v19_2_straiter_4000k.zip` (copied from `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter/checkpoints/v192_4000k`)
  - `v19_2_straiter_4000k.zip` sha256 `808efe6fadecd68271f6d83c366aca75d3dad6d51f847bb5a19f693d9c671de6`
  - `v19_2_straiter_4000k_vecnormalize.pkl` sha256 `61b5d87b3509757813d421ebacfa8dcae539a712e9faf21ddc5a4e4c25aec235`
  - latest resumable checkpoint: `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter/checkpoints/v192_8000k` (+ `_vecnormalize.pkl`); final `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter/final/v192_final_8387k`
- **v19.2_straiter_sym** (training mass 1.71-1.81 kg; selected and evaluated at 1.839 kg, paired at 1.760 kg): best `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k.zip` (copied from `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter_sym/checkpoints/v192_3000k`)
  - `v19_2_straiter_sym_3000k.zip` sha256 `ff64fb52883b5fc54664b69803cd13e4b68a3749b81879c6406a9acda08b9979`
  - `v19_2_straiter_sym_3000k_vecnormalize.pkl` sha256 `22edc1a02d60a0e410184304ed464fb484d6d519928dba9b6a9047a45a16851d`
  - latest resumable checkpoint: `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter_sym/checkpoints/v192_8000k` (+ `_vecnormalize.pkl`); final `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter_sym/final/v192_final_8386k`
- **v13.2_strait_improved** (training mass 1.755-1.855 kg; selected and evaluated at 1.839 kg, paired at 1.760 kg): best `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip` (copied from `experiments/walk_v13_2/runs/v132_strait_improved/checkpoints/v132_7000k`)
  - `v13_2_strait_improved_7000k.zip` sha256 `497b3220071ae72f413f0dbe7e61d2ff5a0333e105a0640aac830217029ceb80`
  - `v13_2_strait_improved_7000k_vecnormalize.pkl` sha256 `84e1ee90b5135333bc841a42ada89c72f99f4321ad7ba3a1ed28334fd621a3b1`
  - latest resumable checkpoint: `experiments/walk_v13_2/runs/v132_strait_improved/checkpoints/v132_8000k` (+ `_vecnormalize.pkl`); final `experiments/walk_v13_2/runs/v132_strait_improved/final/v132_final_8000k`

Parents (frozen, unchanged; read-only copies in `parents/`):
- **v13_cl_str_4000k** (training mass 1.755-1.855 kg): `experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k.zip` sha256 `e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed`; normalizer sha256 `452863f49b54281a2ba9b556b85e7e70599af5809b3d4d984c1641f067ec808d`; Pi walking policy npz sha256 `eafc7ac7a1cb0c2a24f15988ac04cc2f5885ae8c34a758b8ad03a8cc2d4e45df`
- **v19_sess_w6000k** (training mass 1.71-1.81 kg): `experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip` sha256 `47d55dc16d6df01b0ea9861289f97079515541290cb22cb42a73b2556f613fa2`; normalizer sha256 `de47f35a2be122da17ee4ac755cbe8df1fefc669d571218d03eae7acbaca02ac`; Pi walking policy npz sha256 `49cbdaaef9ef769ef18fa5037cf97d6c4d409ce9828bf4d0f4abe2582f74e50a`

## Training runs, failures and recoveries

- v13.2_strait_improved: run `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v13_2/runs/v132_strait_improved`, finished at 8000001 steps, 16 checkpoints, training mass 1.755-1.855 kg (physics unchanged during the run)
- v19.2_straiter: run `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter`, finished at 8300001 steps, 16 checkpoints, training mass 1.71-1.81 kg (physics unchanged during the run), w_sym 0.0
- v19.2_straiter_sym: run `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v19_2/runs/v192_straiter_sym`, finished at 8300001 steps, 16 checkpoints, training mass 1.71-1.81 kg (physics unchanged during the run), w_sym 0.05
- Supervisor events (`supervisor_events.log`):
  - 2026-12-09 01:43:59 supervisor start pid 12446
  - 2026-12-09 01:43:59 campaign attempt 1 launched pid 12449 (phase P2_train)
  - 2026-12-09 03:18:00 campaign ALL DONE (rc 0)
  - 2026-12-09 03:18:00 report_c.py rc 0
  - 2026-12-09 03:18:00 supervisor exit
- 2026-12-09 01:39: the orchestrator was stopped (PID 77687, verified) and relaunched to switch P3-P5 to the 1.839 kg model; the two V19.2 trainers were not touched and were re-attached.

## Notes carried forward

- The V19 parent did not reproduce the physical rightward drift in simulation (+3.0 cm left over 40 DEV walks, CI -0.2 to +6.2); an IMU roll mounting error is a plausible cause (roll -2° gave +5.9 cm). Both V19.2 variants were trained (A: straightness only, B: + mild stance symmetry cost, w_sym 0.05).
- V13 policies are evaluated with `C13.push_state` (the saved state they trained under).
- v19.3_str_faster stays reserved until a V19.2 child is validated on the floor. V23 is finished and not part of this comparison.

