# Blue-Bot three-hour campaign, 2026-12-09 (SIMULATION ONLY, Mac)

Generated 2026-12-09 12:32. Campaign start 2026-12-09 10:07, training until 12:15, report deadline 13:07. Code: `experiments/campaign_20261209/` (c3.py, env_c3.py, train_c3.py, supervise_c3.py, eval_c3.py, diag_c3.py).

## Physics and protections

- **Training and evaluation mass 1.839 kg** (measured). Simulator: V7 placement at 1.76 kg + the 79 g converter merged into the torso. **The converter position is ESTIMATED** (CAD torso CoM, (11.7, -0.1, 359.2) mm forward/left/up; the CAD has no shelf). Training jittered it per episode (±15 mm forward, ±10 mm lateral, ±40 mm vertical) so no policy depends on the estimate; evaluation uses the estimate itself.
- Pi protections: evaluation applies the Pi tilt rule (15.0° + 0.5°·forward share, cap 15.5°) every tick plus rotation 3 rad/s, heading 20°, joint lag, target step; training kept the env stops (15° total tilt, which is never looser than the Pi rule) and the same rotation / heading stops.
- Seeds: DEV3 (28100000..) for diagnosis-free selection; **HELD3 (28500000..), never used before**, for the comparison. The overnight FINAL seeds informed the diagnosis only.

## Diagnosis (overnight rows at 1.839 kg; `results/diag_c3.json`)

- **V13.2 7000k**: its 14/200 stress failures vs the parent's 4/200 are mostly **heading watchdog stops during steady walking (3-10 s)** under delay +20 ms (3), grip ×0.8 (2), IMU roll ±2 (3) and IMU pitch (1); seed 27501003 alone accounts for 4. The parent's stress stops were early gyro stops (< 1 s). The pitch gain held on both surfaces.
- **V19.2 children**: the extra tilt stops are **combined roll ≈ 11° + forward pitch ≈ 11-12° in the first second of the initial walk** (straiter: 10 of 13 tilt stops < 1 s; sym: 6 < 1 s, 2 at 1-3 s, 5 steady). Braking was not the problem (holds 143/144 and 144/144 of walks that reached braking), and restart-from-standing failures were rare (3-4 per 144, none in the first second). **Next branch: v19.2_straiter_sym 3000k** - best braking and restart record (144/144 holds, 141/144 restarts) with the children's distance and fewer heading stops than the parent; the branch targets its first-second tilt margin.
- **Foot symmetry** (completed walks, all four models): step length L-R correlates with final heading (r = -0.66 to -0.76), swing lift L-R with signed sideways offset (r = +0.25 to +0.52); stance-time share (the overnight sym target) is weak and inconsistent (r = -0.07 to +0.36). No asymmetry measure was larger in walks that later failed, so symmetry is a straightness lever, not a reliability one. Applied: mild, absolute-value step-length and lift symmetry costs at touchdowns (no fixed steering).
- **Drift direction**: in simulation the average is leftward (+2.7 to +3.7 cm); IMU roll -2° pushes the parent further left (+5.7 cm), roll +2° to ~0. The physical robot drifted right. Training randomizes IMU roll of both signs (and converter lateral position), and the report shows both roll stresses separately.

## Branches trained

- **v13_3_robust** (family v13): parent `experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k` (sha256 `497b3220071ae72f413f0dbe7e61d2ff5a0333e105a0640aac830217029ceb80`), shaping {'w_head': 0.05, 'w_margin': 0.03, 'early_x': 1.0, 'w_step': 0.05, 'w_lift': 0.03}, stress p 0.5; trained 2026-12-09 10:13:05 -> 2026-12-09 12:15:00, 5689492 steps, 14 checkpoints, recoveries: 0 resume(s). Last training window: completion 0.87 (nominal 0.88, stress 0.86).
- **v19_4_startup** (family v19): parent `experiments/walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k` (sha256 `ff64fb52883b5fc54664b69803cd13e4b68a3749b81879c6406a9acda08b9979`), shaping {'w_head': 0.02, 'w_margin': 0.1, 'early_x': 2.5, 'w_step': 0.05, 'w_lift': 0.03}, stress p 0.5; trained 2026-12-09 10:12:05 -> 2026-12-09 12:15:01, 5692496 steps, 14 checkpoints, recoveries: 0 resume(s). Last training window: completion 0.42 (nominal 0.43, stress 0.40).
- Supervisor events: 10:13:04 v13_3_robust: trainer exited rc 1 (ModuleNotFoundError: No module named 'common13'); resuming from the newest checkpoint (try 1)

### DEV3 selection, v13

| model | DEV failures (nominal+stress) / walks | falls | time > 13° est. (s) | abs sideways median (cm) | distance (m) |
|---|---|---|---|---|---|
| v13_cl_str_4000k | 2/80 | 0 | 0.83 | 4.6 | 0.691 |
| v13.2_strait_improved@7000k | 23/80 | 0 | 0.49 | 4.1 | 0.652 |
| v13_3_robust@c3_800k | 20/80 | 0 | 0.06 | 4.6 | 0.631 |
| v13_3_robust@c3_1600k | 14/80 | 0 | 0.25 | 5.3 | 0.647 |
| v13_3_robust@c3_2400k | 12/80 | 0 | 0.54 | 5.8 | 0.668 |
| v13_3_robust@c3_3200k | 10/80 | 0 | 0.54 | 6.3 | 0.691 |
| v13_3_robust@c3_4000k **(selected)** | 8/80 | 0 | 0.54 | 6.2 | 0.694 |
| v13_3_robust@c3_4800k | 10/80 | 0 | 0.54 | 6.1 | 0.726 |
| v13_3_robust@c3_5600k | 11/80 | 0 | 0.55 | 5.4 | 0.746 |
| v13_3_robust@c3_final_5689k | 15/80 | 0 | 0.56 | 5.5 | 0.738 |

### DEV3 selection, v19

| model | DEV failures (nominal+stress) / walks | falls | brake + restart failures | abs sideways median (cm) | distance (m) |
|---|---|---|---|---|---|
| v19_sess_w6000k | 21/80 | 0 | 10 | 4.6 | 0.824 |
| v19.2_straiter_sym@3000k | 24/80 | 0 | 3 | 7.5 | 0.932 |
| v19_4_startup@c3_800k | 25/80 | 0 | 0 | 6.4 | 0.927 |
| v19_4_startup@c3_1600k | 24/80 | 1 | 3 | 4.9 | 0.885 |
| v19_4_startup@c3_2400k | 18/80 | 0 | 6 | 5.9 | 0.910 |
| v19_4_startup@c3_3200k **(selected)** | 17/80 | 2 | 8 | 6.4 | 0.902 |
| v19_4_startup@c3_4000k | 23/80 | 0 | 3 | 4.5 | 0.895 |
| v19_4_startup@c3_4800k | 20/80 | 2 | 5 | 6.0 | 0.918 |
| v19_4_startup@c3_5600k | 26/80 | 0 | 1 | 5.7 | 0.961 |
| v19_4_startup@c3_final_5692k | 24/80 | 3 | 3 | 6.7 | 0.947 |

## V13 - held-out comparison (HELD3, 1.839 kg, Pi protections)

Counts are per walk; nominal = 160 walks (40 seeds × 2 surfaces × 2 placements), stress = 200 (grip ×0.8, +20 ms delay, IMU roll +2°, IMU roll -2°, IMU pitch +2°; 40 each).

| model | role | training mass | completions | falls (95 % CI) | watchdog stops by cause | all failures (95 % CI) | stress failures / 200 (falls) | distance median (m) | sideways at 10 s signed mean / abs median (cm) | abs heading median (deg) | time > 13 / 14 / 15° est. (s per walk) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v13_cl_str_4000k | reference parent (frozen, on the Pi) | 1.755-1.855 kg | 153/160 | 0/160 (0.0-2.3 %) | tilt (Pi rule) 4, gyro 2, heading 1 | 7/160 (2.1-8.8 %) | 37 (0) | 0.701 | 1.3 / 5.5 | 2.4 | 0.84 / 0.30 / 0.07 |
| v13.2_strait_improved@7000k | branch parent (overnight child) | 1.755-1.855 kg | 156/160 | 0/160 (0.0-2.3 %) | heading 3, gyro 1 | 4/160 (1.0-6.3 %) | 3 (0) | 0.712 | -0.3 / 4.1 | 2.0 | 0.21 / 0.03 / 0.00 |
| v13_3_robust@c3_4000k | **new child** | 1.839 (converter jittered) kg | 153/160 | 0/160 (0.0-2.3 %) | heading 3, tilt (Pi rule) 2, gyro 2 | 7/160 (2.1-8.8 %) | 5 (0) | 0.720 | -0.0 / 3.9 | 2.6 | 0.29 / 0.04 / 0.00 |

Left / right foot (nominal, completed walks, medians; physical sides):

| model | stance share L / R | step length L / R (mm) | swing lift L / R (mm) | stance slip L / R (mm/s) |
|---|---|---|---|---|
| v13_cl_str_4000k | 0.606 / 0.618 | 13.7 / 17.5 | 9.9 / 10.3 | 21.4 / 21.4 |
| v13.2_strait_improved@7000k | 0.598 / 0.598 | 14.0 / 17.9 | 11.1 / 11.6 | 22.2 / 22.4 |
| v13_3_robust@c3_4000k | 0.598 / 0.604 | 15.3 / 18.8 | 11.2 / 12.1 | 23.5 / 23.2 |

Stress by condition (failures / 40, falls in brackets; sideways signed mean, + = left):

| model | grip_x0.8 | delay_+20ms | imu_roll_+2 | imu_roll_-2 | imu_pitch_+2 |
|---|---|---|---|---|---|
| v13_cl_str_4000k | 7 (0); -0.7 cm; tilt (Pi rule) 5, heading 2 | 12 (0); 0.7 cm; tilt (Pi rule) 6, gyro 4, heading 2 | 5 (0); -2.2 cm; tilt (Pi rule) 5 | 6 (0); 2.1 cm; tilt (Pi rule) 6 | 7 (0); -1.0 cm; tilt (Pi rule) 7 |
| v13.2_strait_improved@7000k | 2 (0); 0.6 cm; heading 2 | 1 (0); 2.1 cm; heading 1 | 0 (0); 0.1 cm; none | 0 (0); 0.9 cm; none | 0 (0); 0.7 cm; none |
| v13_3_robust@c3_4000k | 0 (0); -0.6 cm; none | 0 (0); 1.7 cm; none | 2 (0); 0.3 cm; heading 2 | 1 (0); 1.1 cm; gyro 1 | 2 (0); 0.9 cm; heading 2 |

**Tenfold fall target**: reference falls 0/360, child 0/360 (nominal + stress). A tenfold reduction cannot be established: the reference has fewer than 10 falls on these seeds, so only the observed counts are reported.

**A/B rule (v13_3_robust@c3_4000k vs v13_cl_str_4000k)**: EARNED a physical A/B test.

vs its branch parent v13.2_strait_improved@7000k: does not pass the same rule: more nominal failures (7 vs 4); pitch gain not kept (time > 13 deg est. 0.29 vs reference 0.21 s).

## V19 - held-out comparison (HELD3, 1.839 kg, Pi protections)

Counts are per walk; nominal = 160 walks (40 seeds × 2 surfaces × 2 placements), stress = 200 (grip ×0.8, +20 ms delay, IMU roll +2°, IMU roll -2°, IMU pitch +2°; 40 each).

| model | role | training mass | completions | falls (95 % CI) | watchdog stops by cause | all failures (95 % CI) | stress failures / 200 (falls) | distance median (m) | sideways at 10 s signed mean / abs median (cm) | abs heading median (deg) |
|---|---|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | reference parent (frozen, on the Pi) | 1.71-1.81 kg | 145/160 | 0/160 (0.0-2.3 %) | heading 8, tilt (Pi rule) 4, gyro 3 | 15/160 (5.8-14.9 %) | 27 (0) | 0.883 | 1.5 / 7.9 | 3.8 |
| v19.2_straiter_sym@3000k | branch parent (overnight child) | 1.71-1.81 kg | 141/160 | 1/160 (0.1-3.5 %) | tilt (Pi rule) 7, heading 6, gyro 5 | 19/160 (7.7-17.8 %) | 21 (0) | 0.963 | 2.5 / 6.5 | 3.3 |
| v19_4_startup@c3_3200k | **new child** | 1.839 (converter jittered) kg | 148/160 | 0/160 (0.0-2.3 %) | heading 7, gyro 4, tilt (Pi rule) 1 | 12/160 (4.3-12.7 %) | 22 (0) | 0.995 | 1.9 / 8.2 | 3.7 |

V19 session phases (nominal). Each phase has its own denominator: a model gets no credit for a restart it never reached.

| model | 1 walk 10 s completed | 2 brake -> standing hold ok / walks completed | 3 restart reached / sessions | 4 restart walk 5 s completed / restarts reached | restart failures by cause | 5 hold after second brake / restarts reached | full session ok / 160 | restart first-1 s peak roll / pitch, median (deg) |
|---|---|---|---|---|---|---|---|---|
| v19_sess_w6000k | 145/160 | 143/145 | 145/160 | 139/145 | gyro 4, tilt (Pi rule) 2 | 139/145 | 139/160 | 7.2 / 6.2 |
| v19.2_straiter_sym@3000k | 141/160 | 141/141 | 141/160 | 141/141 | none | 138/141 | 138/160 | 7.4 / 6.0 |
| v19_4_startup@c3_3200k | 148/160 | 145/148 | 146/160 | 141/146 | gyro 2, tilt (Pi rule) 2, broke 1 | 141/146 | 141/160 | 7.5 / 6.3 |

Left / right foot (nominal, completed walks, medians; physical sides):

| model | stance share L / R | step length L / R (mm) | swing lift L / R (mm) | stance slip L / R (mm/s) |
|---|---|---|---|---|
| v19_sess_w6000k | 0.590 / 0.596 | 20.5 / 23.5 | 13.7 / 14.7 | 23.9 / 25.0 |
| v19.2_straiter_sym@3000k | 0.588 / 0.594 | 20.1 / 26.4 | 13.5 / 13.7 | 24.0 / 24.3 |
| v19_4_startup@c3_3200k | 0.586 / 0.596 | 22.0 / 26.5 | 13.4 / 14.6 | 25.9 / 26.6 |

Stress by condition (failures / 40, falls in brackets; sideways signed mean, + = left):

| model | grip_x0.8 | delay_+20ms | imu_roll_+2 | imu_roll_-2 | imu_pitch_+2 |
|---|---|---|---|---|---|
| v19_sess_w6000k | 5 (0); 2.1 cm; heading 2, tilt (Pi rule) 2, gyro 1 | 11 (0); 1.8 cm; tilt (Pi rule) 6, heading 3, gyro 2 | 2 (0); -0.1 cm; heading 1, gyro 1 | 6 (0); 5.8 cm; tilt (Pi rule) 4, heading 2 | 3 (0); 2.8 cm; tilt (Pi rule) 2, heading 1 |
| v19.2_straiter_sym@3000k | 3 (0); 2.6 cm; heading 2, gyro 1 | 9 (0); 1.2 cm; tilt (Pi rule) 4, heading 4, gyro 1 | 4 (0); 0.4 cm; heading 2, gyro 2 | 3 (0); 9.0 cm; heading 2, gyro 1 | 2 (0); 5.1 cm; heading 2 |
| v19_4_startup@c3_3200k | 5 (0); 3.7 cm; heading 2, gyro 2, tilt (Pi rule) 1 | 8 (0); 3.0 cm; tilt (Pi rule) 4, heading 3, gyro 1 | 3 (0); 3.1 cm; heading 2, gyro 1 | 4 (0); 7.3 cm; heading 2, gyro 2 | 2 (0); 5.3 cm; heading 2 |

**Tenfold fall target**: reference falls 0/360, child 0/360 (nominal + stress). A tenfold reduction cannot be established: the reference has fewer than 10 falls on these seeds, so only the observed counts are reported.

**A/B rule (v19_4_startup@c3_3200k vs v19_sess_w6000k)**: NOT earned: sideways offset not reduced (8.2 vs 7.9 cm).

vs its branch parent v19.2_straiter_sym@3000k: does not pass the same rule: sideways offset not reduced (8.2 vs 6.5 cm).

## What improved, what regressed

- **v13_3_robust@c3_4000k**: nominal failures 7 (ref 7, branch parent 4); stress failures 5 (ref 37, parent 3); falls 0 (ref 0, parent 0); distance 0.720 m (ref 0.701, parent 0.712); abs sideways 3.9 cm (ref 5.5, parent 4.1); time > 13° est. 0.29 s (ref 0.84, parent 0.21).
- **v19_4_startup@c3_3200k**: nominal failures 12 (ref 15, branch parent 19); stress failures 22 (ref 27, parent 21); falls 0 (ref 0, parent 1); distance 0.995 m (ref 0.883, parent 0.963); abs sideways 8.2 cm (ref 7.9, parent 6.5); full sessions 141/160 (ref 139, parent 138).

## Recommendation

- **v13_3_robust@c3_4000k earned a physical A/B test** against its reference parent (alternate A/B trials, same floor, same Pi limits). It needs a Pi export first (Mac exporter, as for the Columbia presets).
- For the other family keep the existing reference.
- v19.3_str_faster stays reserved for the dedicated speed campaign.

## Checkpoints and hashes

- v13 selected child **v13_3_robust@c3_4000k**: `experiments/campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip` sha256 `0b9c01c15033353ba2451661f052b641c3d4ac73cd57a73a265f6b03c77ba837`; normaliser `c3_4000k_vecnormalize.pkl` sha256 `387b7e2349effa83eeae0a33ac82af24cf96fdc597c8449d246c7de27071db60`
- v13 v13_cl_str_4000k: `experiments/walk_v13_2/parent/checkpoint_4000k.zip` sha256 `e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed`
- v13 v13.2_strait_improved@7000k: `experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip` sha256 `497b3220071ae72f413f0dbe7e61d2ff5a0333e105a0640aac830217029ceb80`
- v13 all checkpoints: `experiments/campaign_20261209/runs/v13_3_robust/checkpoints/` (+ `final/`), each with its `_vecnormalize.pkl`; resumable.
- v19 selected child **v19_4_startup@c3_3200k**: `experiments/campaign_20261209/runs/v19_4_startup/checkpoints/c3_3200k.zip` sha256 `ad5bfeff0171398344a3dc63426900aa51885f2506cf3d79448f8be3ef44d635`; normaliser `c3_3200k_vecnormalize.pkl` sha256 `7728030e9ea035affc3ef8cd15f3f5b02978348c3dae9de107e15ece810298b2`
- v19 v19_sess_w6000k: `experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip` sha256 `47d55dc16d6df01b0ea9861289f97079515541290cb22cb42a73b2556f613fa2`
- v19 v19.2_straiter_sym@3000k: `experiments/walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k.zip` sha256 `ff64fb52883b5fc54664b69803cd13e4b68a3749b81879c6406a9acda08b9979`
- v19 all checkpoints: `experiments/campaign_20261209/runs/v19_4_startup/checkpoints/` (+ `final/`), each with its `_vecnormalize.pkl`; resumable.

Nothing in this campaign touched the Pi, the Columbia presets or archive, the parents, or Gemini's default. Raw rows: `experiments/campaign_20261209/results/`.
