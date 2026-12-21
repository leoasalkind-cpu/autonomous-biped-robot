# Night 12-17: running teacher A7 + two students (simulation only)

User before sleeping (~01:35): keep 45 cm/s or go 50-60? decide; restart the two models for a 10 h night; check after 1 h that nothing
is broken, then every 3 h for corrections / improvements; run it all.

Decision: 45 cm/s (teacher A7). A7 already peaks at 5.85 rad/s (the servos' top speed) and its 51 ms flight is the longest the simulated
push-off allows (best two-leg jump 0.26 m/s); 50-60 cm/s would need a shorter, choppier stride with less knee fold (less like the photo),
joints the student cannot follow. The student's speed target still rises above the teacher while it keeps up.

| run | what | start -> deadline | PID |
|---|---|---|---|
| V122 | brand-new student (random weights), A7 as its reference (residual 0.25), knee to 85 deg in sim, soft Pi step cost from 6.0 deg, gyro stop 6 -> 3 rad/s curriculum, speed target from 43 cm/s up | 01:37 -> 11:37 | 29576 (morning script 29578) |
| V123 | V113 w1 Pi stack (frozen base + learner k8 0.5) + IM_REF imitation of A7's shape on its 0.51 s clock (shape corr 0.96, centred on V113's posture, knee capped 64.8), V113's speed pay | 01:38 -> 11:37 | 29631 |

Stopped for this: V120 (teacher B; 2M/4M/6M checkpoints kept, 44 % full runs at 7.3M) and V121 (g0_2058k kept).
Reviews: ~02:40 (health), then ~05:40, ~08:40, final after 11:37.

## 02:40 health check (1 h)

- Both trainers alive, logging, checkpoints written (V122 every 2M; V123 every 1M), no errors.
- V122 (6.5M steps, ~1700 sps): episode length 0.27 -> 4.3 s, full 10 s runs 0 -> 25 %, speed 35-37 cm/s (target 43), joint error vs A7
  5.3 deg, expert flight ticks with both feet up 10 %, Pi step-limit ticks 0. Gyro stop still 6 rad/s (tightens at >= 40 % full runs).
  Stops ~1/3 each: broke (impact > 3 body weights / overspeed under load), gyro, tilt.
- V123 (3.1M, ~840 sps): completion .30-.52 (noisy, as V113), v_ss 22.7 cm/s, imitation joint error flat at 11 deg rms (0.193 rad),
  swing knee unchanged (23 deg): the Pi-stack learner (+-7 deg) has not moved toward A7 yet. Decide at 05:40 (stronger W_IQ?).
- No changes.

## 05:40 and 08:40 reviews: MISSED

The 05:40 waiter fired on time but I was not running again until the user's message at ~10:18, so neither 3-hour review happened and no
corrections were made between 02:40 and 10:18. Both trainers ran untouched the whole time (no crash).

## 10:20 status + videos (user: "what is the status? show me videos of the new models running")

- V122 (53.8M steps): the gyro curriculum ran by itself (6 -> 5.5 -> 5.0 at 24M, 4.5 at 39M, 4.0 at 47M); speed target never raised
  (it waits for >= 40 % full runs). Training rows: 44-46 cm/s, 30-35 % full 10 s runs at gyro 4.0, joint error vs A7 5.3-5.5 deg,
  Pi step-limit ticks 0, both-feet-up share 6-7 % of ticks (A7: 14.5 %), expert flight ticks matched ~10 %. Stops: gyro ~55 %, broke ~35 %.
- V122 52000k videos (student_video_v120.py, 6 attempts, deterministic):
  * real Pi gyro stop 3 rad/s: 0 / 6 full; longest 1.18 s (49 cm). Every attempt hits the gyro stop within ~1 s.
  * gyro 4.0 (its training level, RELAXED, labelled): 3 / 6 full 10 s (42-54 cm/s, 4.1-5.3 m), 2 stopped at 7.0 / 7.6 s, 1 broke at once.
    Joints track A7 closely (knee 3-80 deg, hip -60..+15), but flight matched ~0: a fast run-shaped stride without a clear both-feet-up phase.
  * 24000k at gyro 3: 0 / 6, longest 0.56 s.
- V123 (26.1M): no progress toward A7. v_ss fell 22.9 -> 18.0 cm/s, imitation joint error 0.19 -> 0.205 rad, knee 23 -> 27 deg, flight 0.
  Video (straight_line layout, rug, cmd 0.04, held-out start 86500011): V113 w1 parent 21.8 cm/s 6.36 m / 30 s, V123 4000k 22.6 cm/s
  6.58 m, V123 26000k 18.6 cm/s 5.51 m; all three complete; same gait (stride 110 / 114 / 96 mm, lift 12 / 12 / 11 mm).
- Tool fixes (backups in code_before/): student_video_v120.py ghost was hard-coded to teacher B -> now the run's own teacher (V120_EXPERT);
  optional V120_VIDEO_GYRO (diagnostic, labelled on the title card; default = the Pi's 3 rad/s). straight_line_videos.py: optional
  per-video walk command 'cmd' (default unchanged 0.025). New video_v123.py.
- Videos copied to ~/Desktop/BlueBot_night_videos_20261217_1030/.
- No training changes with ~75 min left.

## 11:25 V122 52000k floor-test package (user: "give me the command to run a floor test for v122 52000k"; safeties: "i dont care")

- Knee recording (pi_tools/knee_limit_recorder.py, file ~/Desktop/BlueBot_knee_limits_20261217/knee_limits_20261217_110626.json):
  left 104.2 deg, right 113.0 deg by hand (proposed usable -3 deg: 101.2 / 110.0); Pi limit today 67.7.
- V122 is deployable on the Pi pipeline: actor = first 106 inputs (ActorMask; privileged 31 masked), same obs layout. Differences from
  the walkers: reference = A7 table at phase + 80 ms, 0.7 s clock, knee 85 deg, obs ref_amp 1.0 (shared cfg 0.7325), command 0.05 as a step.
- pi_v122/: export_v122.py (bundle), pi/bluebot_deploy/table_ref.py, build_launcher.py -> pi/ppo_run_v122.py (to_pi_v2 launcher + asserted
  patches; ONLY table walkers; switches --no-gyro/tilt/heading/jump/stall-stop, --no-motion-stops; default ON), install_v122.sh (add-only,
  refuses if the Pi launcher / core modules differ from the 12-10 versions), test_v122_vs_sim.py 4/4 PASS (obs 0, action 3e-7, targets 0).
- Start phase sweep (sweep_phase0.py, 40 standing starts per phase, randomization on, gyro off): best 0.05 -> 11/40 full 10 s (28 %);
  most failures in the first second (tilt > 30 / hard impact) from the home-to-cycle jump.
- Mac fake-bus runs: rehearsal, floor, floor --hold-for-lowering: complete, knees reach 85, command step 0.05, phase0 0.05, torque off read back.
- Desktop: ~/Desktop/BlueBot_V122_floor_test_20261217/ (zip 2f73b00f, COMMANDS_V122.md). Nothing sent to the Pi.
- 11:40 Pi install REFUSED r1 (correct): the Pi's ppo_suspended_test.py is newer than to_pi_v2 (12-13/14: tethered mode, static forward
  tilt 15, IMU-gap fix, sys snapshot; floor_limits gyro 4.0, heading 40/80, forward tilt 20). Copied read-only to pi_v122/pi_snapshot_20261217
  (launcher sha eb723fc9 + bluebot_deploy + floor_limits + motor_test); core modules controller/actor/servo_map/motor/safety unchanged.
  Rebuilt ppo_run_v122.py on it (all patches applied), install check updated; fake rehearsal + floor --hold-for-lowering PASS on a copy of
  the Pi's code; parity 4/4. Package r2 ~/Desktop/BlueBot_V122_floor_test_20261217/bluebot_v122_run_20261217_r2.zip (sha ea6df5fe);
  r1 moved to superseded_r1_refused_by_pi/.
