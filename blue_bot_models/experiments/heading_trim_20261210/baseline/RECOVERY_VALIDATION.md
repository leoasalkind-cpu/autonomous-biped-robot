# Validating a recovery envelope (example: ID 1, right ankle)

A recovery envelope lets `ppo_suspended_test.py --home-only --recover` move a joint that is OUTSIDE its walking window
back to home. Until an entry in `recovery_limits.json` is validated, that joint can only be repositioned by hand.
The software already refuses any envelope beyond the calibrated mechanical range (raw limits ± 6 counts). For ID 1 that
floor is −27.3° (raw −25.9°); the proposed envelope is −27.0° … +19.0°.

Everything below is done with **servo power OFF** (switch open). No command sends torque.

1. **Read-only position check.** Suspend the robot. Start the read-only rehearsal plan, which never arms:
   `python3 ppo_suspended_test.py --home-only --recover` (no `--enable-motion`). It prints every joint's current
   angle and what recovery WOULD do or refuse.
2. **Hand sweep of the full path, worst case.** By hand, move ID 1 slowly from home (−12°) down to the envelope bound
   (−27°) and back three times, with:
   a. all other joints at home;
   b. the right knee at its walking extremes (+2° and +65°) and the right hip pitch at −61° / +77°.

   Each time, look for contact (shin, foot plate, horn, screw heads, cables), pinched wires, or a change in
   resistance. Re-read the angle at the end of each sweep with step 1 to confirm the bound reached.
3. **Decide independence.** If (b) shows no contact at any combination, the joint may be marked
   `"independent_of_other_joints": true`. If contact or doubt appears in (b), keep it `false`. Recovery then moves ID 1
   last, only after every other joint is inside its walking window.
4. **Torque margin (optional, recommended).** At −27°, check the servo horn and linkage for play or deformation. If
   the joint needs force to reach −27°, set `lo_deg` to the angle where it moves freely, never lower.
5. **Record it** in `recovery_limits.json` (Mac staging copy, then transfer):
   `"validated": true, "validated_by": "<name>", "validated_on": "YYYY-MM-DD", "method": "hand sweep, power off,
   conditions a+b, 3 cycles, no contact"`. Adjust `lo_deg` / `hi_deg` to what was actually verified.
6. **First powered recovery: suspended, at reduced speed.** Run `--home-only --recover --enable-motion --speed-dps 10`
   (recovery itself runs at 8°/s). Watch ID 1 and keep a hand on the power switch. The run aborts on more than 4° lag
   for 0.3 s, a stall, temperature (ID 1 stricter), voltage, IMU or communication faults, and on Ctrl+C.

Any mechanical change (horn re-seat, recalibration, new bracket) invalidates the entry: set `"validated": false`.

## ID 5 (left ankle, read −30.5°) and ID 4 (right hip roll, read −11.5°), 2026-11-21

**ID 5 numbers:** walking window −19.68° … +18.96° (unchanged). Calibrated mechanical end −29.52°. Hard software bound −30.96° (raw end − 6 counts). Proposed envelope −30.9° … +19.0°.

**ID 4 numbers:** walking window −11.28° … +64.08° (unchanged). Negative = INWARD, toward the left leg; the combined inward hip-roll cap is 14°. Calibrated mechanical end −16.56°. Proposed envelope −12.5° … +64.1°.

Do everything with **servo power OFF** and the robot **suspended** (feet free), so no weight presses on the ankles.

1. **Read without moving anything.** Run `python3 ppo_suspended_test.py --home-only --recover` (no `--enable-motion`). It prints both joints and "RECOVERY WOULD BE REFUSED: ... NOT validated". Note the exact angles.
2. **ID 5 end stop and spline.**
   - Without forcing, feel whether the ankle rests on its dorsiflexion end stop (shin tilted forward over the foot, toes up relative to the shin).
   - Move it by hand to −12° and back to the stop three times, watching the printed angle. It should return to about −30.5° at the stop, run smoothly, and stop on metal, not on a cable, horn screw or the shoe.
   - Spline check: hold the foot parallel to the shin, at the calibrated zero, and read the angle. If it is no longer about 0° (±1°), the horn has slipped. **Stop**: that needs recalibration, not recovery.
   - Repeat the sweep with the left knee bent (+45°) and straight (+5°). If there's no contact in either case, ID 5 may be marked independent; otherwise keep `false`.
3. **ID 4 inward clearance.**
   - At −11.5°, check the gap between the right and left thighs, the hip carriers and the torso covers (the covers are new). Leave the left hip roll where it is: that's the pose recovery will start from.
   - Move ID 4 slowly by hand from −12.5° to 0° and back twice, watching for contact or a cover catching.
   - If there's no contact with the left leg in its current pose, set `independent_of_other_joints: true`. ID 4 will then recover first, moving away from the other leg.
4. **Record** both entries in `recovery_limits.json`: `validated: true`, `validated_by`, `validated_on`, `method`. Set `lo_deg` to the angle actually reached without force, never lower than the bounds above.
5. **First powered recovery: suspended.** Run `--home-only --recover --enable-motion`. Recovery moves one joint at a time at 8°/s with the others held, then normal homing verifies all eight joints. It aborts on more than 4° of lag for 0.3 s, a stall (6° for 0.6 s), temperature, supply voltage, IMU staleness, communication loss, a timeout or Ctrl+C. Keep a hand on the servo power switch.
