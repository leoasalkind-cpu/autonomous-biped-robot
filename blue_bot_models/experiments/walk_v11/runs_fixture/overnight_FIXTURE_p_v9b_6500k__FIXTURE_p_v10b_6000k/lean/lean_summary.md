# Forward-pitch allowance study (simulation only; the Pi and the reference evaluation keep 15.0 deg)

Forward-pitch allowance (EVALUATION ONLY; the deployed Pi limits and the reference evaluation stay at 15.0 deg total tilt): episodes re-run with the total-tilt stop replaced by a forward-only allowance (forward pitch up to allow_deg while roll stays within the reference 15 deg and total tilt within allow_deg); every event where the reference would have tripped (total tilt > 15 deg) is classified at that tick as SETTLING (the swing foot has landed ahead of the own hip within settle_window_s and pitch rate is falling) or GROWING (lunge / toe catch: pitch rate still rising or the swing foot touching inside its window), then followed for follow_s: STEP = another alternating load-bearing touchdown ahead and tilt back under 15 deg; FALL = tilt > fall_deg or torso height < fall_height_frac x start; SIDE = roll beyond 15 deg first; STOP = another protective stop (relaxed tilt, heading, gyro); NONE = none of these by the end of the window.

| policy | episodes with a 15 deg crossing | events | settling | growing (toe catch / lunge) | sideways | completes 20 s at 15 / 18 / 20 / 22 deg |
|---|---|---|---|---|---|---|
| V9B:parent (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V9B:parent (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V9B:C1 (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V9B:C1 (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V9B:C2 (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V9B:C2 (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V10B:parent (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V10B:parent (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 0.50 / 0.50 / 0.50 / 0.50 |
| V10B:C1 (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V10B:C1 (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 0.50 / 0.50 / 0.50 / 0.50 |
| V10B:C2 (natural) | 0 / 6 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |
| V10B:C2 (pushed) | 0 / 2 | 0 | 0 | 0 (0 / 0) | 0 | 1.00 / 1.00 / 1.00 / 1.00 |

Outcome after each event (STEP = another controlled forward step and tilt back under 15 deg; FALL; SIDE = sideways tip; STOP = emergency stop; NONE):

| policy | allowance | settling: step / fall / side / stop / none | growing: step / fall / side / stop / none |
|---|---|---|---|
| V9B:parent (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:parent (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:parent (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:parent (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:parent (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:parent (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C1 (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V9B:C2 (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:parent (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C1 (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (pushed) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (pushed) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (pushed) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
