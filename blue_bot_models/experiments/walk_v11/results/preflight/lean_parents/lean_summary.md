# Forward-pitch allowance study (simulation only; the Pi and the reference evaluation keep 15.0 deg)

Forward-pitch allowance (EVALUATION ONLY; the deployed Pi limits and the reference evaluation stay at 15.0 deg total tilt): episodes re-run with the total-tilt stop replaced by a forward-only allowance (forward pitch up to allow_deg while roll stays within the reference 15 deg and total tilt within allow_deg); every event where the reference would have tripped (total tilt > 15 deg) is classified at that tick as SETTLING (the swing foot has landed ahead of the own hip within settle_window_s and pitch rate is falling) or GROWING (lunge / toe catch: pitch rate still rising or the swing foot touching inside its window), then followed for follow_s: STEP = another alternating load-bearing touchdown ahead and tilt back under 15 deg; FALL = tilt > fall_deg or torso height < fall_height_frac x start; SIDE = roll beyond 15 deg first; STOP = another protective stop (relaxed tilt, heading, gyro); NONE = none of these by the end of the window.

| policy | episodes with a 15 deg crossing | events | settling | growing (toe catch / lunge) | sideways | completes 20 s at 15 / 18 / 20 / 22 deg |
|---|---|---|---|---|---|---|
| V9-B 6500k (natural) | 3 / 80 | 6 | 0 | 6 (0 / 6) | 0 | 0.96 / 0.96 / 0.96 / 0.96 |
| V9-B 6500k (pushed) | 47 / 80 | 53 | 8 | 37 (0 / 37) | 1 | 0.38 / 0.44 / 0.46 / 0.49 |
| V10-B 6000k (natural) | 3 / 80 | 7 | 0 | 6 (0 / 6) | 1 | 0.93 / 0.93 / 0.93 / 0.93 |
| V10-B 6000k (pushed) | 44 / 80 | 52 | 4 | 41 (3 / 38) | 3 | 0.34 / 0.41 / 0.42 / 0.44 |

Outcome after each event (STEP = another controlled forward step and tilt back under 15 deg; FALL; SIDE = sideways tip; STOP = emergency stop; NONE):

| policy | allowance | settling: step / fall / side / stop / none | growing: step / fall / side / stop / none |
|---|---|---|---|
| V9-B 6500k (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9-B 6500k (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9-B 6500k (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9-B 6500k (pushed) | 18 deg | 2 / 0 / 0 / 6 / 0 | 5 / 0 / 0 / 29 / 3 |
| V9-B 6500k (pushed) | 20 deg | 2 / 0 / 0 / 5 / 1 | 8 / 0 / 0 / 25 / 4 |
| V9-B 6500k (pushed) | 22 deg | 2 / 0 / 0 / 5 / 1 | 10 / 0 / 0 / 22 / 5 |
| V10-B 6000k (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10-B 6000k (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10-B 6000k (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10-B 6000k (pushed) | 18 deg | 0 / 0 / 0 / 4 / 0 | 7 / 0 / 0 / 30 / 4 |
| V10-B 6000k (pushed) | 20 deg | 0 / 0 / 0 / 4 / 0 | 11 / 0 / 0 / 26 / 4 |
| V10-B 6000k (pushed) | 22 deg | 0 / 0 / 0 / 4 / 0 | 12 / 0 / 0 / 24 / 5 |
