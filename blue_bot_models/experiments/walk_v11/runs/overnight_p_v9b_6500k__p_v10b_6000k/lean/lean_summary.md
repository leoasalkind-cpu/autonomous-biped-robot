# Forward-pitch allowance study (simulation only; the Pi and the reference evaluation keep 15.0 deg)

Forward-pitch allowance (EVALUATION ONLY; the deployed Pi limits and the reference evaluation stay at 15.0 deg total tilt): episodes re-run with the total-tilt stop replaced by a forward-only allowance (forward pitch up to allow_deg while roll stays within the reference 15 deg and total tilt within allow_deg); every event where the reference would have tripped (total tilt > 15 deg) is classified at that tick as SETTLING (the swing foot has landed ahead of the own hip within settle_window_s and pitch rate is falling) or GROWING (lunge / toe catch: pitch rate still rising or the swing foot touching inside its window), then followed for follow_s: STEP = another alternating load-bearing touchdown ahead and tilt back under 15 deg; FALL = tilt > fall_deg or torso height < fall_height_frac x start; SIDE = roll beyond 15 deg first; STOP = another protective stop (relaxed tilt, heading, gyro); NONE = none of these by the end of the window.

| policy | episodes with a 15 deg crossing | events | settling | growing (toe catch / lunge) | sideways | completes 20 s at 15 / 18 / 20 / 22 deg |
|---|---|---|---|---|---|---|
| V9B:parent (natural) | 3 / 80 | 6 | 0 | 6 (0 / 6) | 0 | 0.96 / 0.96 / 0.96 / 0.96 |
| V9B:parent (pushed) | 47 / 80 | 53 | 8 | 37 (0 / 37) | 1 | 0.38 / 0.44 / 0.46 / 0.49 |
| V9B:C1 (natural) | 3 / 80 | 7 | 2 | 5 (0 / 5) | 0 | 0.95 / 0.97 / 0.97 / 0.97 |
| V9B:C1 (pushed) | 53 / 80 | 61 | 16 | 39 (3 / 36) | 2 | 0.30 / 0.45 / 0.49 / 0.51 |
| V9B:C2 (natural) | 3 / 80 | 10 | 0 | 10 (2 / 8) | 0 | 0.96 / 0.99 / 0.99 / 0.99 |
| V9B:C2 (pushed) | 54 / 80 | 66 | 13 | 53 (6 / 47) | 0 | 0.26 / 0.45 / 0.54 / 0.56 |
| V10B:parent (natural) | 3 / 80 | 7 | 0 | 6 (0 / 6) | 1 | 0.93 / 0.93 / 0.93 / 0.93 |
| V10B:parent (pushed) | 44 / 80 | 52 | 4 | 41 (3 / 38) | 3 | 0.34 / 0.41 / 0.42 / 0.44 |
| V10B:C1 (natural) | 1 / 80 | 4 | 0 | 4 (0 / 4) | 0 | 0.95 / 0.95 / 0.95 / 0.95 |
| V10B:C1 (pushed) | 51 / 80 | 60 | 12 | 43 (4 / 39) | 1 | 0.28 / 0.40 / 0.41 / 0.41 |
| V10B:C2 (natural) | 0 / 80 | 0 | 0 | 0 (0 / 0) | 0 | 0.96 / 0.96 / 0.96 / 0.96 |
| V10B:C2 (pushed) | 51 / 80 | 57 | 9 | 34 (10 / 24) | 0 | 0.26 / 0.30 / 0.33 / 0.35 |

Outcome after each event (STEP = another controlled forward step and tilt back under 15 deg; FALL; SIDE = sideways tip; STOP = emergency stop; NONE):

| policy | allowance | settling: step / fall / side / stop / none | growing: step / fall / side / stop / none |
|---|---|---|---|
| V9B:parent (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9B:parent (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9B:parent (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 2 / 0 / 0 / 3 / 1 |
| V9B:parent (pushed) | 18 deg | 2 / 0 / 0 / 6 / 0 | 5 / 0 / 0 / 29 / 3 |
| V9B:parent (pushed) | 20 deg | 2 / 0 / 0 / 5 / 1 | 8 / 0 / 0 / 25 / 4 |
| V9B:parent (pushed) | 22 deg | 2 / 0 / 0 / 5 / 1 | 10 / 0 / 0 / 22 / 5 |
| V9B:C1 (natural) | 18 deg | 2 / 0 / 0 / 0 / 0 | 3 / 0 / 0 / 2 / 0 |
| V9B:C1 (natural) | 20 deg | 2 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 1 / 0 |
| V9B:C1 (natural) | 22 deg | 2 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 1 / 0 |
| V9B:C1 (pushed) | 18 deg | 6 / 0 / 0 / 10 / 0 | 10 / 0 / 0 / 29 / 0 |
| V9B:C1 (pushed) | 20 deg | 9 / 0 / 0 / 7 / 0 | 14 / 0 / 1 / 24 / 0 |
| V9B:C1 (pushed) | 22 deg | 10 / 0 / 0 / 6 / 0 | 16 / 0 / 1 / 22 / 0 |
| V9B:C2 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 7 / 0 / 0 / 3 / 0 |
| V9B:C2 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 8 / 0 / 0 / 2 / 0 |
| V9B:C2 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 9 / 0 / 0 / 1 / 0 |
| V9B:C2 (pushed) | 18 deg | 4 / 0 / 0 / 9 / 0 | 20 / 0 / 0 / 33 / 0 |
| V9B:C2 (pushed) | 20 deg | 5 / 0 / 0 / 8 / 0 | 28 / 0 / 0 / 24 / 1 |
| V9B:C2 (pushed) | 22 deg | 5 / 0 / 0 / 8 / 0 | 33 / 0 / 0 / 18 / 2 |
| V10B:parent (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10B:parent (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10B:parent (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 2 / 0 |
| V10B:parent (pushed) | 18 deg | 0 / 0 / 0 / 4 / 0 | 7 / 0 / 0 / 30 / 4 |
| V10B:parent (pushed) | 20 deg | 0 / 0 / 0 / 4 / 0 | 11 / 0 / 0 / 26 / 4 |
| V10B:parent (pushed) | 22 deg | 0 / 0 / 0 / 4 / 0 | 12 / 0 / 0 / 24 / 5 |
| V10B:C1 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 3 / 0 / 0 / 1 / 0 |
| V10B:C1 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 3 / 0 / 0 / 1 / 0 |
| V10B:C1 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 3 / 0 / 0 / 1 / 0 |
| V10B:C1 (pushed) | 18 deg | 3 / 0 / 0 / 9 / 0 | 13 / 0 / 0 / 30 / 0 |
| V10B:C1 (pushed) | 20 deg | 4 / 0 / 0 / 8 / 0 | 15 / 0 / 0 / 28 / 0 |
| V10B:C1 (pushed) | 22 deg | 5 / 0 / 0 / 7 / 0 | 15 / 0 / 0 / 27 / 1 |
| V10B:C2 (natural) | 18 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (natural) | 20 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (natural) | 22 deg | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| V10B:C2 (pushed) | 18 deg | 0 / 0 / 1 / 8 / 0 | 7 / 0 / 0 / 27 / 0 |
| V10B:C2 (pushed) | 20 deg | 1 / 0 / 1 / 7 / 0 | 11 / 0 / 0 / 23 / 0 |
| V10B:C2 (pushed) | 22 deg | 2 / 0 / 1 / 6 / 0 | 13 / 0 / 0 / 21 / 0 |
