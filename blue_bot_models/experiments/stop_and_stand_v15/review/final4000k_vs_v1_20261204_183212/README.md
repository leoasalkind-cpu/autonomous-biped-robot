# V15 final checkpoint_4000k vs v1 scripted baseline — stop and hold clips

Simulation only. Re-renders of logged held-out FINAL-seed episodes from run s15_20261204 (existing checkpoints, no training). Each clip: TOP = the walker's own parent + stop_and_stand_v1 scripted stop (baseline), BOTTOM = V15 final checkpoint_4000k, identical seed / feet placement / grip / stop time. Panels: side | front | feet close-up. Red STOP box + timeline marker = Stop_and_Stand() command; green STANDING box + marker = v1 'standing' test met (hold starts, green band = hold). Feet panel during the hold: per-sole slide from hold start (mm, limit 5) and 0.5 s mean torso speed (mm/s, limit 10) - bar green under the limit, red over, black tick = limit, purple tick = running max - plus a top-view drift plot with the 5 mm circle. The result line (PASS / failed checks) appears in the last half-second. Every re-run reproduced its logged row exactly (success, command and standing times, extra steps, protective stop, max slide).

Episode choice (from the 96 logged stop episodes per policy): left- and right-swing stops are episodes where the FINAL checkpoint passed and the baseline stopped in the same swing phase; the failed hold is the FINAL failure (no protective stop) closest to that policy's median failed-hold slide and torso speed. Because the left/right picks are FINAL successes, they show its good side; on the full held-out set FINAL success is 12.5% (v13_straight) and 13.5% (v14_clearance) vs 18.8% / 16.7% for the baselines (see BlueBot_V15_stop_and_stand_review.zip).

## Clips

### v15_v13_straight — Left-swing stop (seed 18600006, v7_cad, normal grip μ 0.93, stop at 9.78 s)
`v15_v13_straight__left_swing_stop__seed18600006_v7_cad_normal.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_4000k | FAIL | left swing | 11.22 s | 1.44 s | 65 mm | 1 | 10.9 mm | 2.2 mm/s | foot_slide |
| bottom | v15_v13_straight final checkpoint_4000k | PASS | left swing | 11.24 s | 1.46 s | 67 mm | 2 | 2.7 mm | 9.8 mm/s | — |

### v15_v13_straight — Right-swing stop (seed 18600016, v7_cad, normal grip μ 1.00, stop at 11.11 s)
`v15_v13_straight__right_swing_stop__seed18600016_v7_cad_normal.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_4000k | FAIL | right swing | 12.80 s | 1.68 s | 85 mm | 2 | 9.5 mm | 2.8 mm/s | foot_slide |
| bottom | v15_v13_straight final checkpoint_4000k | PASS | right swing | 12.76 s | 1.64 s | 67 mm | 2 | 4.6 mm | 7.8 mm/s | — |

### v15_v13_straight — Representative failed hold (seed 18600010, v7_cad, low grip μ 0.41, stop at 3.96 s)
`v15_v13_straight__failed_hold__seed18600010_v7_cad_low.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_4000k | FAIL | right swing | 5.76 s | 1.78 s | 76 mm | 2 | 7.3 mm | 3.5 mm/s | foot_slide |
| bottom | v15_v13_straight final checkpoint_4000k | FAIL | right swing | 5.46 s | 1.48 s | 67 mm | 3 | 5.7 mm | 20.1 mm/s | foot_slide, low_body_speed |

### v15_v14_clearance — Left-swing stop (seed 18600006, v7_cad, normal grip μ 0.93, stop at 9.78 s)
`v15_v14_clearance__left_swing_stop__seed18600006_v7_cad_normal.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_2000k | FAIL | left swing | 11.22 s | 1.44 s | 64 mm | 2 | 10.0 mm | 2.2 mm/s | foot_slide |
| bottom | v15_v14_clearance final checkpoint_4000k | PASS | left swing | 11.74 s | 1.96 s | 83 mm | 2 | 2.7 mm | 9.4 mm/s | — |

### v15_v14_clearance — Right-swing stop (seed 18600020, v7_cad, low grip μ 0.47, stop at 4.42 s)
`v15_v14_clearance__right_swing_stop__seed18600020_v7_cad_low.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_2000k | PASS | right swing | 6.22 s | 1.78 s | 75 mm | 2 | 2.4 mm | 1.6 mm/s | — |
| bottom | v15_v14_clearance final checkpoint_4000k | PASS | right swing | 6.26 s | 1.82 s | 64 mm | 2 | 2.3 mm | 9.5 mm/s | — |

### v15_v14_clearance — Representative failed hold (seed 18600014, v7_cad, normal grip μ 0.97, stop at 4.12 s)
`v15_v14_clearance__failed_hold__seed18600014_v7_cad_normal.mp4`

| Row | Policy | Result | Stop phase | Standing at | Settle | Stop dist | Extra steps | Max sole slide (lim 5 mm) | Max torso speed (lim 10 mm/s) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| top | v1 scripted stop on parent checkpoint_2000k | FAIL | left swing | 5.82 s | 1.68 s | 71 mm | 2 | 8.6 mm | 3.3 mm/s | foot_slide |
| bottom | v15_v14_clearance final checkpoint_4000k | FAIL | left swing | 5.82 s | 1.68 s | 68 mm | 2 | 7.2 mm | 25.5 mm/s | foot_slide, low_body_speed |

## Files
- `*.mp4` - 1200 px wide, 30 fps, H.264, plays offline (open `index.html` or the MP4s directly)
- `*_hold_trace.csv` - every 20 ms controller tick for both policies: t, t minus stop, standing flag, left/right sole slide (mm), torso speed 0.5 s mean and instantaneous (mm/s)
- `*.json` - episode conditions, both policies' results and all success checks, reproduction check vs the logged row
- `render_v15_hold.py` - the script that produced this folder

Sole naming: left/right = the robot's physical feet (MJCF names are mirrored).
