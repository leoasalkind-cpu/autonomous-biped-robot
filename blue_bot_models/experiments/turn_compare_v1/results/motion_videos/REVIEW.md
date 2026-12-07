# Joint-motion video review: A1, scripted B, scripted C (simulation only)

Times are seconds after the turn command (t = 0). Every candidate runs the same two cases (`results/motion_cases.json`):

- **NOMINAL:** nominal cell, CMP_DEV seed 300000500, settled HOLD_HOME start, turn_left 15°.
- **DIFFICULT:** high-grip cell, CMP_DEV seed 300003701, turn_left 15°. This was the hardest of a fixed pool of 40 development cases: all three candidates end in a protective stop here. The difficult videos end with a quarter-speed replay from 1 s before the first sign of trouble.

## How "first sign of trouble" is found
These six warning signals are watched; each threshold sits well below the matching protective stop:

| warning | threshold | protective stop it precedes |
|---|---|---|
| joint tracking error | > 6° | stall stop: 6° held for 0.6 s |
| body tilt | > 5° | 15° |
| body rotation rate | > 1.5 rad/s | 3 rad/s |
| heading off the commanded heading | > 10° | 20° |
| foot slip speed | > 50 mm/s | (none) |
| both feet unloaded | any | (none) |

- **For a failure:** I walk back from the protective stop through the unbroken run of warnings leading into it, allowing gaps of up to 0.1 s. The run's start is the first sign of trouble, and the order lists when each signal first crossed inside that run.
- **For a success:** only warnings held for at least 0.2 s are listed, as watch items.

## Difficult case (high grip, seed 300003701, turn_left 15°)

### A1 (`tip_pilot_3003k`): protective stop on tilt at 1.96 s
The pivot (0–1.12 s) turns the body about 10° without incident. The trouble starts in the reset step that brings the feet home:

| t (s) | what happened |
|---|---|
| **1.42** | **First signal: right hip pitch tracking error > 6°.** The servo falls behind its swing command 80 ms before the right foot lifts (1.50). |
| 1.50 / 1.64 | right foot lift / touchdown |
| 1.76 | body rotation rate > 1.5 rad/s, as the left foot lifts (1.78) |
| 1.82 | heading > 10° off the commanded heading |
| 1.86 | body tilt > 5° |
| 1.92 | foot slip > 50 mm/s; the amplitude fade (braking) begins |
| 1.96 | right foot lifts again; **protective stop (tilt)** |

**What changed first:** a joint servo (right hip pitch) losing its target at the start of the reset swing, 0.54 s before the stop. Body rotation, heading, tilt and slip all follow it.

### Scripted B (arc R 20 cm) and scripted C (arc R 30 cm): protective stop on rotation rate at 0.80 s
**B and C are identical through the failure.** The 80 mm heading lead caps the steering target at the full 15° from the first tick for both radii (80 mm / R is 23° for B and 15.3° for C). So until 0.8 s both receive exactly the same command.

| t (s) | what happened |
|---|---|
| **0.00** | **The steering target steps to 15°** and the guard heading to 8°: the walker is given a 15° heading error at its first step. |
| 0.20 / 0.32 | left foot lift / touchdown |
| **0.36** | **First measured signal: left hip roll tracking error > 6°.** |
| 0.38 / 0.54 | right foot lift / touchdown |
| 0.56 | foot slip > 50 mm/s |
| 0.60 | body rotation rate > 1.5 rad/s, as the left foot lifts |
| 0.68 | body tilt > 5° |
| 0.80 | **protective stop (rotation rate)** |

**What changed first:** the command. The 15° step in the walker's heading input at t = 0 comes before any measured warning. The first measured signal is the left hip roll falling behind its target at 0.36 s, just after the first touchdown. Slip, then rotation, then tilt follow.

This matches the DEV finding that the scripted arc's protective stops happen right after the walking start. It points to the heading-lead start as a Phase 2 candidate change for B/C.

## Nominal case (nominal cell, seed 300000500, turn_left 15°)
All three reach HOLD_HOME:

| | result | warnings |
|---|---|---|
| A1 | HOLD_HOME at 6.1 s, heading error −0.3° | none sustained |
| scripted B | HOLD_HOME at 2.7 s, heading error −4.5°, endpoint error 10 mm | tilt > 5° held from 0.74 s during the walk (watch item, no failure) |
| scripted C | HOLD_HOME at 3.4 s, heading error −2.6°, endpoint error 16 mm | same tilt watch item from 0.74 s |

## Reading the joint panels
- **Units and frames.** Joint angles are in degrees, in each servo's own frame: the true angle minus that servo's zero offset, which is what the servo is trying to match to its target.
- **Standing gap.** The steady 1–3° gap while standing still is the servo deflecting under body weight, not a tracking failure.
- **Sides.** Panels are labelled by physical leg side. In the MJCF model the chain named `left_*` is the physical right leg.

## Files
Each `<cand>_<case>/` folder holds:
- the video (`.mp4`);
- the synchronized traces (`_trace.csv`, one row per 20 ms tick): 8 final targets, received targets, joint angles in servo and true frames, tracking errors, commanded heading, steering target and actual heading, torso position, foot loads and thresholds, slip, tilt, body rate, and the events on each tick;
- `review.json`: outcome, event timeline and trouble order.
