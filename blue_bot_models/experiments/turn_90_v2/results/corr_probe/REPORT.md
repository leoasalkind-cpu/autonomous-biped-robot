# One corrective pivot after the arc stop: frozen c91_0k (simulation only, evaluation only)

**Setup:**
- Nothing was trained. The policies (c91_0k for the arc, p90_0k for the pivot) and every protective limit are unchanged.
- The current braking, 1.0 s step-in-place and fade are kept.
- The existing hardware profile is used, and the trigger uses only the Pi's heading estimate (the BNO055 fused-heading model).
- T90_FINAL was not read.
- Seeds:
  - Step 1: T91_DEV offset 700, 10 seeds per cell at ±90°.
  - Steps 2–3: T91_DEV offset 800, 20 seeds per cell at ±90° and 10 at ±45° and ±15°.
  - Both blocks are fresh, booked in the ledger, and matched across every mode.
- Code: `t91/corr_probe.py`, `t91/corr_videos.py`.

**The correction**, built from frozen parts:
1. The arc runs until its own settle test passes; this is where the baseline would declare HOLD_HOME.
2. The robot waits 1.0 s on the stand controller.
3. **Trigger:** at the end of the wait, every 0.1 s average of the estimated error over the last 0.5 s must be outside ±3°, all on the same side.
4. If it triggers, the robot issues **one** correction command equal to minus the mean estimated error (capped at 12°) to the turn_90_v1 P90 pivot controller, started on the current pose.
5. HOLD_HOME is declared, and the scan and scored 5 s hold start, only after the pivot has settled, or right after the wait if no trigger fired.
6. A protective stop ends the episode, and nothing moves after HOLD_HOME.
7. The correction is logged as an internal event, so it does not count as a second motion command.

The baseline mode reproduces c91_0k exactly.

## 1. Smallest reliable pivot
Requests of ±2°, ±4° and ±6° were made from 100 actual post-arc stopping poses; 15 arcs had already stopped protectively. True rotation is in degrees toward the commanded direction. Plot: `pivot_requested_vs_achieved.png`, split by physics condition and turn direction.

| Request | n | Achieved, median (p10–p90) | \|achieved − requested\| p90 | Wrong way | Stops | Extra torso displacement, median | Slide from final touchdown, median | Pivot time, median |
|---|---|---|---|---|---|---|---|---|
| +2° | 85 | 2.19 (1.24–2.93) | 1.15° | 0 | 0 | 17 mm | 4.7 mm | 6.6 s |
| +4° | 85 | 4.16 (3.17–4.88) | 1.04° | 0 | 0 | 19 mm | 4.4 mm | 6.6 s |
| +6° | 85 | 6.05 (5.02–7.03) | 1.15° | 0 | 0 | 24 mm | 4.8 mm | 6.9 s |
| −2° | 85 | −1.90 (−2.85 to −0.94) | 1.12° | 0 | 0 | 16 mm | 4.7 mm | 4.3 s |
| −4° | 85 | −4.06 (−4.72 to −2.99) | 1.07° | 0 | 1 (tilt) | 15 mm | 4.7 mm | 6.6 s |
| −6° | 85 | −5.99 (−6.92 to −5.15) | 1.00° | 0 | 0 | 21 mm | 4.3 mm | 6.7 s |

- Left and right turns agree within 0.3° at every size.
- **Repeatability check, fixed beforehand:** for 4° and 6° in both directions, the p90 residual must be at most 2.0°, wrong-way motion at most 5 %, and stops at most 3 %. **It passed**, so step 2 went ahead.

## 2–3. Baseline vs waiting vs waiting plus one pivot (matched)
Every scored attempt is counted, including early stops: 192 scored at ±90° and 98 at each of ±45° and ±15°. "Time" runs from the command to the end of the 5 s still hold.

| | Baseline | Wait 1 s (no pivot) | Wait + one pivot |
|---|---|---|---|
| **±90° success, L / R** | 46 / 42 (**88**) | 50 / 48 (98) | 60 / 59 (**119**) |
| ±90° protective stops | 41 | 41 | 41 |
| ±90° heading misses / hold failures | 42 / 21 | 44 / 9 | 18 / 14 |
| ±90° \|true final error\|, median / p95 | 1.98 / 6.01° | 2.03 / 6.22° | **1.46 / 3.54°** |
| ±90° slide from touchdown, median / p90 | 3.89 / 10.7 mm | 3.91 / 10.7 mm | 3.99 / 11.1 mm |
| ±90° displacement / endpoint error, median | 305 / 158 mm | 305 / 159 mm | 304 / 160 mm |
| ±90° time, median / p95 | 15.8 / 17.1 s | 16.8 / 18.1 s | 16.9 / **28.7** s |
| 45° success / stops | 47 / 12 | 55 / 12 | **73 / 16** |
| 15° success / stops | 51 / 10 | 56 / 10 | **76 / 11** |

**Paired, ±90°:**
- **Baseline → wait:** 12 gained (all hold failures that passed because the scored window starts 1 s later), 2 lost. Waiting alone is a scoring-window effect, not a better landing: slide from touchdown is unchanged.
- **Wait → wait + pivot: 20 heading misses became full successes, and 0 successes were lost** (21 gained in total).
  - 6 misses became hold failures: the heading was fixed, but the pivot's feet then slid more than 3 mm.
- **Baseline → wait + pivot:** 33 gained, 2 lost (one-sided p < 1e-7). The 2 losses come from the waiting, not the pivot.

**Triggered pivots:**
- 29 at ±90°, 29 at 45° and 24 at 15°, out of 388 scored attempts.
- **No triggered turn ended outside ±3°.** The median residual true error was 0.62°.
- **Every remaining ±90° miss (18) was untriggered:** the Pi estimate sat inside ±3° (|est| 1.4–3.1°) while the true error was 3.1–4.5°. That is the sensing floor (about 1° SD), not the pivot.
- **False triggers** (true error inside ±3° but estimate outside): 3 at ±90° and 2 at 45°. One of them cost a success at −45° (hold failure after the pivot).

**Costs:**
- **5 protective stops caused by pivots**, all tilt and all at 45° or 15° (none at ±90°): rand +7.7°, grip_high −5.9° / +5.5° / +3.6°, stiff_slow +3.4°. That is 6 % of triggered pivots.
  - In step 1 the rate was 1 in 510. The difference is the 45° and 15° stopping poses and the larger multi-step pivots.
- **Time:** a triggered turn takes a **median 9.2 s longer** than waiting alone (p90 17.7 s), because the pivot controller paces steps against its 4°/s guard.
  - Time to complete the scan: about 26 s median at ±90° for triggered turns, against 16.8 s.
- **Slide:** 7 slide hold failures after pivots at ±90°.
- **Endpoint:** no change.

## 4. Videos
See `videos/<case>/`. Blue is wait only and orange is wait + pivot; the two are identical up to the trigger. The heading panel shows the estimated heading (dotted) and the true heading (solid). Marks: braking (purple), final touchdown (teal), **trigger (magenta)**, HOLD_HOME (green), stop (red). There is a quarter-speed replay around the trigger. CSVs use the `pi_*` / `sim_*` convention.

| Case | Episode | Outcomes (wait → pivot) | Watch | What happens |
|---|---|---|---|---|
| `helped` | grip_high, 700003806, right 90° | heading miss −4.5° → success +0.1° | **t = 13.1 s** | The estimate holds at −5.5° through the 1 s wait; the pivot asked for 5.45° and delivered 4.65°, and the turn ends 0.1° from the target. |
| `hurt` | grip_high, 700003800, left 45° | heading miss −5.5° → protective stop (tilt) | **t = 9.0 s** | A 5.5° correction grows into about 10 s of repeated pivot steps that overshoot (13.7° turned) and oscillate around the target until the tilt limit trips. |

## Recommendation: adopt, with two guards
**Adopt** the single corrective pivot as the next controller candidate, but only for confirmation on a fresh block, with two guards:
1. **Cap the correction at one pivot step.** The harm comes from the pivot controller continuing to step until it is within 1°; every pivot stop and the long tail in time come from multi-step pivots.
2. **Accept the time cost or cap it.** Triggered turns take about 9 s longer.

**Why:**
- It is the first change in this line of work that **reduces heading error rather than moving the scoring window**. ±90° p95 error falls from 6.0° to 3.5°.
- 20 of the 44 ±90° heading misses under wait-only are fixed, with zero successes lost.
- Smaller angles improve rather than regress: 15° goes from 51 to 76 of 98, and 45° from 47 to 73.
- The remaining misses are below what the Pi can sense.

**What not to do:** don't adopt waiting alone. Its +10 comes from the scored window, not from accuracy.

## Corrections (after the one-step comparison, `results/corr_onestep/REPORT.md`)
- **Step 1 measured the whole multi-step pivot, not one physical step.** The ~1° accuracy came from repeated steps. A single physical pivot delivers a median 63 % of the request (fresh block, ±90°).
- **"Every pivot stop came from multi-step pivots" was wrong.** Here, the rand +7.7° stop tripped 2.18 s after the trigger, inside the first pivot. On the fresh block, 3 of multi's 4 stops at ±90° were first-pivot stops. A one-step cap does not prevent those.
- **The "cap at one pivot step" guard was tested and failed its frozen rules:** 253 vs 267 of 392 at ±90° against multi. It is withdrawn. The multi-step correction remains the candidate.
