# One-step vs multi-step corrective pivot vs wait only: frozen c91_0k (simulation only, evaluation only)

**Setup**
- Nothing was trained and nothing was deployed. The policies (c91_0k arc, p90_0k pivot) and all protective limits are unchanged. Hardware profile: the existing baseline. T90_FINAL was not read.
- **Seeds:** fresh T91_DEV offset 400, booked in the ledger. 40 seeds per physics cell at ±90°, 20 at ±45° and ±15°. Every version runs on the same (cell, seed, direction).
- **Scored attempts** (standable starts, stops included): 392 at ±90°, 194 at each of ±45° and ±15°.
- **Code:** `t91/corr_onestep.py`, `t91/corr_onestep_videos.py`. They reuse `t91/corr_probe.py`; no frozen file was edited.
- **Integrity:** the arc, wait and trigger are identical in all three versions. The trigger decision and the sensed error at the decision matched on every matched attempt (0 mismatches, 0 errors).

**Versions**
| | After the arc settles and the 1 s wait (trigger: estimate outside ±3° on the same side for the last 0.5 s) |
|---|---|
| **wait** | HOLD_HOME; never pivots |
| **multi** | the P90 pivot keeps stepping until within 1° (the version in `results/corr_probe`) |
| **one** | the same P90 pivot with its existing `max_steps` setting = 1: one pivot, its normal foot-return step cycle and quiet period, then settle and HOLD_HOME. No second pivot, whatever error remains. |

**Pass rules**, frozen before the first episode: `pass_rules.json` (sha256 `9d892cde…`, also stored in `compare.json`).

## Result at ±90° (primary)
| | Wait | Multi | One |
|---|---|---|---|
| **Success, L / R (total of 392)** | 117 / 106 (**223**) | 138 / 129 (**267**) | 131 / 122 (**253**) |
| Heading misses / hold failures (slide) | 99 / 16 (14) | 28 / 39 (38) | 58 / 24 (23) |
| Protective stops **before** the trigger | 54 | 54 | 54 |
| Protective stops **after** the trigger | 0 | 4 (tilt) | 3 (tilt) |
| \|true final error\|, median / p95 | 1.91 / 6.85° | 1.22 / 3.45° | 1.52 / 4.63° |
| Slide from final touchdown, median / p90 | 4.19 / 9.9 mm | 4.32 / 10.1 mm | 4.30 / 9.8 mm |
| Time from command to end of 5 s hold, median / p95 | 16.7 / 18.1 s | 16.9 / **31.7 s** | 16.9 / **21.6 s** |
| Time added to a triggered turn vs wait, median / p90 | – | 9.2 / 16.9 s | **4.1 / 4.2 s** |

**Triggers** (identical in multi and one: 93 at ±90°):

| | Attempts | Completed corrections | Protective stops | Outcome after trigger: success / miss / hold fail | Residual \|error\| > 3° |
|---|---|---|---|---|---|
| multi | 93 | 89 | 4 | 61 / 4 / 24 | 4 |
| one | 93 | 90 | 3 | 47 / 34 / 9 | 34 |

**Paired, ±90°** (gained / lost, one-sided sign test):
- **wait → multi: 50 / 6** (p = 5e-10). All 50 gains were heading misses that became successes. The 6 losses were successes that became slide hold failures.
- **wait → one: 36 / 6** (p = 1e-6). 36 heading misses became successes. All 6 losses were false triggers: the true error was within 3° but the estimate read 3.2–3.6°. 3 of them became heading misses, for example a pivot that took nominal +90° from −1.8° to +4.1°. The other 3 became slide hold failures.
- **multi → one: 5 / 19.** One loses 14 net successes against multi. 19 multi successes became one-step heading misses, because a single pivot left them outside 3°.

**Frozen rules at ±90°:**

| Rule | Result | |
|---|---|---|
| R1: beats wait (net ≥ 1, p ≤ 0.05) | 36 vs 6, p = 1e-6 | **pass** |
| R2: no worse than multi by more than 2 % of 392 (7.8) | 253 vs 267 (−14) | **FAIL** |
| R3: stops after trigger ≤ max(1, 3 % × 93 = 2.79) and ≤ multi | 3 (multi 4) | **FAIL** (by one stop) |
| R4: added time and p95 time ≤ multi | 4.1 vs 9.2 s; 21.6 vs 31.7 s | pass |
| R5: slide median ≤ wait + 1 mm | 4.30 vs 4.19 mm | pass |

→ **Do not enable the one-step correction for 90°.**

## Why one step falls short
1. **One physical pivot delivers about two-thirds of the request.** Achieved/requested at ±90°: median 0.63 (p10 0.09, p90 1.26); for requests above 7°, 0.45. As a result, 34 of 90 completed one-step corrections still end outside ±3°.
   - **Correction to the earlier report:** the step-1 "requested vs achieved" table in `results/corr_probe` measured the whole multi-step pivot, not a single physical step. Its 1° accuracy came from repeated steps.
2. **The cap does not remove the dangerous pivots: most of the tilt stops happen during the first pivot.**
   - **This block:** all 3 one-step stops, and 3 of multi's 4 stops at ±90°, trip 2.1–2.6 s after the trigger, inside the first pivot cycle (one cycle is about 2.56 s). The two versions are identical there.
   - **Earlier block** (`corr_probe`, offset 800): 4 of the 5 multi stops came on step 2 or later, but the rand +7.7° stop was a first-step stop. My earlier statement that every pivot stop came from multi-step pivots was wrong.
   - **Overall:** across both blocks multi had 10 stops after the trigger. 6 were first-step stops, and only the other 4 could a one-step cap have prevented.

## ±45° and ±15° (each evaluated separately)
| | 45° wait / multi / one | 15° wait / multi / one |
|---|---|---|
| Success (of 194) | 122 / 162 / 147 | 120 / 157 / 148 |
| Stops before trigger | 10 / 10 / 10 | 14 / 14 / 14 |
| Stops after trigger | – / **0** / **0** | – / **1** / **1** (same first-pivot stop) |
| Triggers: attempts / completed / stops | – / 52 / 52 / 0 | – / 52 / 51 / 1 |
| \|error\| median / p95 | 1.95 / 7.07 · 1.11 / 2.86 · 1.45 / 5.00° | 2.03 / 6.66 · 1.12 / 2.62 · 1.50 / 3.82° |
| Paired vs wait (gained / lost) | multi 41 / 1 · one 26 / 1 | multi 37 / 0 · one 29 / 1 |
| Time p95 | 15.3 / 29.5 / 18.8 s | 11.4 / 25.8 / 15.0 s |

- The secondary rules pass for one at both angles (≤ 1 stop after the trigger; no regression against wait). But the extra tilt stops seen at 45° and 15° on the earlier block **did not recur here even for multi** (0 at 45°, 1 at 15°, and that one is a first-pivot stop in both versions). This block therefore cannot show that the cap removes them.
- At both angles multi again beats one: 45° +15, 15° +9 successes.

## Reconciling "+21 net" against "20 misses converted" (earlier block, wait → wait + pivot, ±90°)
- Gained 21, lost 0, so the net is +21.
- 20 gains were heading miss → success. The 21st was **hold failure → success**: grip_high 700003814, right 90°. Under wait it ended at a true error of −2.6° (inside the band) but slid more than 3 mm. The estimate read outside ±3°, so it was a false trigger. The 3.7° pivot re-planted the feet, ended at +0.46°, and passed the hold.
- So 98 + 20 + 1 = 119 successes. Misses went 44 → 18 (20 to success, 6 to hold failure); hold failures went 9 → 14 (+6 from misses, −1 to success).

## Videos (`videos/<case>/`)
Same two cases as before, all three versions on one clock. Blue is wait, orange is multi, green is one; orange lies exactly under green until the second pivot.

Each video shows:
- robots front and side
- a top-down map with feet (filled = loaded)
- heading, Pi estimate (dotted) vs true (solid), with the ±3° band
- rotation rate
- foot slide since the final touchdown, and contact lanes
- an event lane per version: **T** trigger, **P1…Pn** each physical pivot start, **▼** each correction touchdown
- all eight joints, target dashed vs measured solid, with pivot starts marked by triangles on every joint

There is a full-speed pass and a quarter-speed pass from 0.5 s before the trigger through the first pivot's foot return. The CSVs (one per version) add `pi_correction_phase`, `pi_correction_step` and `event_correction` to the usual `pi_*` / `sim_*` columns.

| Case | Wait | Multi | One | Watch |
|---|---|---|---|---|
| `helped_90` (grip_high 700003806, right 90°) | heading miss −4.5° | success +0.1°, **6 pivots**, 35.4 s | **heading miss −3.7°** (first pivot gave 0.8° of 5.45°), 22.2 s | trigger t = 13.14 s |
| `hurt_45` (grip_high 700003800, left 45°) | heading miss −5.5° | tilt stop during pivot 4 | **success −2.6°**, 1 pivot, 18.1 s | trigger t = 9.02 s |

The two cases show the trade in miniature. The cap prevented the multi-step stop at 45°, and cost the 90° turn that needed repeated steps.

## Recommendation: do not enable the one-step correction for 90° only
- It fails two frozen 90° rules: 14 fewer successes than multi, and the stop count is one over the limit. The stops it was meant to remove at 90° happen in the first pivot, which the cap keeps.
- Its real benefits are a fixed, short time cost (+4.1 s, p95 21.6 s against 31.7 s) and fewer slide hold failures than multi (24 vs 39).
- **The multi-step correction remains the stronger candidate:** +50/−6 against wait at ±90° on this fresh block, consistent with the earlier block. It needs a guard on the time tail rather than a one-step cap.
- If a bounded version is wanted, the evidence points to a cap of about 2–3 physical steps; 28 of 93 multi corrections finished in one step and 61 within three. That would need its own frozen-rule comparison. The first-pivot tilt stops (about 3 % of triggers) are a separate issue that no step cap addresses.
