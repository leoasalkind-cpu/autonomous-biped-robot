<!-- reviewed-through: 20261212_144849 -->
## 0. Findings (reviewed 2026-12-12 against logs through 2026-12-12 14:48:49)

These findings were checked by hand against the generated tables below. When new logs arrive, the tables are recomputed automatically.
A "Review pending" note then appears here until this section is checked again.

### Answer in brief

- **Hardware and communication faults directly ended 10 of 109 powered floor runs (9%).** These are 9 stale-servo stops and
  1 over-temperature stop (left ankle). One more floor log stopped on a stale IMU caused by Pi load before its first walking
  tick. Measured as a rate, there is one stale-servo stop
  every 2.6 powered minutes. Runs are short today because the dynamics stops come first. As the policy improves and runs get
  longer, this rate becomes the binding limit: at the current rate, a 3-minute session has about a 2-in-3 chance of a
  stale-servo stop.
- **Dynamics stops ended most runs** (tilt 33, heading 39, rotation 5 of 155 floor logs). Run-to-run hardware variation does
  not predict them. Within the same walker, supply voltage, servo gain and lag, temperature and feedback age show no clear link
  to ending in a dynamics stop rather than completing. The two weak links (reads per tick, same-joint gap) come from session
  length and Pi load, not from walking (§2, note below).
  What the logs cannot test is the **constant** hardware latency that every run shares:
  - ~34 ms feedback age;
  - ~6 ms command path;
  - servo dead time ~35–45 ms plus a lag of ~50–100 ms.
  Whether that latency limits any policy is a simulation question (§9). It is the largest open item for "hardware vs more RL".
- **A second controller (one bus per leg)** would:
  - raise per-joint feedback from 16.5 Hz to ~42 Hz;
  - cut feedback age from 34/62 ms (median/p95) to ~12/25 ms;
  - make a single dropped reply harmless (gap ~65 ms against the 120 ms limit, instead of ~141 ms).
  These are MODEL figures, validated against the current bus. It would **not** shorten the servo response: the bus is only
  ~5–10 ms of the ~110 ms total servo lag. It would reduce voltage loss only on a shared controller/connector path, and only
  if each controller gets its own power lead. The measured common drop is −0.14 V median (−0.8 V at p1); per-leg loading
  shows no separate drop.
- **The cheaper communication fix may be the adapter, not a second controller.** About 3 of the ~4.5 ms per position read is
  turnaround in the CH340 adapter, USB and servo, not data. If a low-latency adapter brings a read to ~2 ms (HYPOTHESIS), one
  bus already reaches ~38 Hz. This needs a 10-minute bench test with the existing read-only `bus_benchmark.py` (§8.5) before
  buying anything.

### What the measurements say

1. **The bus is saturated, so the feedback rate is set by read latency.** Every reading of a joint takes ~4.5 ms against
   1.2 ms of wire time. Hence 2.6 reads per tick, 16.5 Hz per joint, and a same-joint gap of ~60 ms (p95 ~74 ms). This has
   been stable from Dec 4 to Dec 12 (no degradation). Pi load lowers it: 5 s windows dip to 2.3 reads/tick during the long
   Dec 11 agent sessions while the hub was busy.
2. **One lost reply always stops the robot.** All 5 floor read errors (1 per ~38k reads) ended in a stale-servo stop. There
   were 0 errors in ~152k torque-off rehearsal reads (Poisson p ≈ 0.02 against the floor rate). Read failures therefore go
   with powered motion. The mechanism is unknown (motor noise, supply dip at the servo, cable flex). The other 4 stale stops
   had no read error: they were Pi-side stalls (pre-fix GC, CPU load, the Dec 11 full-resolution still).
   *Added 2026-12-13, not yet a reviewed finding.* In the V61.2 rehearsal 000429, a ~150 ms slowdown across the whole Pi
   (t 55.14–55.28 s) caused 3 overruns and 2 stale faults. It had no read error, no GC and no throttling. The leading candidate is
   memory pressure: 2 GB of RAM, ~50 MB free, zram swap, VS Code server + Claude extension using ~40% of RAM. From that date
   on, walker logs carry the per-tick `minflt` / `majflt` columns and a `system_snapshot` (memory, swap, reclaim, CPU frequency,
   temperature, throttling) before and after each run. Use them to confirm or rule this out. PSI is disabled in this kernel.
3. **Tick-to-tick feedback staleness does not measurably disturb the walk** (pooled within-run ρ ≈ 0.00–0.05). Because the
   round robin sets the age at random, this is close to a controlled test of jitter, not of the mean latency.
4. **The servos behave like a ~35–45 ms dead time plus a first-order lag**:
   - τ ≈ 50–70 ms for hip pitch, knee and ankle;
   - τ ≈ 90–100 ms and Td ≈ 25 ms for hip roll.

   This one model explains the walker's own "80–90 ms delay, gain 0.6–0.9" with a third of the residual (0.42° vs 1.32°).
   The single suspended run (feet off the floor) shows the same lag, so it is mostly the servo's own response, not weight on
   the joint (one run: moderate confidence).
5. **Left/right asymmetries (MEASURED, consistent across ~85 runs):**
   - Right hip roll: larger residual than left in 100% of runs.
   - Left hip pitch and knee: larger residuals than right in 96–100% of runs.
   - Right swing lift: lower than left (measured/commanded 0.65 vs 0.74, right lower in 91% of runs, p ≈ 3e-15).

   The right-lift deficit is also present in the suspended run, so it is not only stance-leg compliance. Cause unknown. It
   fits the long-standing rightward heading drift (Dec 8 report: the right-support half-steps stop returning the heading), but
   that link is a HYPOTHESIS. The Mac's "weak right hip roll ×0.45" is not visible as a gain difference here: hip-roll gains
   differ by ~3%. The right hip roll shows up as a larger unexplained residual instead.
6. **Actuators deliver ~77% of the commanded swing lift** (kinematic proxy, after removing the 16 Hz sampling loss). Commanded
   peaks are only ~6.5–7 mm, so the measured swing leaves ~4.4–4.8 mm. Not true toe clearance (§3).
7. **Power:**
   - Per-servo Vin offsets at rest (±0.09 V) are sensor offsets and are removed.
   - Walking: the common drop is −0.14 V median, −0.8 V at p1. Standing with torque on: −0.06 V.
   - The drop grows by ~0.045 V from hip roll to ankle (89% of runs). That fits a daisy chain fed at the hip; the wiring order
     is assumed.
   - Battery sag cannot be separated from controller/wiring loss: no pack voltage or current is logged.
   - Higher rest voltage goes with a shorter servo lag (τ about −11 ms per volt within walker) and a smaller delay+gain residual
     (within-walker ρ −0.37, CI excludes 0). Pooled correlations (ρ ≈ ±0.6) are much stronger, but they mix battery state with
     policy and date.
   - Supply was refused before walking in 16 logs (battery disconnected or low).
8. **Thermal:** the left ankle (ID 5) runs hottest (50–55 °C) and caused the only temperature stop. That ties to the pending
   left-ankle linkage check from Dec 8.

### Hardware vs policy (current attribution)

| problem | share of floor logs | most likely cause | evidence |
|---|---|---|---|
| stale-servo stop after one lost reply | 5 / 155 | **hardware: bus margin = 1 packet** + read errors under powered motion | measured mechanism, model reproduces it |
| stale-servo stop with no read error | 4 / 155 | **Pi-side scheduling** (load, GC, camera still), amplified by the thin bus margin | log timing, earlier investigations |
| over-temperature (left ankle) | 1 / 155 | **hardware / mechanical** (ID 5 hot, linkage check pending) | temperatures, homing refusals |
| supply refused before walking | 4 floor + 12 rehearsal | **procedure / battery** | preflight Vin |
| homing refused, not confirmed | 34 + 2 | **procedure / pose** (ID 5 rest angle after falls) | Dec 8 report |
| tilt / heading / rotation stops | 77 / 155 | **policy ↔ hardware interaction; not explained by run-to-run hardware variation.** The constant lag, the 16 Hz feedback and the right-lift deficit are candidate hardware contributors, untested | within-walker tests (§5–6); sim test needed (§9) |
| sim-to-real gap (e.g. v41.2: sim 51/64 complete, real 1/10, median 3.4 s stepping) | — | **unknown; first suspect is the servo/feedback model in training vs §3/§2** | deploy config `sim_servo_model` has latency 0 / action delay 0; check the robust-hardware randomisation |

### Ranked hardware options

Impact is on the problems above. "Evidence" is how well the logs support the predicted effect. Complexity covers parts, wiring
and the walker software that must change (any walker change needs your approval and a fresh timing-gate rehearsal).

| rank | option | expected effect (label) | evidence | complexity |
|---|---|---|---|---|
| 1 | **Bench-test a low-latency serial adapter** (FTDI FT232 with latency_timer 1 ms, or Pi UART + half-duplex buffer), then swap if a read drops to ≤ 2.5 ms | per-joint feedback 27–38 Hz (from 16.5), feedback age p50 34 → 11–21 ms; one lost reply no longer stops the robot (MODEL, if the read-time HYPOTHESIS holds) | weak until benchmarked; the bench test is cheap and read-only | low (a part plus a port path; same single bus thread) |
| 2 | **Two buses, one adapter + controller per leg** | 42 Hz feedback, age 12/25 ms, stall tolerance 50–60 → ~90 ms, single-drop stale stops removed (MODEL, validated); combined with rank 1: ~98 Hz, age ~6 ms | strong for the communication effects; unknown for walking quality | medium (second adapter/board, split harness, two bus threads in the walker, new gate rehearsal; check the GIL/CPU cost of two Python bus threads) |
| 3 | **Keep the servo supply high and stable** (charge discipline, or a regulator held near the servos' rated maximum, never above it) | τ ~−11 ms/V within walker (ESTIMATE from 0.2 V of within-walker spread); less session-to-session variation for the Mac model to cover | moderate (one within-walker CI excludes 0) | low (discipline) to medium (regulator sized for peak current) |
| 4 | **Separate power leads per leg / heavier wiring and connectors** | removes at most the shared-path share of the −0.14 V median / −0.8 V p1 common drop: ≤ ~1–7% torque at peaks (ESTIMATE); helps any dual-controller power split | weak: battery vs wiring not separable without current/pack sensing | low–medium; measure first (§8.1) |
| 5 | **Left ankle mechanical check** (ID 5 linkage/horn, friction) | fewer temperature stops and homing refusals | moderate (temperatures, refusals) | low |
| 6 | **Faster servos** (shorter dead time and lag) | the only option that shortens the ~110 ms servo lag, the largest constant latency in the loop; walking effect unknown until simulated (halve Td and τ in the Mac model) | strong on the lag itself; none yet on walking | high (new actuators, protocol, calibration, mass, retraining) |

Not hardware, listed for completeness (each is your call and touches the walker or Pi configuration):
- an immediate re-read after a failed reply (only runs on an error);
- keeping the hub's full-resolution camera off during walks;
- the `performance` CPU governor.

All three address the same stale-stop margin as options 1–2.

### Loop latency budget

ESTIMATE: medians, added for orientation, not a measured end-to-end figure.

| part | now | dual bus (B) | dual + fast adapter (D) | faster servos (half Td, τ) |
|---|---|---|---|---|
| feedback age at command | 34 ms | 12 ms | 6 ms | 34 ms |
| compute | ~5 ms | ~5 ms | ~5 ms | ~5 ms |
| command on the wire (mean) | ~6 ms | ~5 ms | ~3 ms | ~6 ms |
| servo dead time + lag τ | ~38 + ~65 ms | same | same | ~19 + ~33 ms |
| **total** | **~148 ms** | **~125 ms (−15%)** | **~117 ms (−21%)** | **~97 ms (−34%)** |

### How much could hardware alone buy?

- **Measured, today:** removing communication stops would recover the ~8% of powered runs (one per 2.6 powered minutes) that
  end on stale feedback. That share grows as walks get longer. Options 1–2 address it with good evidence.
- **Unknown, decisive:** whether the ~70% of runs that end in tilt/heading stops would improve with a 15–34% shorter loop or a
  better right swing. The logs cannot answer this, because these properties never vary on the robot. The Mac test in §9 can:
  1. Evaluate the current policy with the measured servo + feedback model. If it reproduces the real failure rate, the model is
     credible.
  2. Repeat with scenario B and with "faster servos".
  3. Compare against what extra training under the measured model gains.

  The difference between the two answers is the hardware share.
