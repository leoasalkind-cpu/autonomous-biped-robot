# Blue-Bot hardware performance report

Generated 2026-12-12 16:37 on the Pi from the walker logs (data through **20261212_144849**). Regenerate after every physical test with `python3 hardware_performance/update_report.py` (it refuses to run while a walker is running or the logs changed in the last 2 minutes). Machine-readable companion: `hwperf_model.json`; one row per run: `runs.csv`.

**Labels used throughout.** MEASURED = computed from logged data. MODEL = a calibrated simulation of measured behaviour. ESTIMATE = arithmetic from measured values plus a stated assumption. HYPOTHESIS = plausible but not tested by these logs. Correlations are Spearman ρ with bootstrap 95% CIs. "Within walker" compares runs of the SAME policy only, so policy differences cannot produce the association. Bold in the within-walker matrix = CI excludes 0.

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


---

## 1. Data

- Floor logs: 155 (109 powered with tick data; **85 stepped ≥ 2 s** and form the analysis set). Torque-off rehearsals with tick data: 144. Suspended (feet off the floor) powered runs: 1.
- Powered floor time 23.0 min, of which stepping 13.3 min. Dates: 20261204, 20261205, 20261206, 20261207, 20261208, 20261209, 20261210, 20261211, 20261212.
- Walkers in the analysis set: 33 (v19_sess_w6000k 13, v13_cl_str_4000k 9, v19_sess_v41p2_40800k 8, v19_sess_t17p50 7, v19_sess_v40_38800k 5, v13_line_tilt_6258k 4, …). Families: v13 24, v19_sess (w/t/p/v3 Dec 6-8 models) 23, v19_sess_v4x/v5x (Dec 10-11 Mac models) 20, v14 6, v16 5, v17 3, v19_2 2, v13_2 1, v15 1.
- **Surface** (annotations.json + trial notes): unknown: 81, parquet: 4. **Assistance**: unknown: 77, hand near (no contact): 6, hand on torso: 1, none: 1. Surface and assistance are mostly unrecorded, so they cannot be controlled statistically yet; the within-walker comparisons and the date breakdown are the available guards.
- Unreadable logs: ppo_rehearsal_v13_cl_clr_3500k_20261212_133652.json (empty or truncated JSON; not used).
- Everything here is read from finished logs. No device was opened and nothing in the walker, its limits or its control loop was changed.


## 2. Communication (MEASURED)

Bus: one half-duplex line, CH340 (ch341 driver, USB full speed, no latency timer), 115200 baud, 8 servos. Wire time of a position read (6-byte request + 8-byte reply) = 1.22 ms; a batch of 8 MOVE frames = 6.94 ms. The walker writes one batch per 20 ms tick, one status read (temperature or voltage) every 0.1 s, and spends the rest of the bus time on round-robin position reads.


| set | runs | reads/tick | per-joint Hz | position read p50 ms | age at command p50 ms | age p95 ms | same-joint gap p95 ms | largest gap ms |
|---|---|---|---|---|---|---|---|---|
| floor, all dates | 109 | 2.65 [2.58–2.75] | 16.6 [16.2–17.3] | 5.21 [5.08–5.49] | 33 [26–34] | 59 [57–62] | 74 [66–76] | 130 |
| floor, Dec 8 on | 69 | 2.66 [2.62–2.74] | 16.7 [16.4–17.3] | 5.14 [5.04–5.21] | 33 [27–34] | 59 [57–60] | 73 [67–75] | 119 |
| rehearsal (torque off), all | 144 | 2.69 [2.49–2.75] | 16.8 [15.6–17.2] | 4.34 [3.79–4.48] | 33 [26–33] | 58 [58–65] | 73 [67–88] | 387 |
| rehearsal, Dec 8 on | 47 | 2.75 [2.71–2.77] | 17.3 [17.0–17.4] | 4.36 [4.32–4.42] | 33 [33–33] | 58 [58–58] | 67 [67–71] | 387 |


- A position read takes ~4.4 ms in torque-off rehearsals and ~5.1 ms on the floor, against 1.22 ms on the wire. About 3 ms of every read is host/USB/adapter turnaround and servo reply delay, not data. (The floor figure also contains part of the write that is still on the wire; the pure-read mode of the inter-read histogram is the same in both, ~4.5 ms.)

- The bus is saturated by design (idle < 1%); per-joint feedback is therefore fixed by the read time: ~16.6 Hz per joint, a new reading of a given joint every ~60 ms.


By date (communication has been stable; no degradation trend):

| date | floor runs | reads/tick | age p95 ms | floor read errors | stale stops | rehearsals | reads/tick | rehearsal read errors |
|---|---|---|---|---|---|---|---|---|
| 20261204 | 4 | 2.64 | 58 | 0 | 1 | 6 | 2.74 | 0 |
| 20261205 | 30 | 2.61 | 64 | 1 | 3 | 22 | 2.62 | 0 |
| 20261206 | 5 | 2.66 | 59 | 0 | 0 | 69 | 2.50 | 0 |
| 20261207 | 1 | 2.58 | 62 | 0 | 0 | 0 | n/a | 0 |
| 20261208 | 21 | 2.66 | 58 | 1 | 1 | 20 | 2.77 | 0 |
| 20261209 | 4 | 2.66 | 58 | 0 | 0 | 1 | 2.75 | 0 |
| 20261210 | 5 | 2.62 | 60 | 1 | 1 | 4 | 2.74 | 0 |
| 20261211 | 20 | 2.73 | 58 | 1 | 2 | 3 | 2.77 | 0 |
| 20261212 | 19 | 2.66 | 59 | 1 | 1 | 19 | 2.73 | 0 |


### 2.1 Read errors and stale-servo stops


- Floor: **5 failed servo replies in 191,194 reads** (1 per 38,239). Torque-off rehearsals: 0 in 152,273. At the floor rate the rehearsals would have shown 4.0; seeing ≤ 0 has Poisson p = 0.019. Read failures are associated with powered motion (MEASURED association; mechanism unknown: motor current noise on the bus, supply dips at the servo, or cable flexing are all HYPOTHESES).

- **5 of 5 floor runs with a failed reply ended in a stale-servo stop.** With one read of each joint per ~60 ms, a single lost reply leaves that joint ~120–150 ms without data and the 120 ms stale watchdog stops the run. The margin is exactly one packet.

- Stale-servo stops: **9** in 23.0 powered floor minutes = one per 2.6 min (5 dropped reply, 4 with no read error = Pi-side scheduling stalls: GC before the Dec 8 fix, CPU load, the Dec 11 full-resolution camera still).


| log | walker | stop | read errors | reads/tick | CPU p99 ms | overruns | state | mechanism |
|---|---|---|---|---|---|---|---|---|
| 20261204 025157 | v13_cl_str_4000k | stale servo 8 (left_hip_roll) 121 ms | 0 | 2.57 | 7.4 | None | walk | no read error: scheduling / CPU stall |
| 20261205 160726 | v13_cl_stp_4000k | stale servo 8 (left_hip_roll) 127 ms | 1 | 2.08 | 7.4 | None | walk | dropped reply |
| 20261205 171830 | v14_b_clr_2000k | stale servo 7 (left_hip_pitch) 123 ms | 0 | 1.86 | 7.2 | None | walk | no read error: scheduling / CPU stall |
| 20261205 172856 | v14_b_clr_13000k | stale servo 7 (left_hip_pitch) 123 ms | 0 | 2.76 | 7.4 | None | walk | no read error: scheduling / CPU stall |
| 20261208 162051 | v19_sess_t17p50 | stale servo 6 (left_knee) 121 ms | 1 | 2.54 | 11.2 | None | walk | dropped reply |
| 20261210 011846 | v13_line_tilt_6258k | stale servo 5 (left_ankle) 122 ms | 1 | 2.63 | 9.7 | 0 | walk | dropped reply |
| 20261211 154318 | v19_sess_w6000k | stale servo 5 (left_ankle) 130 ms | 0 | 2.55 | 14.8 | 18 | standing | no read error: scheduling / CPU stall |
| 20261211 160659 | v19_sess_w6000k | stale servo 4 (right_hip_roll) 138 ms | 1 | 2.61 | 13.3 | 7 | stopping | dropped reply |
| 20261212 142048 | v19_sess_v40_26400k | stale servo 2 (right_knee) 122 ms | 1 | 2.72 | 9.1 | 0 | standing | dropped reply |


### 2.2 Does feedback staleness disturb the walk? (MEASURED, tick level)

Feedback age at each tick is set by where the round robin happens to be. That is close to random with respect to the robot state, so it is a natural experiment. Each run's series is residualised against its own gait-phase mean, Spearman ρ(age at tick k, outcome at k + lag) is computed per run, and the runs are pooled (Fisher z, weighted).


| outcome | same tick | +20 ms | +100 ms | +200 ms |
|---|---|---|---|---|
| torso rotation |gyro| (phase-residual) | +0.006 [-0.004, +0.016] | +0.005 [-0.005, +0.015] | +0.002 [-0.008, +0.012] | +0.005 [-0.005, +0.015] |
| |pitch| (phase-residual) | -0.023 [-0.033, -0.013] | -0.021 [-0.031, -0.011] | -0.022 [-0.032, -0.012] | -0.012 [-0.022, -0.002] |
| joint tracking error (phase-residual) | +0.041 [+0.031, +0.051] | +0.054 [+0.044, +0.064] | +0.035 [+0.025, +0.045] | +0.036 [+0.026, +0.047] |


Reading: within the observed range (age ~5–75 ms around a ~33 ms median), tick-to-tick staleness explains well under 1% of the variation in torso rotation, pitch or tracking. This does NOT test the constant part of the loop latency (~33 ms feedback age + ~5 ms compute + the servo response below), which never varies on this hardware. Only a simulation can test that (§9).


## 3. Actuators (MEASURED)


Per joint and run, the commanded targets (the logged 50 Hz `q_cmd`) are compared with every measured position read at its own timestamp, while the robot steps. Two fits:
1. pure delay + amplitude gain (the walker's own method): measured ≈ gain · cmd(t − delay);
2. **lag model** for simulation: measured = LPF_τ(cmd interpolated linearly between ticks, delayed by Td), unity gain (a free gain k is also reported). The lag model explains the "gain < 1" and most of the "80 ms delay" together: its residual is ~0.42° against ~1.32° for delay + gain.


Floor runs (median [IQR] over runs):

| joint | runs | pure delay ms | amplitude gain | residual deg (delay+gain) | Td ms (lag model) | tau ms (lag model) | residual deg (lag model) | k if free |
|---|---|---|---|---|---|---|---|---|
| L_hip_roll (ID8) | 85 | 85 [85–90] | 0.64 [0.61–0.67] | 1.32 [1.22–1.43] | 25 [20–25] | 90 [90–100] | 0.48 [0.42–0.53] | 0.82 [0.77–0.90] |
| L_hip_pitch (ID7) | 85 | 90 [85–90] | 0.89 [0.84–0.93] | 1.61 [1.45–1.71] | 40 [35–40] | 70 [60–80] | 0.45 [0.40–0.48] | 0.99 [0.98–1.01] |
| L_knee (ID6) | 85 | 85 [85–90] | 0.86 [0.83–0.90] | 1.44 [1.34–1.56] | 35 [35–40] | 70 [60–70] | 0.41 [0.37–0.46] | 1.00 [0.98–1.01] |
| L_ankle (ID5) | 85 | 70 [70–75] | 0.77 [0.74–0.80] | 0.93 [0.85–1.05] | 40 [35–40] | 50 [40–60] | 0.44 [0.38–0.52] | 0.94 [0.91–0.99] |
| R_hip_roll (ID4) | 85 | 90 [85–90] | 0.62 [0.59–0.66] | 1.65 [1.54–1.75] | 25 [25–30] | 100 [90–110] | 0.49 [0.42–0.54] | 0.99 [0.90–1.12] |
| R_hip_pitch (ID3) | 85 | 85 [85–90] | 0.91 [0.84–0.95] | 1.29 [1.19–1.41] | 35 [30–40] | 70 [60–70] | 0.39 [0.35–0.43] | 0.99 [0.98–1.00] |
| R_knee (ID2) | 85 | 85 [80–85] | 0.87 [0.84–0.91] | 1.23 [1.14–1.31] | 45 [40–45] | 50 [50–60] | 0.42 [0.39–0.46] | 0.99 [0.97–1.00] |
| R_ankle (ID1) | 85 | 75 [70–80] | 0.76 [0.71–0.79] | 0.94 [0.86–1.02] | 40 [35–45] | 50 [50–60] | 0.41 [0.34–0.48] | 0.98 [0.94–1.02] |


Suspended run(s), feet off the floor (n = 1; Dec 4, a single run, so indicative only):

| joint | runs | pure delay ms | amplitude gain | residual deg (delay+gain) | Td ms (lag model) | tau ms (lag model) | residual deg (lag model) | k if free |
|---|---|---|---|---|---|---|---|---|
| L_hip_roll (ID8) | 1 | 90 [90–90] | 0.62 [0.62–0.62] | 1.02 [1.02–1.02] | 30 [30–30] | 100 [100–100] | 0.51 [0.51–0.51] | 1.04 [1.04–1.04] |
| L_hip_pitch (ID7) | 1 | 85 [85–85] | 0.90 [0.90–0.90] | 1.60 [1.60–1.60] | 30 [30–30] | 80 [80–80] | 0.70 [0.70–0.70] | 1.02 [1.02–1.02] |
| L_knee (ID6) | 1 | 85 [85–85] | 0.87 [0.87–0.87] | 1.43 [1.43–1.43] | 40 [40–40] | 60 [60–60] | 0.68 [0.68–0.68] | 0.99 [0.99–0.99] |
| L_ankle (ID5) | 1 | 70 [70–70] | 0.68 [0.68–0.68] | 1.05 [1.05–1.05] | 25 [25–25] | 70 [70–70] | 0.57 [0.57–0.57] | 0.82 [0.82–0.82] |
| R_hip_roll (ID4) | 1 | 90 [90–90] | 0.65 [0.65–0.65] | 1.39 [1.39–1.39] | 30 [30–30] | 110 [110–110] | 0.66 [0.66–0.66] | 1.36 [1.36–1.36] |
| R_hip_pitch (ID3) | 1 | 85 [85–85] | 0.91 [0.91–0.91] | 1.42 [1.42–1.42] | 35 [35–35] | 70 [70–70] | 0.61 [0.61–0.61] | 1.02 [1.02–1.02] |
| R_knee (ID2) | 1 | 85 [85–85] | 0.86 [0.86–0.86] | 1.29 [1.29–1.29] | 45 [45–45] | 50 [50–50] | 0.74 [0.74–0.74] | 0.97 [0.97–0.97] |
| R_ankle (ID1) | 1 | 70 [70–70] | 0.54 [0.54–0.54] | 1.25 [1.25–1.25] | 30 [30–30] | 100 [100–100] | 0.68 [0.68–0.68] | 0.68 [0.68–0.68] |


- The suspended delays and gains are about the same as on the floor. The servo lag is therefore mostly the servo's own response (its MOVE-time interpolation + internal position loop), not torque saturation under body weight (one suspended run only: moderate confidence).
- Bus share of the response (ESTIMATE): write wait p50 ~1.3 ms + frame position 0.9–6.9 ms + read-stamp offset ~2 ms ≈ 5–10 ms of a ~40 ms dead time and ~80 ms apparent delay.


Left vs right:

| joint pair | metric | left median | right median | L−R median | share of runs L>R | sign-test p | runs |
|---|---|---|---|---|---|---|---|
| hip roll | gain | 0.643 | 0.620 | +0.018 | 0.68 | 6.3e-04 | 85 |
| hip roll | residual deg | 1.320 | 1.650 | -0.350 | 0.00 | 5.2e-26 | 85 |
| hip roll | delay ms | 85.000 | 90.000 | +0.000 | 0.13 | 3.6e-05 | 85 |
| hip pitch | gain | 0.888 | 0.910 | -0.010 | 0.26 | 4.8e-05 | 85 |
| hip pitch | residual deg | 1.610 | 1.290 | +0.290 | 1.00 | 5.2e-26 | 85 |
| hip pitch | delay ms | 90.000 | 85.000 | +5.000 | 0.55 | 8.1e-08 | 85 |
| knee | gain | 0.863 | 0.874 | -0.015 | 0.20 | 5.6e-08 | 85 |
| knee | residual deg | 1.440 | 1.230 | +0.220 | 0.96 | 5.3e-21 | 85 |
| knee | delay ms | 85.000 | 85.000 | +5.000 | 0.55 | 2.6e-07 | 85 |
| ankle | gain | 0.769 | 0.756 | +0.013 | 0.60 | 8.2e-02 | 85 |
| ankle | residual deg | 0.930 | 0.940 | +0.010 | 0.51 | 5.8e-01 | 85 |
| ankle | delay ms | 70.000 | 75.000 | -5.000 | 0.05 | 4.5e-10 | 85 |
| swing lift (kinematic) | measured/commanded | 0.740 | 0.653 | +0.088 | 0.91 | 2.8e-15 | 85 |


Swing lift (kinematic proxy: how much shorter the swing leg is than the stance leg, from hip pitch and knee with the MJCF segment lengths; ignores roll, torso tilt and sole geometry, so it is NOT true foot clearance): commanded peak ~6.5 mm (L) / 6.9 mm (R), measured ~4.8 / 4.4 mm. Measured/commanded 0.70, of which the 16 Hz sampling alone accounts for a factor 0.91 (commanded joints re-sampled at the real read instants). Actuator-only lift ≈ **0.77** of command (ESTIMATE).


## 4. Power delivery (MEASURED unless marked)


- Source: each servo's own Vin register, one voltage read per servo every 1.6 s (status read every 0.1 s, alternating temperature/voltage over 8 servos); no pack voltage or current is logged.
- Rest voltage before arming (all 8 servos read back to back, torque off): 10.79–12.58 V, median 11.35 V across runs. Supply refusals before walking: 4 floor + 12 rehearsal logs (battery disconnected or low).

- Per-servo offsets at rest (servo minus the 8-servo mean), stable across runs, so they are sensor/ADC offsets, not a load effect: L_hip_roll -0.044±0.011 V, L_hip_pitch +0.087±0.010 V, L_knee +0.045±0.012 V, L_ankle -0.086±0.011 V, R_hip_roll +0.004±0.010 V, R_hip_pitch -0.025±0.009 V, R_knee -0.024±0.009 V, R_ankle +0.043±0.011 V. All drops below are against the same servo's own rest value.


| state | fresh samples | median ΔV vs own rest | p10 | p1 | min |
|---|---|---|---|---|---|
| standing, torque on | 2617 | -0.064 | -0.102 | -0.159 | -0.349 |
| walking | 3184 | -0.142 | -0.314 | -0.826 | -1.129 |
| turning | 245 | -0.146 | -0.276 | -0.673 | -1.045 |
| braking / stopping | 344 | -0.095 | -0.173 | -0.394 | -0.535 |


By gait moment (which leg carries the weight when the sample was taken):

| gait moment of the sample | samples | median ΔV | mean ΔV |
|---|---|---|---|
| this servo's leg swinging (unloaded) | 1465 | -0.133 | -0.171 |
| this servo's leg in single support (loaded) | 1585 | -0.138 | -0.169 |
| double support | 723 | -0.149 | -0.188 |


By position in the leg (each run's median while stepping, then the median over runs):

| servo | median over runs of the run-median ΔV while stepping |
|---|---|
| L_hip_roll (ID8) | -0.104 |
| L_hip_pitch (ID7) | -0.134 |
| L_knee (ID6) | -0.150 |
| L_ankle (ID5) | -0.146 |
| R_hip_roll (ID4) | -0.116 |
| R_hip_pitch (ID3) | -0.136 |
| R_knee (ID2) | -0.154 |
| R_ankle (ID1) | -0.167 |


- Hip roll minus ankle: +0.045 V median; hip higher in 89% of 88 runs (Wilcoxon p = 5.1e-12). Servos further down each leg see a slightly larger drop. That fits series resistance along a daisy chain fed at the hip, but the wiring order is ASSUMED, not documented.

- No difference between a leg's servos when that leg carries the body and when it swings. Within a step the drop is common to all servos (pack + shared wiring + controller), not a per-leg path effect that a per-leg split would remove.
- Battery sag vs wiring/controller loss cannot be separated: there is no pack-terminal voltage and no current anywhere.


Supply voltage vs actuator performance:

| actuator metric vs rest supply voltage | pooled Spearman [95% CI] | within the same walker [95% CI] | within-walker evidence |
|---|---|---|---|
| hip-roll amplitude gain | +0.58 [+0.43, +0.70] n=85 | +0.13 [-0.19, +0.45] n=54, 8 walkers | not distinguishable from 0 |
| ankle amplitude gain | +0.61 [+0.46, +0.74] n=85 | +0.24 [-0.09, +0.52] n=54, 8 walkers | not distinguishable from 0 |
| hip-pitch/knee amplitude gain | -0.00 [-0.26, +0.22] n=85 | -0.15 [-0.44, +0.17] n=54, 8 walkers | not distinguishable from 0 |
| residual after delay+gain (deg) | -0.58 [-0.70, -0.42] n=85 | -0.37 [-0.62, -0.06] n=54, 8 walkers | weak but non-zero |
| residual after lag model (deg) | +0.02 [-0.20, +0.23] n=85 | +0.03 [-0.30, +0.34] n=54, 8 walkers | not distinguishable from 0 |
| dead time Td (ms) | +0.19 [-0.05, +0.39] n=85 | +0.14 [-0.18, +0.44] n=54, 8 walkers | not distinguishable from 0 |
| lag tau (ms) | -0.59 [-0.73, -0.41] n=85 | -0.25 [-0.49, -0.01] n=54, 8 walkers | weak but non-zero |
| hip-roll tau (ms) | -0.41 [-0.59, -0.21] n=85 | -0.24 [-0.47, +0.08] n=54, 8 walkers | not distinguishable from 0 |
| swing lift ratio | +0.55 [+0.37, +0.69] n=85 | +0.22 [-0.11, +0.49] n=54, 8 walkers | not distinguishable from 0 |
| max servo temperature | +0.21 [-0.00, +0.39] n=85 | +0.18 [-0.09, +0.50] n=54, 8 walkers | not distinguishable from 0 |


Servo temperature:

| metric vs max servo temperature | pooled | within walker | within-walker evidence |
|---|---|---|---|
| ankle amplitude gain | +0.36 [+0.16, +0.54] n=85 | +0.25 [-0.03, +0.47] n=54, 8 walkers | not distinguishable from 0 |
| residual after delay+gain (deg) | -0.16 [-0.36, +0.06] n=85 | -0.15 [-0.41, +0.13] n=54, 8 walkers | not distinguishable from 0 |
| lag tau (ms) | -0.18 [-0.36, +0.04] n=85 | -0.09 [-0.41, +0.23] n=54, 8 walkers | not distinguishable from 0 |



## 5. Physical performance vs hardware metrics


Runs that stepped ≥ 2 s (n = 85). Pooled Spearman ρ across all runs:

| hardware metric ↓ / physical → | pitch sd | roll sd | |gyro| p95 | ang. accel p95 | |walk yaw drift| | tilt margin | swing lift ratio | stepping s |
|---|---|---|---|---|---|---|---|---|
| reads per tick | +0.06 | -0.26 | +0.18 | -0.23 | +0.48 | -0.12 | +0.06 | -0.48 |
| feedback age p95 | -0.03 | +0.24 | -0.17 | +0.23 | -0.47 | +0.13 | -0.07 | +0.47 |
| same-joint gap p95 | +0.02 | +0.17 | -0.15 | +0.15 | -0.47 | +0.07 | -0.06 | +0.42 |
| servo dead time | -0.07 | +0.08 | +0.24 | +0.16 | +0.06 | -0.07 | +0.12 | -0.08 |
| servo lag tau | -0.05 | -0.42 | -0.28 | -0.50 | +0.17 | +0.05 | -0.37 | -0.02 |
| hip-roll gain | +0.08 | +0.38 | +0.35 | +0.31 | -0.02 | -0.15 | +0.40 | -0.29 |
| ankle gain | +0.10 | +0.46 | +0.29 | +0.48 | -0.13 | +0.05 | +0.43 | -0.07 |
| servo residual | +0.48 | +0.14 | -0.00 | +0.22 | -0.09 | -0.17 | +0.04 | -0.03 |
| rest Vin | +0.15 | +0.35 | +0.41 | +0.30 | -0.10 | -0.12 | +0.55 | -0.14 |
| Vin drop while stepping | -0.07 | -0.36 | +0.03 | -0.28 | +0.05 | +0.06 | +0.14 | -0.27 |
| max servo temp | -0.17 | +0.06 | -0.04 | +0.16 | -0.45 | +0.19 | +0.09 | +0.36 |
| Pi CPU/tick p99 | -0.06 | -0.25 | -0.39 | -0.11 | -0.30 | +0.15 | -0.31 | +0.35 |


Within walker (same policy; ranks centred per walker with ≥ 4 runs; bold = 95% CI excludes 0):

| hardware metric ↓ / physical → | pitch sd | roll sd | |gyro| p95 | ang. accel p95 | |walk yaw drift| | tilt margin | swing lift ratio | stepping s |
|---|---|---|---|---|---|---|---|---|
| reads per tick | +0.25 | -0.08 | +0.16 | -0.19 | **+0.37** | -0.04 | +0.11 | **-0.55** |
| feedback age p95 | -0.20 | +0.11 | -0.24 | +0.23 | -0.28 | -0.02 | -0.17 | **+0.60** |
| same-joint gap p95 | -0.09 | +0.12 | -0.19 | +0.20 | **-0.29** | -0.02 | -0.14 | **+0.55** |
| servo dead time | -0.14 | -0.21 | +0.11 | -0.03 | -0.04 | +0.11 | -0.01 | +0.03 |
| servo lag tau | +0.13 | -0.02 | +0.08 | **-0.33** | +0.20 | +0.04 | -0.19 | **-0.35** |
| hip-roll gain | +0.07 | +0.14 | +0.24 | +0.07 | -0.21 | -0.07 | **+0.44** | -0.02 |
| ankle gain | -0.11 | +0.18 | +0.03 | +0.16 | -0.29 | +0.10 | **+0.35** | +0.23 |
| servo residual | **+0.69** | +0.19 | +0.18 | +0.14 | +0.02 | **-0.44** | +0.21 | -0.00 |
| rest Vin | -0.07 | +0.06 | +0.29 | **+0.33** | -0.15 | +0.01 | +0.22 | +0.10 |
| Vin drop while stepping | -0.04 | **-0.43** | +0.11 | -0.12 | +0.18 | +0.07 | -0.04 | -0.29 |
| max servo temp | -0.21 | -0.17 | -0.23 | +0.03 | -0.30 | -0.02 | +0.05 | **+0.35** |
| Pi CPU/tick p99 | -0.08 | -0.17 | +0.01 | -0.01 | -0.18 | +0.18 | -0.10 | +0.16 |


Caveats: run length biases the extremes (longer runs reach larger maxima), so only medians and p95s are used; battery, temperature and date move together within a session, and surface and assistance are unknown for most runs. These are associations, not causes.


## 6. How runs ended


All floor logs: dynamics: heading 39, procedure: refused before walking 34, dynamics: tilt 33, completed 26, hardware: communication 9, dynamics: rotation 5, power: supply refused 4, other / not recorded 3, Pi load / IMU timing 1, hardware: thermal 1.


| how the run ended (stepped ≥ 2 s) | runs | stepping s | rest Vin | hip-roll gain | ankle gain | lift ratio | age p95 ms | max temp C |
|---|---|---|---|---|---|---|---|---|
| completed | 26 | 12.3 | 11.30 | 0.608 | 0.748 | 0.678 | 61 | 39 |
| dynamics: heading | 26 | 5.1 | 11.46 | 0.630 | 0.767 | 0.707 | 58 | 38 |
| dynamics: tilt | 23 | 4.6 | 11.45 | 0.633 | 0.766 | 0.701 | 59 | 39 |
| hardware: communication | 7 | 8.1 | 11.35 | 0.647 | 0.772 | 0.707 | 61 | 39 |
| dynamics: rotation | 1 | 2.5 | 11.48 | 0.679 | 0.726 | 0.683 | 57 | 35 |
| other | 1 | 5.0 | 11.28 | 0.634 | 0.809 | 0.669 | 59 | 53 |
| hardware: thermal | 1 | 4.8 | 11.37 | 0.629 | 0.784 | 0.668 | 60 | 54 |

| metric | association with ending in a dynamics stop (vs completed), within walker | evidence |
|---|---|---|
| reads per tick | +0.37 [+0.08, +0.59] n=42, 6 walkers | weak but non-zero |
| feedback age p95 | -0.36 [-0.60, -0.02] n=42, 6 walkers | weak but non-zero |
| same-joint gap p95 | -0.36 [-0.60, -0.05] n=42, 6 walkers | weak but non-zero |
| servo dead time | +0.08 [-0.21, +0.30] n=42, 6 walkers | not distinguishable from 0 |
| servo lag tau | +0.27 [+0.02, +0.53] n=42, 6 walkers | weak but non-zero |
| hip-roll gain | -0.06 [-0.41, +0.29] n=42, 6 walkers | not distinguishable from 0 |
| ankle gain | -0.17 [-0.42, +0.14] n=42, 6 walkers | not distinguishable from 0 |
| servo residual | +0.06 [-0.24, +0.35] n=42, 6 walkers | not distinguishable from 0 |
| rest Vin | -0.09 [-0.43, +0.19] n=42, 6 walkers | not distinguishable from 0 |
| Vin drop while stepping | +0.24 [-0.12, +0.57] n=42, 6 walkers | not distinguishable from 0 |
| max servo temp | -0.10 [-0.40, +0.22] n=42, 6 walkers | not distinguishable from 0 |
| Pi CPU/tick p99 | +0.04 [-0.32, +0.39] n=42, 6 walkers | not distinguishable from 0 |
| swing lift ratio | -0.06 [-0.34, +0.26] n=42, 6 walkers | not distinguishable from 0 |
| yaw swing rms | +0.23 [-0.12, +0.49] n=42, 6 walkers | not distinguishable from 0 |


## 7. Dual-controller configuration (MODEL + ESTIMATE)


Model (`hwperf_bussim.py`): a discrete-event copy of the walker's bus thread (write batch first, status read every 0.1 s, round-robin position reads), with read times drawn from the measured floor inter-read histogram. One time scale (0.936) is calibrated so the model reproduces the measured reads/tick, and the (unlogged) moment inside the tick at which the walker snapshots the feedback (2.8 ms after the tick) so it reproduces the measured median age; everything else below is a prediction. Model pure-read median: 4.49 ms.

Validation against the measured bus:

| quantity | measured (floor, Dec 8 on, median run) | model A |
|---|---|---|
| reads per tick (all buses) | 2.64 | 2.63 |
| per-joint feedback Hz | 16.5 | 16.5 |
| same-joint gap p50 ms | 60 | 61 |
| same-joint gap p95 ms | 74 | 72 |
| largest gap per run ms (median run) | 89 | 80 (whole 90 s) |
| feedback age at command p50 ms | 33 | 34 |
| feedback age at command p95 ms | 59 | 62 |
| write wait p50 / p99 ms | 1.3 / 4.8 | 2.1 / 5.8 |
| one dropped reply -> stale stop | 5/5 observed | 100% of simulated drops |


Scenarios (each bus = its own adapter, serial line and thread; the 50 Hz loop and its compute time are unchanged):

| scenario | basis | read ms | reads/tick | per-joint Hz | age p50 ms | age p95 ms | gap p95 ms | gap max ms | cmd latency mean ms | last servo cmd latency ms | one dropped reply -> stale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A  now: 1 bus x 8 servos, CH340 | measured baseline (model calibrated to it) | 4.5 | 2.63 | 16.5 | 34 | 62 | 72 | 80 | 6.4 | 9.4 | 100% (gap 141 ms) |
| B  2 buses x 4 servos (one adapter + controller per leg) | same adapter type, same read time | 4.5 | 6.79 | 42.4 | 12 | 25 | 31 | 40 | 4.7 | 6.0 | 0% (gap 65 ms) |
| C  1 bus x 8, low-latency adapter | HYPOTHESIS: read 2.0 ms (range 1.6-2.8) | 2.0 | 6.17 | 38.5 | 11 | 25 | 33 | 37 | 5.1 | 8.1 | 0% (gap 79 ms) |
| D  2 buses x 4, low-latency adapters | HYPOTHESIS: B + C | 2.0 | 15.76 | 98.5 | 6 | 10 | 14 | 18 | 3.4 | 4.7 | 0% (gap 42 ms) |
| C- 1 bus x 8, low-latency, pessimistic | HYPOTHESIS: read 2.8 ms | 2.8 | 4.34 | 27.1 | 21 | 39 | 42 | 55 | 5.5 | 8.6 | 0% (gap 100 ms) |


Pi-side stall robustness (a stall adds directly to a joint's gap):

| scenario | stall that trips 120 ms at a median gap (ms) | at a p95 gap (ms) |
|---|---|---|
| A | 59 | 48 |
| B | 97 | 89 |
| C | 96 | 87 |
| D | 110 | 106 |


Projected stale stops from dropped replies (floor error rate per read held constant; a second bus doubles reads, so twice as many drops, but each is harmless):

| scenario | dropped replies per powered minute (at the floor error rate) | stale stops from them per minute |
|---|---|---|
| A | 0.21 | 0.206 |
| B | 0.53 | 0.000 |
| C | 0.48 | 0.000 |
| D | 1.24 | 0.000 |


**Power path (ESTIMATE).** A second controller lowers loss only on the part of the path that both legs share today (controller board, its connectors and the lead to it). Pack sag is set by the total current and the pack's internal resistance; it is the same with one or two controllers. To get any benefit, each controller must be fed by its own lead from the battery or a distribution block. Bound from the data: the common drop while walking is -0.14 V median and -0.83 V at the 1st percentile (~1.3% and ~7% of supply). Even removing ALL of it would raise available torque by about those percentages (DC-motor torque at a given speed scales roughly with voltage). By comparison, rest voltage across runs ranges 10.79–12.58 V (±8%): battery state of charge matters more than distribution loss.


## 8. Gaps in the measurements


Ranked by how much each would sharpen a hardware decision:

1. **Pack voltage and current, plus the voltage at each controller output** (e.g. INA226 shunt monitors on the pack lead and on each leg's
   feed, ≥ 500 Hz, logged by a SEPARATE process with its own timestamps, not in the walker loop). This is the only way to split battery
   sag from controller/connector/wiring loss and to size a dual-controller power split. Today only each servo's Vin is logged, one sample
   per servo every 1.6 s.
2. **Why a reply fails**: on a read error, record whether it was a timeout, a short reply or a bad checksum, plus the bytes received.
   This is a walker logging change that only runs on an error, so it adds nothing to the normal loop, but it touches the walker and needs
   your approval. An oscilloscope or logic-analyser capture of the bus line during a powered floor walk would show noise or droop directly.
3. **Per-servo current / load register** (if the servo model exposes one) read off-loop in a bench test: torque demand per joint during
   stance vs swing. It tells whether any joint runs near its torque limit (needed to judge a stronger or faster servo).
4. **Real foot clearance and walking speed**: a side camera at 60+ fps with a scale, or LiDAR distance-to-wall during the walk, logged by
   the hub with timestamps. The logs have no ground-truth speed, sideways travel or toe height; the lift numbers here are a kinematic proxy.
5. **Bench latency of a candidate adapter** (FTDI with latency_timer = 1 ms, or a Pi UART with a half-duplex buffer) using the existing
   read-only `bus_benchmark.py`, robot off the floor and the walker not running. Replaces the 2.0 ms HYPOTHESIS in scenario C/D with a number.
6. **A second suspended (feet off the floor) powered run** with the current walkers, to confirm that the servo lag is load-independent
   (only one, from Dec 4, exists).
7. **Trial context**: surface and assistance per run (fill in `annotations.json`, or pass `--note` / `--trial-note` when launching). Without
   it, surface and human help cannot be separated from hardware effects.
8. **Servo temperature at higher rate during long sessions** (the left ankle reaches 50–55 °C): one sample per servo every 1.6 s is enough for
   trends, but a cause (friction in the ankle linkage vs electrical load) needs a current measurement as in 1/3.


## 9. For the Mac simulations


`hwperf_model.json` holds every number below with its spread. Suggested use:

- **Servo model (MEASURED, floor, all joints pooled):** dead time Td ≈ 35 ms, then a first-order lag τ ≈ 70 ms, unity gain, on the
  target interpolated linearly across each 20 ms tick. Per-joint values are in `actuators.joints_floor.<joint>.lag_model_unity_gain`
  (hip roll has the shortest Td and the longest τ). A pure-delay model needs ~85 ms plus an amplitude gain < 1 to fit as well. The
  deployed `sim_servo_model` (latency 0, action delay 0) is far faster than the hardware unless the robust-hardware randomisation covers
  it; please check that the randomisation range includes Td ≈ 25–50 ms and τ ≈ 40–130 ms.
- **Feedback (MEASURED):** each joint is refreshed at ~16.5 Hz (round robin), so the policy sees joint data that is 33 ms old at the
  median and 59 ms at p95 when the command is computed. Model it per joint as a sample-and-hold with the round-robin phase, not as a
  constant delay. A failed reply happens at ~2.62e-05 per read on the floor (none in torque-off rehearsals).
- **Supply (MEASURED):** rest 10.8–12.6 V across sessions; walking adds a common drop of about -0.14 V median and -0.8 V at p1. Use the
  rest voltage as a session-level torque scale, if the servo model has one.
- **Dual controller to evaluate (MODEL):** per-joint feedback ~42.4 Hz, age p50 ~12 ms / p95 ~25 ms, and command
  latency ~2–3 ms shorter for the last servos. The servo lag above does not change. Suggested experiment: evaluate the same policy with
  feedback (a) as now and (b) as scenario B, then train briefly under (b). The difference is the most a second controller can buy on the
  observation side. Also evaluate a servo with half the dead time and τ, as the upper bound of an actuator upgrade.
- **Safety coupling:** the walker's 120 ms stale-servo watchdog is unchanged. Under scenario B one lost reply no longer reaches it; under A
  it always does.


## 10. Update log


| generated | data through | logs | floor runs ≥ 2 s | new since previous | stale stops |
|---|---|---|---|---|---|
| 2026-12-12 16:10 | 20261212_144849 | 312 | 85 | 312 | 9 |
