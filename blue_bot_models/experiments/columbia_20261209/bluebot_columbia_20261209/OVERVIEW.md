# Overnight models: results summary (simulation, 2026-12-09)

All numbers come from simulation at **1.839 kg** (the robot as weighed on 12-09; the 79 g converter's position is **estimated**). Each child is compared with its own parent on the same held-out FINAL seeds, which were never used for selection. Nominal set: 160 walks per model (40 seeds × 2 surfaces × 2 cover placements), 10 s at 0.025 m/s, with every Pi protection active. Stress set: 200 walks per model (grip ×0.8, +20 ms delay, IMU roll ±2°, IMU pitch +2°). Full report: `experiments/overnight_20261208/REPORT_OVERNIGHT.md` on the Mac.

**Falls** are simulated falls or broken-hardware stops. **Watchdog stops** are Pi protective stops (tilt rule, heading, gyro rate). **Completions** are 10 s walks with no stop.

## V13.2 (v13_2_strait_7000k) vs parent v13_cl_str_4000k

The V13 evaluation failed overnight on an import error in the evaluation workers. I fixed it this morning and reran it: same DEV rule, untouched FINAL seeds. The V19 results were kept as they were.

Estimated physical forward pitch = simulated pitch + 3.2°. The **+3.2° offset is an estimate**: the standing offset measured between robot and simulator.

| 1.839 kg, nominal, 160 walks | parent | V13.2 7000k |
|---|---|---|
| time > 13° estimated (mean s per 10 s walk) | 0.84 | **0.31** (−63 %) |
| time > 14° estimated | 0.39 | **0.09** (−78 %) |
| time > 15° estimated | 0.12 | **0.01** (−89 %) |
| raw sim pitch > 13° | 0.011 s | 0.000 s |
| median / peak raw pitch (median of per-walk peaks) | 5.9° / 8.6° | 4.7° / 7.3° |
| completions | 155/160 | 156/160 |
| falls | 0/160 | 0/160 |
| watchdog stops | 5/160 (tilt 4, heading 1) | 4/160 (heading 3, tilt 1) |
| forward distance, median | 0.717 m | 0.710 m (−1 %) |
| sideways offset at 10 s (signed mean / abs median, + = left) | +2.7 / 5.4 cm | +3.0 / 5.4 cm |
| stress failures (all watchdog, 0 falls) | **4/200** (gyro 4) | **14/200** (heading 9, gyro 3, tilt 2) |

What this shows:
- **Pitch:** V13.2 clearly reduces time above 13°, 14° and 15° estimated forward pitch, on both surfaces.
- **Completions and falls:** essentially unchanged.
- **Nominal failures:** 4 vs 5, but each model's failures come mostly from one seed (child: seed 27500030, early heading stops; parent: seed 27500026, early tilt stops). The difference is not resolvable.
- **Stress:** the child is **worse**: 14/200 vs 4/200 (Fisher p = 0.03), mostly heading stops.
- **Progress:** forward distance is preserved.
- **Tenfold fall target:** cannot be judged, because the parent has 0 falls in 160 walks.

## V19.2 children vs parent v19_sess_w6000k

Neither child met the promotion rule, so both are packaged as **experimental only**. Each child uses the parent's stop, standing, restart and turn components byte for byte; only the walking network differs. `v19.3_str_faster` stays reserved.

| 1.839 kg, nominal, 160 sessions | parent w6000k | straiter_sym 3000k | straiter 4000k |
|---|---|---|---|
| walk completions (10 s) | 148/160 | 144/160 | 144/160 |
| falls | 0/160 | 0/160 | 0/160 |
| watchdog stops | 12/160 (heading 5, tilt 5, gyro 2) | 16/160 (tilt 13, gyro 3) | 16/160 (tilt 13, gyro 2, heading 1) |
| forward distance, median | 0.917 m | 0.983 m | 0.959 m |
| sideways offset at 10 s (signed mean / abs median) | +2.7 / 6.6 cm | +3.3 / 6.4 cm | +2.9 / 5.8 cm |
| braking → standing hold | 148/148 | 144/144 | 143/144 |
| restart from hold: Walk_Forward 5 s completed | 144/148 | 141/144 | 140/144 |
| hold after the second brake | 144/148 | 141/144 | 137/144 |
| stress failures | 18/200 | 15/200 | 15/200 |

## Mac verification of the exported presets

| check | v13_2_strait_7000k | v19_2_straiter_sym_3000k | v19_2_straiter_4000k |
|---|---|---|---|
| exported walking network vs selected checkpoint, same observations (max action diff) | 2.1e-7 | 3.5e-7 (stop 2.4e-7, turn 2.7e-7) | 2.5e-7 (stop 2.8e-7, turn 3.0e-7) |
| deployed Pi pipeline vs simulator, closed loop | composite_vs_sim: obs / action ≤ 1.3e-7, targets 1.5e-4 rad (same as parent) | session_vs_sim: PARITY PASS, 12 sequences | session_vs_sim: PARITY PASS, 12 sequences |
| fake walker (`--fake`, nothing moves) | 5 s walk OK | walk → STOP → stand → Walk_Forward → STOP → stand OK; 5 s gate form OK | same, OK |
| components shared with the parent | base, startup, normalisation byte-identical | everything except walk_residual_actor.npz byte-identical to v19_sess_w6000k | same |

In the 12 session_vs_sim sequences, full presentation sequences completed: parent 7/12, sym 5/12, straiter 5/12. Two of straiter's first walks ended as "broke" (a simulated hardware-limit stop) within 0.8 s. That is a small sample, consistent with "experimental".

## Still to verify on the Pi

1. **Timing gate.** The POWERED-PPO timing gate (reads per tick, feedback age) can only be measured on the real bus. It always says FAIL under `--fake`. Run the 5 s torque-off rehearsal per preset; the floor gate needs it to PASS.
2. **Launcher compatibility.** The Pi's launcher files may differ from the Mac mirror of 12-06 (for example, Gemini's default-walker change). `install_on_pi.sh` reports any difference. `verify_on_pi.sh` then loads each new preset with the Pi's own launcher and runs it on the fake bus.
3. **Bundle hash.** `install_on_pi.sh` checks the hash the Pi's own loader computes for each bundle against the manifest.
4. **Physical behaviour.** All the walking, stopping, restarting and turning behaviour above is simulation only.
