# V127: teaching the walkers to recover from a wrong step (12-18 21:25 → 12-19 07:25), report

Everything here is simulation on the Mac. Nothing was sent to the Pi.

## Short answer
- **Try `v127_a_16000k` first on the real floor, then `v127_a_final_46019k`.** Run their parent `v126_fric1_8000k` on the same day as the comparison.
- **The two A walkers are clearly more reliable than their parent.** The gain is across floor frictions and with the weak right hip.
- **They are only a little better at recovering from pushes and trips.** The night did not produce the "catch yourself after a wrong step" behaviour I hoped for. Why is explained below, with what to try next.
- **Run B (from `v126_fric2_8000k`) did not beat its parent.** Its walkers are in the package for completeness ("test every model").

## What was trained
The two most reliable V126 walkers were trained further for 10 h each, about 46M steps:
- run A from `v126_fric1_8000k`;
- run B from `v126_fric2_8000k`.

Changes to the training world:
1. **Disturbances in most episodes:**
   - **push:** the torso is shoved in a random direction, up to 0.40 m/s, plus a tilt kick;
   - **trip:** the swing foot is caught by a backward force of up to 0.8 body weights for 60–120 ms;
   - **slip:** floor friction drops by up to 90 % for a moment;
   - **sag:** one leg's servos go weak, like a bus or power glitch.
2. **Adaptive strength:** the strength rose or fell so that about 60–85 % of disturbances were survived. From 19M it was 75–90 %.
3. **Recovery freedom:** for 0.8 s after a disturbance the robot was allowed to leave the reference gait (a catch step) without penalty. Falls, hard impacts and the Pi's safety stops were penalised as before.
4. **A friction band instead of one friction:** A trained on mu 0.9–1.8, B on mu 1.3–2.2. The V126 walkers were specialists for one friction each.

Nothing about the robot's controller changed. The walkers run on the same V124 launcher as V126.

## Results (simulation, standing start, 12 s, real-servo timing)
**"Fresh seeds"** are a re-test on new random starts. Each walker was picked as the best of 12 checkpoints, which flatters it on the seeds it was picked on, so the fresh seeds give the fair numbers. Full tables are in `results/tables_v127.md`.

### Normal walking and weak hip (fresh seeds, full 12 s runs)

| Walker | mu 1.0 | mu 1.5 | mu 2.0 | Total (of 288) | Weak right hip (of 48) | Falls in first 2 s | End speed |
|---|---|---|---|---|---|---|---|
| parent `v126_fric1_8000k` | 73 | 84 | 64 | 221 | 36 | 16 | 0.48 m/s sim |
| **`v127_a_16000k`** | **79** | **89** | **76** | **244** | **44** | **10** | 0.47 |
| **`v127_a_final_46019k`** | **80** | **91** | **75** | **246** | 43 | 11 | 0.49 |
| `v127_a_40000k` | 74 | 86 | 74 | 234 | 44 | 19 | 0.49 |
| parent `v126_fric2_8000k` | 52 | 81 | 85 | 218 | 40 | 30 | 0.49 |
| `v127_b_40000k` | 42 | 81 | 83 | 206 | 34 | 26 | 0.51 |
| `v127_b_final_46336k` | 31 | 69 | 86 | 186 | 39 | 14 | 0.50 |

- The two A walkers finish about 8 % more runs than their parent. The biggest gain is at mu 2.0: 64 → 75–76.
- They also finish more runs with the weak right hip and have fewer startup falls.
- **Speed is unchanged:** 0.47–0.49 sim ≈ 35–37 cm/s real at the usual 0.75 ratio.

### Fixed disturbance test (push 0.24 m/s at 3 s, toe trip at 6 s, slip or leg sag at 9 s; mu 1.5)

| Walker | Full runs, fresh (of 192) | Full runs, all (of 288) | Disturbances survived, all | Push survived | Trip survived |
|---|---|---|---|---|---|
| parent `v126_fric1_8000k` | 64 | 92 | 70 % | 68 % | 59 % |
| **`v127_a_16000k`** | **73** | **113** | **74 %** | **74 %** | 61 % |
| `v127_a_final_46019k` | 70 | 97 | 70 % | 71 % | 55 % |
| parent `v126_fric2_8000k` | 50 | 72 | 66 % | 70 % | 50 % |
| `v127_b_40000k` | 57 | 83 | 67 % | 69 % | 54 % |
| `v127_b_final_46336k` | 42 | 61 | 62 % | 65 % | 45 % |

- **`v127_a_16000k` handles pushes best** (74 % vs 68 %). On fresh seeds alone the gain is +9 of 192, so it is real but small.
- **Slips and leg sags are almost always survived** by every walker (90–100 %).
- **Pushes and toe trips are what knock them over.** A trip is survived only 55–60 % of the time.

## Why recovery barely improved
- **The training signal never changed.** In training, the share of disturbances survived sat flat (73 %, then 81 % after the 19M change) for 40M steps. A policy that is learning to recover would have pushed it up.
- **Explanation 1: the walkers no longer explore.** After many stages of fine-tuning their action noise is tiny (std 0.08, no entropy bonus). Recovering from a trip needs a different move, a quick catch step, which small changes to an existing gait do not find.
- **Explanation 2: the hardware limits are real and kept.** Servo delay is 40–95 ms, servo speed is 62–85 % of nominal, and the Pi's step-size and tilt stops cap how fast a leg can move. The walkers already survive about 90 % of small pushes (0.16 m/s). The hard cases may need moves the safety limits do not allow.
- **What did improve is ordinary reliability:**
  - more full runs on floors more or less grippy than the parent's;
  - fewer startup falls;
  - better with the weak hip.

  This came from training on a friction band with the occasional shove. It is probably what matters most for "walk without falling" on the real floor.

Two settings were changed during the night (details in `REVIEWS_V127.md`):
- **19M:** fewer and milder disturbances. This kept normal walking but did not help recovery.
- **B only, 19M–32.8M:** a stronger penalty for pitching. This made B worse and was undone.

## What to try next (for recovery specifically)
1. **Restart from `v127_a_16000k` with more exploration** (log_std +0.5 and a small entropy bonus), so a catch step can be discovered.
2. **Add an explicit recovery reward:** a bonus for being back upright and on the reference speed 1 s after a disturbance, rather than only "did not fall".
3. **Train a teacher that is told about the push** (privileged information), then distill it into the normal walker.
4. **Check in simulation whether the Pi's step-size stop (0.24) is what blocks the catch step.** This would only measure it. The safety limit itself stays as it is unless you decide otherwise.

Real-floor logs will also show how the robot actually falls (startup collapse, tipping after a few seconds, or tripping), which tells us which of these to try first.

## Videos (`videos/`, also on the Desktop)
The usual layout:
- 3D view from behind on the green line with footprints;
- front and side views;
- top-down map;
- live stats;
- then the slow-motion 5 s launch with torso and joint plots.

All use the same starting seed (13,000,000, chosen before rendering) at mu 1.5.

| Video | Columns |
|---|---|
| `v127_A_clean.mp4` | parent `v126_fric1_8000k` · `v127_a_16000k` · `v127_a_final_46019k`, no disturbances |
| `v127_A_disturbed.mp4` | the same three, with the disturbance test (push at 3 s, trip at 6 s, slip at 9 s) |
| `v127_B_clean.mp4` | parent `v126_fric2_8000k` · `v127_b_40000k` · `v127_b_final_46336k` |
| `v127_B_disturbed.mp4` | the same three, with the disturbance test |

What happens at this seed. One start per video, so these are examples, not statistics:
- **A, no disturbances:** all three finish (4.8–4.9 m). The parent ends 8.9 cm to the side, the two V127 walkers 2.5 cm.
- **A, disturbance test:**
  - the parent and `v127_a_16000k` survive all three disturbances; `v127_a_16000k` goes further (4.8 m vs 4.3 m) and straighter;
  - `v127_a_final_46019k` is tipped over by the push (tilt stop at 3.6 s, 0.6 s after the push).
- **B, no disturbances:** all three finish. B's children go further (5.3–5.4 m vs 4.8 m).
- **B, disturbance test:** all three fall: the parent after the trip (6.6 s), `v127_b_40000k` right after the push (3.4 s), the final after the trip (6.9 s).

## Package (Desktop `BlueBot_V127_recovery_20261219`)
- **Zip, sha256, `COMMANDS_V127.md` (install, rehearsal, floor commands, test order), this report, the tables and the videos.**
- **Five walkers:** `v127_a_16000k`, `v127_a_final_46019k`, `v127_a_40000k`, `v127_b_40000k`, `v127_b_final_46336k`. The two parents are in the V126 package.
- **Checks done on the Mac:**
  - **Parity:** the Pi controller gives the same observations, actions and servo targets as the simulator, at each walker's band centre (mu 1.35 / 1.75). 7/7 PASS for all five.
  - **Installer dry run in fake Pi homes:**
    - fresh home, and a home with V124 + V126 installed: copies verified, 5/5 self-tests PASS;
    - a home with a modified launcher: REFUSED;
    - a second install: REFUSED (add-only).
