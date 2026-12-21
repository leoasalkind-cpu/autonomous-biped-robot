# V131: three ways to stop "one wrong step and it goes flying" (12-19 22:55 → 12-20 07:55), report

Everything here is simulation on the Mac. Nothing was sent to the Pi.

## Short answer
- **Smooth looks best in simulation. Test `v131_smooth_4000k` against the parent on the real rug.**
  - It finishes 397 of 576 soft-floor runs vs 282 for the parent `v130_b_20000k`.
  - It is the only V131 walker that keeps the parent's hard-floor reliability (516 vs 515 of 576).
  - It finishes more disturbance tests (146 vs 128 of 288).
  - **The cost is speed:** about 13 % slower (0.36 vs 0.41 m/s sim).
- **Calm (`v131_calm_8000k`) is a close second on the soft rug and the fastest walker**, but it is the weakest on a slippery hard floor and with the weak right hip.
- **Steps (`v131_steps_24000k`) gains the least on soft floors**, but recovers from disturbances as well as smooth and stays fast.
- **All three strategies beat the parent on soft floors.** Most of that gain probably comes from training on soft floors at all. The extra rewards make a smaller difference between strategies. The clearest strategy effect is on the **thick rug**, where only smooth does well. Its final `v131_smooth_final_29556k` is the best there (64 vs 13 of 192).
- **Do not use V131 walkers on slippery hard floors (parquet).** All of them fall more often than the parent there (mu 1.0). Keep the parent for hard floors.

## What was trained
- **Parent:** `v130_b_20000k`, the most reliable V130 walker.
- **Runs:** three runs side by side for 9 h, about 29.4M steps each, in V130's training world, plus soft floors:
  - softer, sinking contact (up to 6 mm) and up to 6 mm of pile;
  - difficulty raised automatically; it reached the maximum in all three runs after about 6M steps.
  - Soft floors were in 60 % of episodes until 02:25, then 40 %, with the friction band narrowed from 0.9–2.2 to 0.9–2.0. The 02:13 review found the runs falling on a slippery hard floor, so this change was made in all three runs alike.
- **Each run also got one extra reward:**

| Strategy | Extra reward | Idea |
|---|---|---|
| **steps** | capture point: reward for putting the swing foot where it can catch the body's motion | a wrong step is fixed by the next step |
| **calm** | near-fall barrier: a cost that grows steeply as lean and rotation approach a fall, plus a stronger fall penalty | stay far from the edge |
| **smooth** | gentle commands: cost on fast joint-target changes and joint acceleration, lower impact allowance | no jerky moves that kick the robot off balance |

Nothing about the robot's controller changed. The walkers run on the same V124 launcher as V124–V130.

## Results (simulation, standing start, 12 s, real-servo timing)
- **Two sets of starting conditions:**
  - **ranking set (12,000,000):** the bests were picked on it, which flatters them;
  - **fresh set (13,000,000):** not used for picking.
- **The numbers below are the two sets combined.** Full tables are in `results/tables_v131.md`.
- **Hard floor:** mu 1.0 is slippery, 1.5 normal, 2.0 grippy.
- **Soft floors:**
  - "soft mild": slightly soft;
  - "rug soft": soft, 4 mm sink;
  - "rug thick": very soft, 6 mm sink and 6 mm pile.

| Walker | Hard floor mu 1.0 / 1.5 / 2.0 (of 192 each) | Hard total (of 576) | Soft mild / rug soft / rug thick (of 192 each) | Soft total (of 576) | Weak right hip (of 96) | Disturbance test (of 288) | Falls in first 2 s (hard, of 576) | Speed hard / rug (m/s sim) |
|---|---|---|---|---|---|---|---|---|
| parent `v130_b_20000k` | **170** / 178 / 167 | 515 | 173 / 96 / 13 | 282 | **88** | 128 | 15 | 0.412 / 0.336 |
| **`v131_smooth_4000k`** | 154 / 175 / **187** | **516** | **189 / 166** / 42 | **397** | 85 | **146** | 20 | 0.358 / 0.327 |
| `v131_smooth_final_29556k` | 141 / 176 / 173 | 490 | 175 / 141 / **64** | 380 | 86 | 123 | **12** | 0.332 / 0.302 |
| **`v131_calm_8000k`** | 123 / 172 / 179 | 474 | 182 / 160 / 25 | 367 | 78 | 136 | 26 | **0.446 / 0.384** |
| `v131_calm_final_29408k` | 136 / 166 / 177 | 479 | 177 / 137 / 5 | 319 | 83 | 142 | 30 | 0.425 / 0.380 |
| **`v131_steps_24000k`** | 137 / 172 / 185 | 494 | 178 / 126 / 31 | 335 | 86 | **146** | 18 | 0.434 / 0.382 |
| `v131_steps_final_29430k` | 134 / 168 / 170 | 472 | 172 / 125 / 17 | 314 | 84 | 136 | 38 | 0.399 / 0.347 |

The disturbance test is a push at 3 s, a toe trip at 6 s, and a slip or leg sag at 9 s, at mu 1.5.

### Which strategy did best, and why
- **Smooth:**
  - It is ahead on soft floors at almost every checkpoint, and it is the only strategy that handles the thick rug (16–22 of 96 at every checkpoint but one, vs 0–18 for the others).
  - Its runs end in a tip-over less often: 153 of 576 soft-floor runs for the best vs 242 for the parent.
  - **Speed caveat:** it also walks slower, and a slower gait is itself steadier on a sinking floor. Part of its advantage may be the speed, not only the gentler commands.
- **Calm:** good on the soft rug, the fastest, and it catches the most trips (73–75 % vs the parent's 64 %). The barrier did not lower its near misses much in training: 0.53 → 0.46 per episode, vs 0.55 → 0.49 for steps without the barrier. Its later checkpoints lost the thick-rug ability.
- **Steps:** the smallest soft-floor gain. Its best survives the most disturbances (81 % vs the parent's 76 %).
- **Plateau:** none of the runs improved after about 8–12M steps. Two of the three bests are early checkpoints:
  - smooth 4000k, after 1.2 h of training;
  - calm 8000k, after 2.4 h, both from before the 02:25 change.

  So the soft-floor skill is learned quickly. More hours mostly traded soft-floor ability against slippery-floor ability.

### How they fail on soft floors
In simulation almost every soft-floor failure is a **tip-over**: tilt stops outnumber breakage stops (hard impact or overloaded joint) 3 to 11 times. Breakage stops are rare for smooth (26 of 576 for its best vs 52 for the parent).

### Ranking note
The first morning ranking (`results/final_selection.md`) only compared the finals. Checkpoints were saved at slightly-off step counts, so the 4M checkpoints were skipped.

The corrected ranking (`results/final_selection_all.md`, `results/confirm_fresh_all.md`) covers 4000k … 28000k with the same tests and score, and confirms each new best on the fresh set. All three bests changed from the finals to earlier checkpoints.

## What to watch on the real rug
1. **The start.**
   - In simulation most soft-floor falls are tip-overs.
   - On the soft rug most falls come later in the walk. On the thick rug 25–45 % of them happen in the first 2 s, while the gait speeds up.
   - Note the time and direction of every fall.
   - If all walkers fall in the first 2–3 s, the problem is the launch on a soft floor, not the strategy.
2. **Which way it tips.**
   - **Forward or backward:** the sinking feet change the pitch. This is where smooth and calm should help.
   - **Sideways:** a weak right hip or the rug pile catching a foot.
   - Watch for the right foot dragging or catching the pile (toe trip). Calm caught the most trips in simulation.
3. **Drift.** On the soft rug in simulation, the walkers ended 18–41 cm to the right after 4–5 m, more than on the hard floor. The real robot already drifts right on a hard floor. Note the sideways distance at the end.
4. **Compare finished runs, not distance.** Smooth walks about 13 % slower, so it covers less rug in the same seconds. Count finished runs and falls.
5. **Rug softness.** The simulated rugs are a model with guessed softness:
   - **Same results for all walkers, parent included:** the real rug is probably firmer than "rug soft". Then the parent's better slippery-floor grip matters more.
   - **The feet visibly sink:** try `v131_smooth_final_29556k`, the thick-rug specialist.
6. **Battery.** Check the servo supply before each round (about 12 V; charge below about 11.5 V). A sagging battery makes every walker look worse, and the alternating order only partly evens that out.
7. **Keep V131 off slippery hard floors.** On the parquet, the parent stays the walker to use.

## Rug test order (also in COMMANDS_V131.md)
- **Same setup for every run:** the same rug, start mark, walking direction, seconds and wire handling.
- **Main comparison:** parent + the three bests, 3 rounds, with the order changing every round:
  - round 1: parent → steps → calm → smooth;
  - round 2: smooth → calm → steps → parent;
  - round 3: calm → parent → smooth → steps.
- **Optional:** the three finals with the parent again (rounds 4–6).
- **Running out of time:** do smooth 4000k vs parent first. That pair is the clearest comparison.

## Videos (`videos/`, also on the Desktop)
- **Layout:** the usual one: 3D view from behind on the green line with footprints, front and side views, top-down map, live stats, then the slow-motion 5 s launch with torso and joint plots.
- **Columns:** parent · steps 24000k · calm 8000k · smooth 4000k (bests).
- **Setup:** the same start for every column (seed 13,000,000, fixed before rendering). These are examples, not statistics.
- **Known quirk:** with four columns the front view in the launch section is narrow.

| Video | Floor | What happens at this start |
|---|---|---|
| `v131_hard.mp4` | hard, mu 1.5 | All four finish: parent 4.40 m, steps 4.36 m, calm 4.58 m (drifts 24 cm right), smooth 3.95 m (slower). |
| `v131_rug_soft.mp4` | rug soft, mu 1.6 | **The parent tips over at 11.4 s** after 4.24 m. All three V131 bests finish: steps 5.01 m (41 cm to the right), calm 4.72 m (23 cm right), smooth 4.15 m (straightest, 18 cm right). |

## Package (Desktop `BlueBot_V131_rug_20261220`)
- **Contents:** zip, sha256, `COMMANDS_V131.md` (install, parent check, servo link and power check, rehearsal, rug commands, test order), this report, the tables and the two videos.
- **Six walkers:**
  - `v131_smooth_4000k`, `v131_smooth_final_29556k`;
  - `v131_calm_8000k`, `v131_calm_final_29408k`;
  - `v131_steps_24000k`, `v131_steps_final_29430k`.
  - The parent `v130_b_20000k` is in the V130 package.
- **Checks done on the Mac:**
  - **Export:** each walker got the training settings of its own checkpoint. 4000k and 8000k carry the pre-02:25 settings.
  - **Parity:** the Pi controller gives the same observations, actions and servo targets as the simulator at mu 1.35, hard floor. 7/7 PASS for all six.
  - **Installer dry run in fake Pi homes:**
    - a home without the V124 launcher: launcher added, 6/6 self-tests PASS;
    - a home with V124–V130 installed: launcher identical and left alone, 6/6 PASS, and the parent check finds `v130_b_20000k`;
    - a home with a modified launcher: REFUSED;
    - a second install: REFUSED (add-only).
