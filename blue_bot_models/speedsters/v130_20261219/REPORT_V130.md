# V130: "more stable no matter what happens" (12-19 16:38 → 22:38), report

Everything here is simulation on the Mac. Nothing was sent to the Pi.

## Short answer
- **Try `v130_b_20000k` first on the floor, then `v130_a_24000k`.** Run their parent `v127_a_16000k` (V127 package) on the same day as the comparison.
- **`v130_b_20000k` is the most reliable walker so far in simulation:**
  - 515 of 576 normal runs vs 472 for its parent;
  - fewer than half the startup falls (15 vs 35);
  - slightly better with disturbances.
  - It is about 12 % slower (0.415 vs 0.469 m/s sim).
- **`v130_a_24000k` recovers best** (130 vs 113 of 288 disturbance tests) and is as fast as the parent.
- **The recovery gain is real but small.** More exploration helped a little. The back-to-walk bonus did not help recovery.
- **Warning for the rug:** these walkers, like all the earlier ones, mostly fall on a soft, sinking floor in simulation. Tonight's V131 is about that.

## What was trained
Two runs from `v127_a_16000k` (the best V127 walker), 6 h and about 27.5M steps each, in V127's training world:
- disturbances in 70 % of episodes (push / trip / slip / leg sag), adaptive strength;
- 0.8 s of recovery freedom;
- friction band mu 0.9–1.8;
- weak right hip in 65 % of episodes.

New in V130:

| Run | Change |
|---|---|
| `v130_a` | **More exploration only:** action noise raised (log_std +0.4, std 0.08 → 0.11), a small entropy bonus (0.001), noise capped at std 0.17. V127's walkers had almost stopped exploring, so they could not discover new recovery moves. |
| `v130_b` | The same exploration **plus a back-to-walk bonus**: +2 if, 1 s after a disturbance, the robot is back in balanced walking (lean and roll within 10°, rotation ≤ 2.4 rad/s, speed ≥ 60 % of the plan), and a small upright reward during the 0.8 s after a disturbance. |

Nothing about the robot's controller changed. The walkers run on the same V124 launcher as V124–V127.

## Results (simulation, standing start, 12 s, real-servo timing)
Each test ran on two sets of starting conditions:
- **the ranking set (12,000,000):** the checkpoints were picked on it, which flatters them;
- **a fresh set (13,000,000):** not used for picking.

The fair numbers are the two sets **combined**. Full tables are in `results/tables_v130.md`.

| Walker | Normal walking, mu 1.0 / 1.5 / 2.0 (of 192 each) | Total (of 576) | Weak right hip (of 96) | Disturbance test, full runs (of 288) | Disturbances survived | Trips survived | Falls in first 2 s | End speed |
|---|---|---|---|---|---|---|---|---|
| parent `v127_a_16000k` | 150 / 173 / 149 | 472 | 84 | 113 | 74 % | 61 % | 35 | 0.469 |
| **`v130_b_20000k`** | **170 / 178 / 167** | **515** | 88 | 128 | 76 % | 64 % | **15** | 0.415 |
| **`v130_a_24000k`** | 161 / 173 / 162 | 496 | **90** | **130** | 77 % | **66 %** | 23 | 0.476 |
| `v130_a_final_27644k` | 158 / 181 / 147 | 486 | 85 | 119 | 74 % | 64 % | 28 | 0.488 |
| `v130_b_final_27464k` | 144 / 177 / 152 | 473 | 86 | 131 | 77 % | 64 % | 25 | 0.388 |

The disturbance test is a push of 0.24 m/s at 3 s, a toe trip at 6 s, and a slip or leg sag at 9 s, at mu 1.5.

### Did more exploration help recovery?
- **A little.** Over 288 disturbance tests, both bests finish 15–17 more runs than the parent (+5 percentage points). They survive 76–77 % of disturbances vs 74 %, and trips 64–66 % vs 61 %.
- **The gain sits almost entirely in the fresh set:** 86–91 vs 73 of 192 there, and about none in the ranking set (39–42 vs 40 of 96). Different push directions per set are the likely reason.
  - The mid-run reviews looked only at the fresh set, so they overstated the gain (+11 of 96).
- **In training,** the share of disturbances survived stayed at 73 % the whole time. The difficulty level crept up slightly in run A's last 4M steps.

### Did the back-to-walk bonus help?
- **No, not for recovery.** Run B was back in balanced walking after 85–87 % of survived disturbances, the same as run A (87–88 %, where the check is only measured), and it recovered no better.
- **What run B gained is normal-walking reliability:** +43 of 576, and half the startup falls.
- **But B became slower:** its speed in training fell from 0.45 to 0.39 m/s, and its final is below the 0.40 m/s floor used to rank checkpoints. The bonus may have favoured a calmer, slower gait.

### Exploration did not destabilise walking
- The noise reached its cap after about 20M steps.
- Normal walking stayed at or above the parent's level in both runs, and run A kept its speed.

## What this means for the real floor
- **First choice, `v130_b_20000k`:** if falls happen mainly in the first seconds or during ordinary walking, this is the one to beat.
- **Second, `v130_a_24000k`:** recovers best and keeps the parent's speed. Try it if `v130_b_20000k` is too slow, or if the falls come from stumbles mid-walk.
- **Soft floors:** a probe made for tonight's V131 shows every current walker (V127, V130) fails on a simulated soft, sinking contact:
  - about 13–17 of 48 runs finish, vs about 40 on a hard floor;
  - none finish on a thick soft rug.

  If the real rug is soft, expect tip-overs within a few seconds. V131 (training tonight, parent `v130_b_20000k`) trains on soft floors.

## Videos (`videos/`, also on the Desktop)
- **Layout:** the usual one: 3D view from behind on the green line with footprints, front and side views, top-down map, live stats, then the slow-motion 5 s launch with torso and joint plots.
- **Setup:** all use the same start (seed 13,000,000, fixed before rendering) at mu 1.5. One start per video, so these are examples, not statistics.

| Video | Columns | What happens at this start |
|---|---|---|
| `v130_A_clean.mp4` | parent · `v130_a_24000k` · `v130_a_final_27644k` | The parent and the final finish (4.8 and 5.2 m). `v130_a_24000k` trips the simulator's breakage check (a hard impact or an overloaded joint) at 2.1 s, a startup fall. It has 23 of these in its 576 normal runs, vs 35 for the parent. |
| `v130_A_disturbed.mp4` | the same three, with the disturbance test | The parent survives all three disturbances. `v130_a_24000k` has the same 2.1 s startup fault. The final tips over 1 s after the push. |
| `v130_B_clean.mp4` | parent · `v130_b_20000k` · `v130_b_final_27464k` | All three finish. The B walkers are slower (4.2–4.4 m vs 4.8 m). |
| `v130_B_disturbed.mp4` | the same three, with the disturbance test | The parent and the B final survive all three. `v130_b_20000k` tips over backward 1.2 s after the push. |

This start happens to favour the parent. Across the 576 + 288 test runs the V130 bests come out ahead, but not by a lot.

## Package (Desktop `BlueBot_V130_stable_20261219`)
- **Contents:** zip, sha256, `COMMANDS_V130.md` (install, servo link and power check, rehearsal, floor commands, test order), this report, the tables and the four videos.
- **Four walkers:** `v130_a_24000k`, `v130_a_final_27644k`, `v130_b_20000k`, `v130_b_final_27464k`. The parent is in the V127 package.
- **Checks done on the Mac:**
  - **Parity:** the Pi controller gives the same observations, actions and servo targets as the simulator at mu 1.35 (the band centre). 7/7 PASS for all four.
  - **Installer dry run in fake Pi homes:**
    - a home without the V124 launcher: launcher added, 4/4 self-tests PASS;
    - a home with V124 + V126 + V127 installed: launcher identical and left alone, 4/4 PASS;
    - a home with a modified launcher: REFUSED;
    - a second install: REFUSED (add-only).
