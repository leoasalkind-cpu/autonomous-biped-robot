# V125 night + V126 friction models (12-17 22:16 → 12-18 17:30)

Everything here is simulation and export on the Mac. Nothing was sent to the Pi, and the Pi configuration is untouched.

## Bottom line for tonight's floor test
- **Try `v126_fric2_8000k` first** (trained on floor friction mu 2.0). It is the most even walker across the four frictions.
  - Full 12 s runs out of 96: 45, 75, 79 and 38 at mu 1.0, 1.5, 2.0 and 2.5.
  - Its worst friction (38/96) is the best worst case of all the walkers.
  - It ends at 0.50 m/s in simulation (≈ 37 cm/s real at the old 0.75 ratio).
- **Then bracket the floor's friction by how it fails** (from simulation; details below):
  - **It falls within about the first second:** the floor is less grippy. Go to `v126_fric1_8000k` (best at mu 1.0–1.5: 79 and 78 of 96).
  - **It walks 2–3 s, then tips, rolled sideways:** the floor is grippier. Go to `v126_fric2p5_10000k` (best at mu 2.0–2.5: 82 and 76 of 96).
- **Then try `v126_fric1p5_final_19285k`**, the best walker on its own friction:
  - 80/96 healthy, 39/48 with the weak hip;
  - the straightest (2.1 cm/m) and the longest distance (5.2 m in 12 s).
- **The commands and full test order** are in `COMMANDS_V126.md`.
- **All 10 walkers are packaged:**
  - 4 V126 finals, 3 per-arm bests (the fric1p5 best is its final), the V125 pick and both V125 finals.
  - Each passed the Pi-vs-simulator parity test at its trained friction (7/7) and the installer dry run.

## What was asked, and what was reached
| Goal (user, 12-17 ~22:00) | Result |
|---|---|
| A model that reaches 60 cm/s by really running | **Not reached.** `v125_run60` was forced to a 0.60 m/s top speed and given a flight reward up to 1.0, but it never ran. Both feet are off the ground about 1 % of the time, against 20 % in the running references. Its final ends at about 0.50 m/s sim (≈ 37 cm/s real) and completes 54 of 96 runs at random friction. With the real-servo speed limit and bus delay in the simulator, no running gait appeared. |
| A model that falls about 1 in 1000 walks | **Not reached.** The best result is 80–84 of 96 full runs (83–88 %) on the walker's own friction. The parent completed 59 % (stage 1, random friction). |
| Pick the best V125 model: reliability first, at least 30 cm/s real | `v125_stable_34000k`: 68 % full runs against the parent's 59 % (400 starts). It ends at 0.39 sim (≈ 29 cm/s real), just under the floor; see "Pick" below. |
| Four friction models (mu 1, 1.5, 2, 2.5) for 8 h, from the pick | Done, 08:36–16:36, 18.1–19.8 M steps each. Every arm's best checkpoint beats the parent on its own friction, by +15 to +54 full runs out of 96. |

## V125 (night of 12-17)
Two runs from `v124c_16000k`, 22:16 → 08:16:
- **`v125_stable`:** top 0.53 m/s, fall cost 30, impact cost above 2.4 bw, weak right hip in 65 % of episodes. Changes during the night: plan lead 0.03 from 15.0 M; startup share 0.9 from 28.9 M.
- **`v125_run60`:** top 0.60 m/s, plus a speed-top reward and a flight reward. Changes during the night: lead 0.10, flight reward 0.40 → 1.0, top-speed reward 0.25.

Results at the trained plan lead, random floor friction 0.5–1.2, self pace:

| Checkpoint | Lead | Healthy full | Weak hip full | End speed (median) | Distance | Drift |
|---|---|---|---|---|---|---|
| **`v125_stable_34000k` (pick)** | 0.03 | **273/400 (68 %)** | **103/200 (52 %)** | 0.391 | 4.21 m | 3.0 cm/m |
| `v125_run60_34000k` (runner-up) | 0.10 | 245/400 (61 %) | 94/200 (47 %) | 0.455 | 4.88 m | 3.3 cm/m |
| parent `v124c_16000k` | 0.06 | 237/400 (59 %) | 94/200 (47 %) | 0.445 | 4.69 m | 3.2 cm/m |
| `v125_stable_final_48752k` | 0.03 | 58/96 (60 %) | 30/48 (63 %) | 0.439 | 4.54 m | 4.1 cm/m |
| `v125_run60_final_47723k` | 0.10 | 54/96 (56 %) | 20/48 (42 %) | 0.504 | 5.24 m | 3.4 cm/m |

**Pick:**
- At 08:16, the automatic selection picked `v125_stable_34000k` (score 0.627, end 0.431).
- At 15:49 I found that every evaluation until then had run the speed plan at the simulator's default lead, 0.06. This includes stage 1 and every review. The pick was trained at 0.03, and `run60` at 0.10.
- `eval_v125.py` now uses each checkpoint's trained lead (`--gov own`, the default), and all of stage 2 ran that way.
- At its own lead, the pick is still the most reliable V125 checkpoint, but it ends at 0.391 m/s instead of 0.431. That is 1 cm/s under the 0.40 sim floor (≈ 30 cm/s real).
- The V126 children trained from it are all above the floor.

## V126: four friction models from the pick
**Training:**
- 08:36 → 16:36, 8 h, two environments per run, about 680 steps/s.
- Each run uses the pick's settings at 34000k: lead 0.03, startup share 0.9, fall cost 30, impact cost 1.0, weak hip 65 %.
- The floor friction is fixed: `fric_mu` = the arm's mu ± 0.01, with condim 4 and the friction study's torsion for that mu. The parent trained on random 0.5–1.2 (condim 3).
- One reward change during the run: `v126_fric1` speed-top reward 0.08 → 0.04 at 10.8 M (it was speeding up without completing more runs).

**Stage 2** (16:36–16:50, orchestrator): every checkpoint on its own friction, 96 healthy + 48 weak-hip starts. Selection rule as in stage 1: score = 0.6 × healthy share + 0.4 × weak share, among checkpoints whose median end speed is at least 0.40 m/s sim.

| Arm (floor mu) | Best checkpoint: healthy / weak / end speed | Final: healthy / weak / end speed | Parent on the same floor |
|---|---|---|---|
| fric1 (1.0) | **`8000k`: 79/96, 34/48, 0.46** | `final_19837k`: 67, 33, 0.47 | 64, 28, 0.40 |
| fric1p5 (1.5) | **`final_19285k`: 80/96, 39/48, 0.51** (= best) | same | 61, 31, 0.44 |
| fric2 (2.0) | **`8000k`: 79/96, 40/48, 0.50** | `final_18945k`: 67, 33, 0.50 | 53, 22, 0.41 |
| fric2p5 (2.5) | **`10000k`: 76/96, 35/48, 0.41** | `final_18141k`: 66, 33, 0.45 | 22, 13, 0.36 |

- **fric2p5:** `8000k` is more reliable (83/96, 41/48), but it ends at 0.35 m/s (≈ 26 cm/s real), below the floor. It is not packaged.
- **Three of the four arms peaked mid-run (8–10 M steps), then lost 10–12 full runs by the end** while getting a little faster. fric1p5 stayed at 72–80 of 96 throughout and was best at its final.
- Full per-checkpoint tables: `results/stage2_selection.md`.

### On every floor friction (the 4 × 4 matrix and more)
Healthy servos, full 12 s runs out of 96 (median end speed, m/s sim). The same 96 starts are used in every cell.

| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Sum /384 | Weak hip, sum /192 |
|---|---|---|---|---|---|---|
| `v126_fric2_8000k` | 45, 0.47 | 75, 0.50 | 79, 0.50 | 38, 0.44 | 237 | 113 |
| `v126_fric1_8000k` | **79**, 0.46 | 78, 0.48 | 60, 0.49 | 19, 0.44 | 236 | 106 |
| `v126_fric2p5_10000k` | 34, 0.46 | 67, 0.49 | **82**, 0.47 | 76, 0.41 | **259** | **121** |
| `v126_fric1p5_final_19285k` | 51, 0.49 | **80**, 0.51 | 58, 0.51 | 20, 0.40 | 209 | 104 |
| `v126_fric1_final_19837k` | 67, 0.47 | 73, 0.49 | 48, 0.47 | 14, 0.35 | 202 | 94 |
| `v126_fric2_final_18945k` | 20, 0.48 | 60, 0.51 | 67, 0.50 | 27, 0.47 | 174 | 87 |
| `v126_fric2p5_final_18141k` | 12, 0.50 | 40, 0.51 | 73, 0.49 | 66, 0.45 | 191 | 92 |
| parent `v125_stable_34000k` | 64, 0.40 | 61, 0.44 | 53, 0.41 | 22, 0.36 | 200 | 94 |
| `v125_stable_final_48752k` | 68, 0.44 | 77, 0.43 | 58, 0.42 | 22, 0.36 | 225 | 104 |
| `v125_run60_final_47723k` | 57, 0.50 | 67, 0.52 | 53, 0.50 | 17, 0.47 | 194 | 67 |
| `v126_fric2p5_8000k` (not packaged: slow) | 36, 0.39 | 65, 0.38 | 84, 0.38 | **83**, 0.35 | 268 | – |

- **Each walker is a specialist.**
  - Away from its own friction a walker loses runs quickly. For example, `fric2_final` gets 67 at mu 2.0 but 20 at mu 1.0, and `fric2p5_final` gets 66 at mu 2.5 but 12 at mu 1.0.
  - The mid-run bests hold up better on frictions they did not train on: `fric2_8000k` 237 against 174 for its final; `fric1_8000k` 236 against 202.
- **Why `fric2_8000k` first rather than `fric2p5_10000k`.** `fric2p5_10000k` has the higher sum: it is ahead from mu 2.0 up (82 vs 79, and 76 vs 38 at mu 2.5). But it is behind below that (34 vs 45 at mu 1.0, 67 vs 75 at mu 1.5), drifts more (6.9 cm/m) and ends at only 0.41 m/s on its own floor. Starting in the middle also tells you which direction to go next. If you expect the floor to be very grippy, start with `fric2p5_10000k` instead.
- **The weak right hip** now costs most walkers 0–10 % of their runs (`v125_run60_final`: 31 %), far less than V124's 20–30 points. The ranking is the same as with healthy servos.
- **On mu 2.5, every walker that did not train there mostly ends in tilt stops** (46–72 of 96), and none completes more than 38. If the real floor is that grippy, only the fric2p5 walkers can manage it.

### What a friction mismatch looks like (`results/friction_signs_v126.md`)
24 starts per case, healthy servos.

| Case | Full | How the failed runs end | Median time of the stop | Torso at the stop |
|---|---|---|---|---|
| `fric2_8000k` on a *less* grippy floor (mu 1.0) | 10/24 | 14 collapses, 0 tilt stops | 1.3 s | pitched forward 15°, roll 5° |
| `fric2p5_10000k` on a *less* grippy floor (mu 1.0) | 8/24 | 16 collapses, 0 tilt stops | 0.9 s | forward 14°, roll 3° |
| `fric2_8000k` on a *more* grippy floor (mu 2.5) | 8/24 | 2 collapses, 14 tilt stops | 3.0 s | forward 16°, roll 9° |
| `fric1_8000k` on a *more* grippy floor (mu 2.5) | 5/24 | 3 collapses, 16 tilt stops | 2.1 s | leaning back 28°, roll 12° |
| `fric2_8000k` on its own floor (mu 2.0) | 19/24 | 2 collapses, 3 tilt stops | 8.3 s | – |

- **Too little grip:** the walker collapses during its first steps (under about 1.3 s). "Collapse" is the simulator's body-collapse or over-3-bw impact stop.
- **Too much grip:** it walks 2–3 s and then tips with a clear sideways roll.
- **Loaded-foot sliding does not separate the two cases** (8–12 cm/s in all of them). The early collapse is therefore not simply visible foot slip, and the cue to watch for is the timing.

## Videos (`videos/`, also on the Desktop)
Usual layout:
- 3D view from behind on the green start line, with footprints;
- front and side views;
- the map with the torso path;
- then the slow-motion first 5 s with torso pitch and roll and the joint plots.

Each video is one standing start (seed 12618), self pace at the trained lead, 12 s, so one video is one example and not a rate.

| Video | Columns (outcome of this one start) |
|---|---|
| `v126_mu1.0.mp4` | parent 3.9 m · fric1 8000k 4.4 m · fric1 final 4.4 m (all complete) |
| `v126_mu1.5.mp4` | parent 3.9 m · fric1p5 final 5.0 m (both complete) |
| `v126_mu2.0.mp4` | parent 3.7 m · fric2 8000k 4.7 m · fric2 final collapses at 4.5 s |
| `v126_mu2.5.mp4` | parent 3.2 m · fric2p5 10000k 3.6 m · fric2p5 final 3.9 m (all complete) |
| `v125_finals.mp4` (random mu, here 0.87) | pick 3.7 m · stable final collapses at 4.9 s · run60 final 4.4 m |

## Pi package (`~/Desktop/BlueBot_V126_friction_20261218/`)
- **What it contains:** `bluebot_v126_friction_20261218.zip` + `.sha256`, `COMMANDS_V126.md`, this report and the videos.
- **The ten walkers:**
  - exported by `pi_v126/export_v126.py`;
  - each walker's speed plan (lead 0.03; `run60` 0.10) is taken from its own training history (`cfg_hist`), not from the latest settings file;
  - the trained friction is recorded in `run_family.json` → `source`.
- **The Pi code** is the V124 package's `ppo_run_v124.py`, `family_ref.py` and `speed_gov.py`, byte for byte. No Pi code changed.
- **Parity test** (`pi_v126/test_v126_vs_sim.py`, now in the simulator at each walker's trained friction; results in `results/parity_v126_mu/`): **10/10 walkers 7/7 PASS.** Checked:
  - the controller's observation against the simulator's (≤ 1e-15);
  - its action against SB3 (≤ 4e-7);
  - the servo targets;
  - the planned speed, period and speed estimate (exact);
  - the speed plan against the trained settings;
  - the 85° knee.
- **Installer dry run** (fake Pi home: the 12-17 Pi snapshot plus the shared deploy config):
  - fresh tree: 10/10 self-tests PASS;
  - second install: refused;
  - on top of the installed V124 package: "already installed (identical)" ×3, 10/10 PASS;
  - with a modified `ppo_run_v124.py`: refused, nothing installed.

## Caveats
- **Friction in the simulator** is MuJoCo sliding friction with condim 4 and the friction study's torsion. The real floor's "mu" on this scale is unknown, and that is what tonight's bracket is for.
- **The 0.75 real/sim speed ratio** comes from older walkers. The V124/V125 floor logs have not been analysed yet.
- **The V124 commands' `--no-motion-stops`** is kept in the commands, as before. The Pi's tilt stop is then off, so the "tips at 2–3 s" sign shows up as a tip, not as a tilt-stop message.

## Files
`speedsters/v125_20261217/`:
- `REVIEWS_V125.md`: every review, with its reasons;
- `results/stage1_selection.md` and `results/stage2_selection.md`;
- `results/tables_v126.md`: all the tables above;
- `results/friction_signs_v126.md`;
- `results/eval/` (`s1g_*`, `v126_*`, `xmu_*`);
- `wrapup_v126.py`;
- `pi_v126/`;
- `videos/`.
