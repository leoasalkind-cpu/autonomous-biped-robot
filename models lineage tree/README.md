# Models lineage tree

Every Blue Bot controller trained from the first attempt (V1, 2026-11-19) to the newest models (V131, 2026-12-20): **226 models**, each
linked to the checkpoint it was trained from. Everything was trained in simulation; the marks show which ones ran on the real robot.

| File | What it is |
|---|---|
| this page | the overview: the main line and the major branches, and which model is the newest / best |
| [`TREE.md`](TREE.md) | **the full tree**: every model under its parent, with date, what changed, and marks |
| [`tree_by_era.md`](tree_by_era.md) | the full tree as diagrams, one per era |
| [`reward_functions.md`](reward_functions.md) | **the exact reward functions** (LaTeX) of the main improvements, with every coefficient |
| [`lineage.csv`](lineage.csv) / [`lineage.json`](lineage.json) | one row per model: parents, folder, key checkpoints, change, outcome, status, sources |

**How to read the tree**

- An arrow `A → B` means B was trained **starting from A's weights** (a fine-tune or a continued run). Some models are also *composed*
  with frozen parts of others (e.g. a stop or turn network wrapped around a walk policy); the full tree lists those as `(+ X)`.
- A dashed **new start** arrow means the next model was trained **from random weights**. It continued the project, but did not inherit
  the network. This happened twice: V1 → V2 (new controller design) and V113 → V120/V122 (imitation restart).
- **★** best of its round / promoted / recommended. **◆** ran on the real robot (deployed to the Pi, floor or rug test).
  **·** not better than its parent, superseded or abandoned.
- Paths are relative to `blue_bot_models/` (the published copy of the training workspace). Intermediate checkpoints of runs from
  12-08 onward are in the release [`checkpoints-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221).

## Overview: the main line and the major branches

```mermaid
flowchart TD
  subgraph E1["Era 1 (11-19 → 11-23)"]
    n_V1["V1 · PPO from scratch<br/>11-19"]
    n_V2["V2 · residual over a stepping reference<br/>11-19"]
    n_GoalV2["Goal V2 · first deployed walker<br/>11-20"]
    n_V04_A["V04-A · impact-robust<br/>11-22"]
    n_V05_A["V05-A · safe acceleration (frozen base)<br/>11-22"]
    n_V06_A2["V06-A2 · stable startup<br/>11-22"]
    n_V06_B3_A["V06-B3-A · cruise residual<br/>11-23"]
  end
  subgraph E3["Era 3 (11-29 → 12-03)"]
    n_V8_C["V8-C · friction<br/>11-30"]
    n_V9_B["V9-B · reward branch<br/>12-01"]
    n_V11_V9B_C1["V11 C1<br/>12-02"]
    n_V12_CL["V12 CL · curriculum lanes<br/>12-02"]
    n_V13_CL_straight["V13 CL straight<br/>12-03"]
    n_V13_CL_clearance["V13 CL clearance<br/>12-03"]
  end
  subgraph E4["Era 4 (12-04 → 12-08)"]
    n_V14_B["V14-B · clearance 30-75 mm<br/>12-04"]
    n_V17_T["V17 turn<br/>12-05"]
    n_V17_Sres["V17 stop (hybrid)<br/>12-05"]
    n_TurnV3["Turn V3 · 90°<br/>12-05"]
    n_V19_sess_w6000k["V19 session walker w6000k<br/>12-06"]
    n_V21["V21-V23 · human gait (Pi-infeasible)<br/>12-07"]
  end
  subgraph E5["Era 5 (12-08 → 12-13)"]
    n_V13_2["V13.2 / V13.3<br/>12-09"]
    n_V13_line30p_slope["V13 line · straight footprints<br/>12-09"]
    n_V31["V31<br/>12-10"]
    n_V40["V40<br/>12-11"]
    n_V41_2["V41.2 · best straight walker<br/>12-11"]
    n_V50_8["V50 · friction lock<br/>12-12"]
    n_V60_2["V60.2 · pitch hub<br/>12-12"]
    n_V63_1["V63.1 · pitch + clearance<br/>12-13"]
    n_V65_R1454["V65 · turn/stop loop<br/>12-13"]
  end
  subgraph E6["Era 6 (12-13 → 12-16)"]
    n_V80["V80 · precise speedster<br/>12-13"]
    n_V83b["V83b · exact angle<br/>12-15"]
    n_V100["V100 · runner<br/>12-13"]
    n_V102["V102 · perfect angle<br/>12-14"]
    n_V107["V107 · sprint pick<br/>12-15"]
    n_V109R["V109R · GAIT25<br/>12-15"]
    n_V113["V113 · heading cost<br/>12-16"]
  end
  subgraph E7["Era 7 (12-17 → 12-20)"]
    n_V120["V120 · run imitation<br/>12-17"]
    n_V122["V122 · imitation student<br/>12-17"]
    n_V124["V124 · walk-to-run ramp<br/>12-17"]
    n_V124c["V124c · self-paced<br/>12-17"]
    n_V125_stable["V125 stable<br/>12-17"]
    n_V126_fric1["V126 · friction band<br/>12-18"]
    n_V127a["V127a · recovery<br/>12-18"]
    n_V130b["V130b · most reliable<br/>12-19"]
    n_V131_steps["V131 steps · capture point<br/>12-19"]
    n_V131_calm["V131 calm · near-fall barrier<br/>12-19"]
    n_V131_smooth["V131 smooth · gentle commands ★<br/>12-19"]
  end
  n_V1 -.->|new start| n_V2
  n_V2 --> n_GoalV2
  n_GoalV2 --> n_V04_A
  n_V04_A --> n_V05_A
  n_V05_A --> n_V06_A2
  n_V06_A2 --> n_V06_B3_A
  n_V06_A2 --> n_V8_C
  n_V8_C --> n_V9_B
  n_V9_B --> n_V11_V9B_C1
  n_V11_V9B_C1 --> n_V12_CL
  n_V12_CL --> n_V13_CL_straight
  n_V12_CL --> n_V13_CL_clearance
  n_V13_CL_clearance --> n_V14_B
  n_V13_CL_straight --> n_V17_T
  n_V13_CL_straight --> n_V17_Sres
  n_V17_T --> n_TurnV3
  n_V13_CL_clearance --> n_V19_sess_w6000k
  n_V13_CL_clearance --> n_V21
  n_V13_CL_straight --> n_V13_2
  n_V13_CL_straight --> n_V13_line30p_slope
  n_V13_line30p_slope --> n_V31
  n_V31 --> n_V40
  n_V40 --> n_V41_2
  n_V13_CL_clearance --> n_V50_8
  n_V50_8 --> n_V60_2
  n_V60_2 --> n_V63_1
  n_TurnV3 --> n_V65_R1454
  n_V60_2 --> n_V80
  n_V80 --> n_V83b
  n_V60_2 --> n_V100
  n_V100 --> n_V102
  n_V102 --> n_V107
  n_V107 --> n_V109R
  n_V109R --> n_V113
  n_V113 -.->|new start| n_V120
  n_V120 -.->|new start| n_V122
  n_V122 --> n_V124
  n_V124 --> n_V124c
  n_V124c --> n_V125_stable
  n_V125_stable --> n_V126_fric1
  n_V126_fric1 --> n_V127a
  n_V127a --> n_V130b
  n_V130b --> n_V131_steps
  n_V130b --> n_V131_calm
  n_V130b --> n_V131_smooth
  classDef star fill:#dff3e4,stroke:#2e7d32
  class n_V131_smooth,n_V130b,n_GoalV2,n_V05_A,n_V13_CL_straight,n_V13_CL_clearance,n_V41_2,n_V60_2 star
```

## The main line, step by step

| Step | Model (checkpoint) | Date | What changed | Result |
|---|---|---|---|---|
| 1 | V1 (`walk_v1`) | 11-19 | PPO from random weights, joint-position actions | never learned to walk: 81 % of simulated episodes ended on the hardware-safety stops (1 ms foot-force spikes above 3 body weights) |
| 2 | V2 → **Goal V2** (`walk_v2_goal2_5m`) | 11-19 → 11-20 | new design: a stepping reference gait + a learned 0.25 rad residual; goal reaching; robust servo/bus model | the deployed reference walker (◆); V2-SC was the first policy on the real floor (11-20) |
| 3 | V04-A 500K → **V05-A 450K** | 11-22 | impact-aware touchdown costs; safe acceleration to 0.065 m/s | V05-A became the frozen base of every composite through V23 |
| 4 | V06-A2 400K → V06-B3-A 300K | 11-22 → 11-23 | composites: frozen V05-A + a startup correction + a cruise residual | stable startup (◆ V06-A2); 0.070 m/s mastered in sim |
| 5 | V8-C → V9-B → V11 C1 → V12 CL | 11-30 → 12-02 | the whole walker retrained: friction bands, a new reward (steps, progress, grip, straightness), clearance / straightness / width stages, curriculum lanes | V8-C and V9-B ran on the Pi |
| 6 | **V13 CL straight 4000k / CL clearance 3500k** | 12-03 | ten curriculum arms (width, straight, speed, clearance, step length) | the two reference walkers everything later grew from (◆) |
| 7 | V14 → V19 | 12-04 → 12-06 | skills on V13: clearance, stop (V17 hybrid stop ◆), walking turn (Turn V3), session walkers that combine walk + turn + stop | stop PASS on the floor 12-05; `v19_sess_t17p50` = physical baseline |
| 8 | V21 → V23 | 12-07 → 12-08 | human-like gait with 40 mm foot lift | dead end: 0/160 under the Pi's joint-speed limits |
| 9 | V13 line → V31 → **V41.2** | 12-09 → 12-11 | footprint-line and heading rewards for straight walking | best straight walker; on the real floor 12-12 it walked fast and handled the rug, with corrections (◆) |
| 10 | V50 → **V60.2** → V63.1 | 12-12 → 12-13 | friction band, body-pitch band 8-13°, clearance gate | V60.2 walked the real rug assisted at ~10° pitch, ~5 cm/s (◆) |
| 11 | V80 / V100 → V102 → V107 → V109R → V113 | 12-13 → 12-16 | the "speedsters": speed stages, perfect-angle target, imitation of a real held walk, heading cost | V107 w1 on the real rug: "very stable, barely needed support" (◆); V113 w1 the last and best runner of this line in sim |
| 12 | V120 → **V122** (new start) | 12-17 | trained from random weights to imitate hand-built running "teacher" gaits (from a Muybridge photo series) | on a wire 12-17 it lost balance every run (◆) |
| 13 | V124 → V124b → V124c → V125 stable → V126 | 12-17 → 12-18 | walk → fast walk → run ramp from standing, speed governor, fall/impact costs, friction | V125 stable 274/400 vs 237 in sim |
| 14 | V127a → **V130b** (`v130_b_20000k`) | 12-18 → 12-19 | random pushes, trips, slips and leg sags; exploration; back-to-walk bonus | the most reliable walker in sim: 515/576 normal walks |
| 15 | **V131 smooth / calm / steps** | 12-19 → 12-20 | soft, sinking floors + one extra reward each: gentle commands / near-fall barrier / capture-point stepping | **`v131_smooth_4000k`** is the simulation pick: soft floors 397/576 vs 282 for V130b, hard floor unchanged, 13 % slower |

## Which model is newest and best

- **Newest:** V131 (12-20). Simulation pick **`v131_smooth_4000k`**
  (`blue_bot_models/speedsters/v131_20261219/runs/v131_smooth/checkpoints/`). Its parent **`v130_b_20000k`** is the most reliable
  walker on hard floors. The thick-rug specialist is `v131_smooth_final_29556k`.
- **Not yet on the robot:** nothing from V124 to V131 has been floor-tested, because the robot's servo supply and USB link failed on
  12-19. Their Pi bundles, parity tests and command sheets are ready (`speedsters/v1*/pi_v1*`).
- **Best results on the real robot so far:** V107 w1 on the rug (12-15: "very stable, barely needed support", almost fell backward 3×), V41.2 on the floor (12-12, fast and
  straight with corrections), and the V17 hybrid stop (12-05, PASS).

## Where the numbers come from

The tree was rebuilt from the training workspace itself: run metadata (`meta.json`, `train_state.json` start/fork fields,
`parent_choice.json`, Pi bundle `run_family.json` "source" fields), the selection files, and each experiment's REPORT / REVIEWS files.
`lineage.json` lists the sources for every model, with a confidence of `file` (read from run files), `notes` (from the project notes
only) or `inferred`. Known gaps: the run folders of V1–Goal V2 are not in the workspace (their order is inferred from the code), and a
few real-robot outcomes from 12-12/13 are recorded only in the notes.
