# BlueBot V12 held-out final (simulation only), run `DRY_resume`

Held-out FINAL seeds (1) x 2 mass placements (1.806 kg) x low / normal grips, 20 s Pi profile (0 -> 0.025 m/s at 0.010 m/s^2, then the Pi return to crouch); every policy on identical episodes; physical left / right (foot 0 = left). Simulation grips only.

## Selected checkpoints and hashes

| policy | checkpoint | swing lift (sim-only) | zip sha256 (= Pi policy.model_sha256) | vecnormalize sha256 | controller (_v12.json) sha256 |
|---|---|---|---|---|---|
| PARENT | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 0 mm | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `-` |
| C2 | `experiments/walk_v11/runs/p_v9b_6500k/C2/checkpoints/checkpoint_2000k` | 0 mm | `a47d69407021983cf108da3d77405db3c71eaeb01ce59e8863af17b328e40bdc` | `7dc389bbca349d2d` | `-` |
| V9B | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k` | 0 mm | `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420` | `a071d02725ef87b4` | `-` |
| AL | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 0 mm | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `-` |
| CL | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 0 mm | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `-` |
| AC | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 0 mm | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `-` |

## Clearance milestones

Feasibility (frozen before training): kinematic ceiling with the swing lift + the policy authority: 32.6 mm (the swing knee reaches its 67.7 deg limit along the reference IK; more lift does not raise the foot further); servo-speed-limited free-air reach of reference + lift saturates at 17.1 mm; the untrained parent trips the hardware-protection stop (impact / loaded overspeed) at 0.54 of episodes with a 20 mm lift. Trained ladder: [20] mm.

- **CL** (DEV, training): stages [(20, 0)] (H mm, lift mm); graduated: none at the top; re-screens: none

Milestones reached on the held-out episodes (>= 70 % of established swings of that foot clear it, both grips):

| policy | left foot | right foot |
|---|---|---|
| PARENT | none | none |
| C2 | none | none |
| V9B | none | none |
| AL | none | none |
| CL | none | none |
| AC | none | none |

## Summary (20 s, low + normal grips)

| metric | PARENT | C2 | V9B | AL | CL | AC |
|---|---|---|---|---|---|---|
| score12 | 0.715 | 0.705 | 0.648 | 0.715 | 0.715 | 0.715 |
| stops | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| protective stop (impact / overspeed) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| falls | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| travel m | 1.529 | 1.496 | 0.857 | 1.529 | 1.529 | 1.529 |
| startup travel (0-2.5 s) m | 0.158 | 0.162 | 0.089 | 0.158 | 0.158 | 0.158 |
| cruise travel m | 1.372 | 1.334 | 0.768 | 1.372 | 1.372 | 1.372 |
| clearance L mm | 13.3 | 12.5 | 5.4 | 13.3 | 13.3 | 13.3 |
| clearance R mm | 17.5 | 17.5 | 10.7 | 17.5 | 17.5 | 17.5 |
| 20 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20 mm hit R | 0.13 | 0.07 | 0.00 | 0.13 | 0.13 | 0.13 |
| 25 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 25 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 35 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 35 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| loaded forward landing L | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 |
| loaded forward landing R | 0.97 | 0.98 | 0.90 | 0.97 | 0.97 | 0.97 |
| swing toe-contact share L | 0.076 | 0.174 | 0.317 | 0.076 | 0.076 | 0.076 |
| swing toe-contact share R | 0.002 | 0.058 | 0.020 | 0.002 | 0.002 | 0.002 |
| kick-then-drag L | 0.37 | 0.83 | 0.56 | 0.37 | 0.37 | 0.37 |
| kick-then-drag R | 0.01 | 0.38 | 0.11 | 0.01 | 0.01 | 0.01 |
| loaded-foot slip mm/s | 17.4 | 19.6 | 14.5 | 17.4 | 17.4 | 17.4 |
| loaded-foot slip mm (raw, per walk) | 348 | 391 | 290 | 348 | 348 | 348 |
| swing-toe drag share | 0.070 | 0.070 | 0.097 | 0.070 | 0.070 | 0.070 |
| touchdown leg lean vs neutral L deg (+ out) | -5.4 | -4.8 | -7.5 | -5.4 | -5.4 | -5.4 |
| touchdown leg lean vs neutral R deg | -4.5 | -3.0 | -4.3 | -4.5 | -4.5 | -4.5 |
| touchdown frontal angle L deg (absolute) | -11.8 | -11.2 | -13.9 | -11.8 | -11.8 | -11.8 |
| touchdown frontal angle R deg | -10.5 | -9.0 | -10.3 | -10.5 | -10.5 | -10.5 |
| stance lean L deg | -6.7 | -6.3 | -9.1 | -6.7 | -6.7 | -6.7 |
| stance lean R deg | -5.4 | -4.5 | -5.5 | -5.4 | -5.4 | -5.4 |
| common-mode lean deg (double support) | -4.1 | -3.4 | -5.3 | -4.1 | -4.1 | -4.1 |
| weight-transfer (differential) |deg| | 1.0 | 1.2 | 1.6 | 1.0 | 1.0 | 1.0 |
| width / standing width L | 0.75 | 0.80 | 0.64 | 0.75 | 0.75 | 0.75 |
| width / standing width R | 0.70 | 0.76 | 0.62 | 0.70 | 0.70 | 0.70 |
| cross-track peak m | 0.218 | 0.185 | 0.100 | 0.218 | 0.218 | 0.218 |
| end drift m | 0.213 | 0.175 | 0.095 | 0.213 | 0.213 | 0.213 |
| heading max deg | 4.2 | 4.2 | 4.4 | 4.2 | 4.2 | 4.2 |
| bilateral clean steps | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 |
| max forward pitch deg | 8.5 | 8.0 | 5.8 | 8.5 | 8.5 | 8.5 |
| return-to-crouch success | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| startup phase | 0.72 | 0.77 | 0.73 | 0.72 | 0.72 | 0.72 |
| cruise phase | 0.86 | 0.85 | 0.75 | 0.86 | 0.86 | 0.86 |
| swing lift mm (sim-only) | 0 | 0 | 0 | 0 | 0 | 0 |

## Low vs normal grip

| policy | score12 low / normal | stops low / normal | slip mm/s low / normal | weak 20 mm hit low / normal | cm lean low / normal |
|---|---|---|---|---|---|
| PARENT | 0.696 / 0.733 | 0.00 / 0.00 | 21.0 / 13.9 | 0.00 / 0.00 | -4.1 / -4.1 |
| C2 | 0.687 / 0.723 | 0.00 / 0.00 | 23.7 / 15.5 | 0.00 / 0.00 | -3.4 / -3.4 |
| V9B | 0.648 / 0.648 | 0.00 / 0.00 | 17.8 / 11.2 | 0.00 / 0.00 | -5.3 / -5.2 |
| AL | 0.696 / 0.733 | 0.00 / 0.00 | 21.0 / 13.9 | 0.00 / 0.00 | -4.1 / -4.1 |
| CL | 0.696 / 0.733 | 0.00 / 0.00 | 21.0 / 13.9 | 0.00 / 0.00 | -4.1 / -4.1 |
| AC | 0.696 / 0.733 | 0.00 / 0.00 | 21.0 / 13.9 | 0.00 / 0.00 | -4.1 / -4.1 |

## Paired differences vs the parent (mean [95 %], identical episodes)

| policy | score12 | stopped | broke | travel_m | weak_hit20 | weak_hit25 | clear_med_mm_L | clear_med_mm_R | lean_absdev_deg_L | lean_absdev_deg_R | cm_lean_absmean_deg | width_ratio_L | width_ratio_R | slip_rate | slip_mm | weak_toe_share | kick_drag_L | kick_drag_R | xt_final_abs_m | ret_success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | -0.010 [-0.011, -0.008] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.0 [-0.0, -0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.8 [-1.4, -0.1] | +0.1 [-0.3, +0.5] | -0.7 [-0.9, -0.4] | -1.5 [-1.6, -1.4] | -0.7 [-0.7, -0.7] | +0.048 [+0.046, +0.051] | +0.056 [+0.048, +0.063] | +2.2 [+1.5, +2.9] | +43.2 [+29.3, +57.2] | +0.099 [+0.094, +0.103] | +0.5 [+0.4, +0.5] | +0.4 [+0.3, +0.4] | -0.038 [-0.062, -0.015] | +0.0 [+0.0, +0.0] |
| V9B | -0.067 [-0.088, -0.046] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.7 [-0.7, -0.7] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -7.9 [-8.5, -7.3] | -6.7 [-7.1, -6.4] | +2.1 [+2.0, +2.2] | -0.2 [-0.3, -0.1] | +1.2 [+1.1, +1.2] | -0.102 [-0.110, -0.095] | -0.075 [-0.079, -0.071] | -2.9 [-3.4, -2.5] | -58.6 [-67.1, -50.2] | +0.241 [+0.223, +0.259] | +0.2 [+0.2, +0.2] | +0.1 [+0.1, +0.1] | -0.119 [-0.148, -0.089] | +0.0 [+0.0, +0.0] |
| AL | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] |
| CL | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] |
| AC | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | +0.0 [+0.0, +0.0] |

## Answers

- **AL** (AL: no eligible improvement (= parent), swing lift 0 mm): touchdown leg lean |dev| L / R +0.0 [+0.0, +0.0] / +0.0 [+0.0, +0.0] deg, common-mode +0.0 [+0.0, +0.0] deg -> leg lean not improved; width L / R +0.000 [+0.000, +0.000] / +0.000 [+0.000, +0.000] x W0; weaker-foot 20 mm hit +0.000 [+0.000, +0.000], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): none in slip, toe drag, stops, protective stops or kick-then-drag.
- **CL** (CL: no eligible improvement (= parent), swing lift 0 mm): touchdown leg lean |dev| L / R +0.0 [+0.0, +0.0] / +0.0 [+0.0, +0.0] deg, common-mode +0.0 [+0.0, +0.0] deg -> leg lean not improved; width L / R +0.000 [+0.000, +0.000] / +0.000 [+0.000, +0.000] x W0; weaker-foot 20 mm hit +0.000 [+0.000, +0.000], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): none in slip, toe drag, stops, protective stops or kick-then-drag.
- **AC** (AC: no eligible improvement (= parent), swing lift 0 mm): touchdown leg lean |dev| L / R +0.0 [+0.0, +0.0] / +0.0 [+0.0, +0.0] deg, common-mode +0.0 [+0.0, +0.0] deg -> leg lean not improved; width L / R +0.000 [+0.000, +0.000] / +0.000 [+0.000, +0.000] x W0; weaker-foot 20 mm hit +0.000 [+0.000, +0.000], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): none in slip, toe drag, stops, protective stops or kick-then-drag.

## Hardware notes

- The swing lift is a simulation-only controller difference; any arm selected with a lift > 0 needs the same lift implemented and validated on the Pi before a floor trial (its `_nolift` row shows the unmodified controller).
- Pi speed cap, 5 s floor limit, 15.0 deg tilt and every other protection are unchanged; nothing here was deployed.

Files: `summary.csv`, `episodes.csv`, `final.json`, `selected.json`, `videos/` (representative + one failure per arm; side | front | top; 50 mm floor ruler).
