# BlueBot V12 held-out final (simulation only), run `v12_c1_20261202`

Held-out FINAL seeds (30) x 2 mass placements (1.806 kg) x low / normal grips, 20 s Pi profile (0 -> 0.025 m/s at 0.010 m/s^2, then the Pi return to crouch); every policy on identical episodes; physical left / right (foot 0 = left). Simulation grips only.

## Selected checkpoints and hashes

| policy | checkpoint | swing lift (sim-only) | zip sha256 (= Pi policy.model_sha256) | vecnormalize sha256 | controller (_v12.json) sha256 |
|---|---|---|---|---|---|
| PARENT | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 0 mm | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `-` |
| C2 | `experiments/walk_v11/runs/p_v9b_6500k/C2/checkpoints/checkpoint_2000k` | 0 mm | `a47d69407021983cf108da3d77405db3c71eaeb01ce59e8863af17b328e40bdc` | `7dc389bbca349d2d` | `-` |
| V9B | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k` | 0 mm | `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420` | `a071d02725ef87b4` | `-` |
| AL | `experiments/walk_v12/runs/v12_c1_20261202/AL/checkpoints/checkpoint_13000k` | 0 mm | `1e3b0015d20c9cb0b25ebd2ac8c389a47f96146d428c39a5f78f8c3a2db2e9d6` | `f48cb1758d1d2aa1` | `60133f52a759e401` |
| CL | `experiments/walk_v12/runs/v12_c1_20261202/CL/checkpoints/checkpoint_4000k` | 0 mm | `2f9ab33888bf63c0e1f2236c84a53ef85597b6f747b82b0b8840db6395fd41f4` | `15c5f60cd78fb668` | `6234d2143eb67940` |
| AC | `experiments/walk_v12/runs/v12_c1_20261202/AC/checkpoints/checkpoint_2000k` | 0 mm | `ff4334ec51c249604c15a296a23af799351ae1adb40bad160487eeb7d524397c` | `c2c0c268853e9c21` | `079919d4551c0d91` |

## Clearance milestones

Feasibility (frozen before training): kinematic ceiling with the swing lift + the policy authority: 32.6 mm (the swing knee reaches its 67.7 deg limit along the reference IK; more lift does not raise the foot further); servo-speed-limited free-air reach of reference + lift saturates at 17.1 mm; the untrained parent trips the hardware-protection stop (impact / loaded overspeed) at 0.54 of episodes with a 20 mm lift. Trained ladder: [20] mm.

- **AL** (DEV, training): stages [(25, 0)] (H mm, lift mm); graduated: none at the top; re-screens: none
- **CL** (DEV, training): stages [(20, 0)] (H mm, lift mm); graduated: none at the top; re-screens: none
- **AC** (DEV, training): stages [(20, 0)] (H mm, lift mm); graduated: none at the top; re-screens: none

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
| score12 | 0.719 | 0.726 | 0.662 | 0.677 | 0.722 | 0.711 |
| stops | 0.00 | 0.00 | 0.00 | 0.04 | 0.02 | 0.02 |
| protective stop (impact / overspeed) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| falls | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| travel m | 1.542 | 1.514 | 0.998 | 1.394 | 1.578 | 1.540 |
| startup travel (0-2.5 s) m | 0.137 | 0.140 | 0.107 | 0.122 | 0.146 | 0.146 |
| cruise travel m | 1.404 | 1.374 | 0.891 | 1.271 | 1.432 | 1.394 |
| clearance L mm | 13.8 | 14.7 | 8.6 | 14.4 | 15.3 | 14.8 |
| clearance R mm | 13.8 | 14.6 | 8.8 | 14.4 | 15.2 | 14.8 |
| 20 mm hit L | 0.01 | 0.02 | 0.00 | 0.00 | 0.03 | 0.01 |
| 20 mm hit R | 0.02 | 0.02 | 0.00 | 0.01 | 0.05 | 0.05 |
| 25 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 25 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 35 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 35 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 mm hit L | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 mm hit R | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| loaded forward landing L | 1.00 | 0.99 | 0.95 | 0.97 | 0.99 | 0.99 |
| loaded forward landing R | 0.98 | 0.98 | 0.92 | 0.95 | 0.98 | 0.98 |
| swing toe-contact share L | 0.062 | 0.090 | 0.160 | 0.205 | 0.060 | 0.097 |
| swing toe-contact share R | 0.057 | 0.077 | 0.150 | 0.196 | 0.051 | 0.086 |
| kick-then-drag L | 0.12 | 0.30 | 0.09 | 0.61 | 0.20 | 0.36 |
| kick-then-drag R | 0.12 | 0.31 | 0.09 | 0.66 | 0.22 | 0.38 |
| loaded-foot slip mm/s | 17.3 | 19.3 | 14.6 | 19.0 | 19.4 | 19.4 |
| loaded-foot slip mm (raw, per walk) | 346 | 386 | 293 | 368 | 385 | 384 |
| swing-toe drag share | 0.074 | 0.067 | 0.087 | 0.062 | 0.072 | 0.079 |
| touchdown leg lean vs neutral L deg (+ out) | -5.6 | -4.6 | -6.6 | -3.6 | -4.8 | -4.4 |
| touchdown leg lean vs neutral R deg | -5.9 | -4.9 | -6.6 | -3.7 | -5.1 | -4.5 |
| touchdown frontal angle L deg (absolute) | -12.0 | -10.9 | -12.9 | -10.0 | -11.2 | -10.8 |
| touchdown frontal angle R deg | -12.0 | -10.9 | -12.7 | -9.8 | -11.1 | -10.6 |
| stance lean L deg | -6.5 | -5.9 | -7.9 | -3.7 | -5.6 | -4.9 |
| stance lean R deg | -6.5 | -5.9 | -7.7 | -3.7 | -5.6 | -4.9 |
| common-mode lean deg (double support) | -4.2 | -3.7 | -5.5 | -1.5 | -3.4 | -2.6 |
| weight-transfer (differential) |deg| | 1.1 | 1.1 | 1.3 | 1.7 | 1.2 | 1.4 |
| width / standing width L | 0.72 | 0.76 | 0.61 | 0.91 | 0.78 | 0.83 |
| width / standing width R | 0.70 | 0.74 | 0.60 | 0.90 | 0.76 | 0.82 |
| cross-track peak m | 0.166 | 0.210 | 0.125 | 0.171 | 0.154 | 0.176 |
| end drift m | 0.156 | 0.196 | 0.112 | 0.155 | 0.142 | 0.163 |
| heading max deg | 6.9 | 7.0 | 6.2 | 7.8 | 7.2 | 7.9 |
| bilateral clean steps | 0.99 | 0.99 | 0.92 | 0.95 | 1.00 | 0.99 |
| max forward pitch deg | 8.5 | 8.3 | 6.9 | 9.4 | 9.3 | 9.2 |
| return-to-crouch success | 0.64 | 0.77 | 0.98 | 0.73 | 0.63 | 0.64 |
| startup phase | 0.68 | 0.66 | 0.68 | 0.68 | 0.68 | 0.67 |
| cruise phase | 0.85 | 0.86 | 0.77 | 0.82 | 0.86 | 0.85 |
| swing lift mm (sim-only) | 0 | 0 | 0 | 0 | 0 | 0 |

## Low vs normal grip

| policy | score12 low / normal | stops low / normal | slip mm/s low / normal | weak 20 mm hit low / normal | cm lean low / normal |
|---|---|---|---|---|---|
| PARENT | 0.702 / 0.736 | 0.00 / 0.00 | 20.4 / 14.2 | 0.00 / 0.00 | -4.2 / -4.3 |
| C2 | 0.705 / 0.747 | 0.00 / 0.00 | 23.5 / 15.1 | 0.01 / 0.01 | -3.7 / -3.8 |
| V9B | 0.652 / 0.671 | 0.00 / 0.00 | 16.9 / 12.3 | 0.00 / 0.00 | -5.4 / -5.5 |
| AL | 0.688 / 0.666 | 0.02 / 0.07 | 22.8 / 15.2 | 0.00 / 0.00 | -1.5 / -1.6 |
| CL | 0.681 / 0.763 | 0.03 / 0.00 | 23.6 / 15.3 | 0.01 / 0.02 | -3.3 / -3.5 |
| AC | 0.666 / 0.756 | 0.03 / 0.00 | 24.4 / 14.4 | 0.00 / 0.00 | -2.6 / -2.7 |

## Paired differences vs the parent (mean [95 %], identical episodes)

| policy | score12 | stopped | broke | travel_m | weak_hit20 | weak_hit25 | clear_med_mm_L | clear_med_mm_R | lean_absdev_deg_L | lean_absdev_deg_R | cm_lean_absmean_deg | width_ratio_L | width_ratio_R | slip_rate | slip_mm | weak_toe_share | kick_drag_L | kick_drag_R | xt_final_abs_m | ret_success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | +0.007 [+0.000, +0.014] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.0 [-0.0, -0.0] | +0.006 [-0.001, +0.012] | +0.000 [+0.000, +0.000] | +0.9 [+0.7, +1.0] | +0.8 [+0.7, +0.9] | -1.1 [-1.1, -1.0] | -1.0 [-1.1, -0.9] | -0.5 [-0.6, -0.5] | +0.041 [+0.038, +0.044] | +0.041 [+0.037, +0.045] | +2.0 [+1.6, +2.3] | +39.5 [+32.3, +46.7] | +0.024 [+0.014, +0.033] | +0.2 [+0.1, +0.2] | +0.2 [+0.2, +0.2] | +0.040 [+0.025, +0.055] | +0.1 [+0.1, +0.2] |
| V9B | -0.057 [-0.064, -0.050] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.5 [-0.6, -0.5] | -0.003 [-0.006, -0.000] | +0.000 [+0.000, +0.000] | -5.2 [-5.6, -4.8] | -5.0 [-5.5, -4.6] | +0.9 [+0.8, +1.1] | +0.8 [+0.6, +0.9] | +1.2 [+1.2, +1.3] | -0.102 [-0.105, -0.098] | -0.096 [-0.099, -0.093] | -2.7 [-3.1, -2.2] | -53.5 [-62.8, -44.3] | +0.142 [+0.125, +0.158] | -0.0 [-0.1, +0.0] | -0.0 [-0.1, -0.0] | -0.043 [-0.056, -0.030] | +0.3 [+0.3, +0.4] |
| AL | -0.042 [-0.082, -0.001] | +0.0 [+0.0, +0.1] | +0.0 [+0.0, +0.0] | -0.1 [-0.2, -0.1] | -0.002 [-0.005, +0.001] | +0.000 [+0.000, +0.000] | +0.6 [+0.3, +0.9] | +0.6 [+0.3, +0.9] | -2.0 [-2.1, -1.9] | -2.1 [-2.2, -2.0] | -2.7 [-2.7, -2.6] | +0.194 [+0.190, +0.197] | +0.203 [+0.198, +0.207] | +1.7 [+1.2, +2.2] | +21.4 [+7.0, +35.7] | +0.158 [+0.131, +0.184] | +0.5 [+0.4, +0.5] | +0.5 [+0.5, +0.6] | -0.001 [-0.017, +0.015] | +0.1 [+0.0, +0.2] |
| CL | +0.003 [-0.020, +0.025] | +0.0 [-0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.1] | +0.012 [+0.006, +0.018] | +0.000 [+0.000, +0.000] | +1.5 [+1.3, +1.6] | +1.4 [+1.3, +1.5] | -0.8 [-0.9, -0.8] | -0.8 [-0.9, -0.8] | -0.9 [-0.9, -0.8] | +0.064 [+0.062, +0.066] | +0.067 [+0.065, +0.069] | +2.1 [+1.8, +2.4] | +39.0 [+31.7, +46.4] | -0.006 [-0.016, +0.003] | +0.1 [+0.1, +0.1] | +0.1 [+0.1, +0.1] | -0.014 [-0.025, -0.004] | -0.0 [-0.1, +0.1] |
| AC | -0.008 [-0.032, +0.016] | +0.0 [-0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.0 [-0.0, +0.0] | +0.000 [-0.003, +0.004] | +0.000 [+0.000, +0.000] | +1.0 [+0.7, +1.2] | +1.0 [+0.8, +1.2] | -1.2 [-1.3, -1.1] | -1.3 [-1.4, -1.3] | -1.6 [-1.6, -1.6] | +0.118 [+0.114, +0.121] | +0.123 [+0.119, +0.126] | +2.1 [+1.6, +2.6] | +37.6 [+27.7, +47.5] | +0.036 [+0.020, +0.053] | +0.2 [+0.2, +0.3] | +0.3 [+0.2, +0.3] | +0.007 [-0.002, +0.016] | +0.0 [-0.1, +0.1] |

## Answers

- **AL** (V12-AL checkpoint_13000k, swing lift 0 mm): touchdown leg lean |dev| L / R -2.0 [-2.1, -1.9] / -2.1 [-2.2, -2.0] deg, common-mode -2.7 [-2.7, -2.6] deg -> leg lean IMPROVED; width L / R +0.194 [+0.190, +0.197] / +0.203 [+0.198, +0.207] x W0; weaker-foot 20 mm hit -0.002 [-0.005, +0.001], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): slip_rate, weak_toe_share, stopped, kick_drag.
- **CL** (V12-CL checkpoint_4000k, swing lift 0 mm): touchdown leg lean |dev| L / R -0.8 [-0.9, -0.8] / -0.8 [-0.9, -0.8] deg, common-mode -0.9 [-0.9, -0.8] deg -> leg lean IMPROVED; width L / R +0.064 [+0.062, +0.066] / +0.067 [+0.065, +0.069] x W0; weaker-foot 20 mm hit +0.012 [+0.006, +0.018], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): slip_rate, kick_drag.
- **AC** (V12-AC checkpoint_2000k, swing lift 0 mm): touchdown leg lean |dev| L / R -1.2 [-1.3, -1.1] / -1.3 [-1.4, -1.3] deg, common-mode -1.6 [-1.6, -1.6] deg -> leg lean IMPROVED; width L / R +0.118 [+0.114, +0.121] / +0.123 [+0.119, +0.126] x W0; weaker-foot 20 mm hit +0.000 [-0.003, +0.004], 25 mm +0.000 [+0.000, +0.000]; costs (interval above 0): slip_rate, weak_toe_share, kick_drag.

## Hardware notes

- The swing lift is a simulation-only controller difference; any arm selected with a lift > 0 needs the same lift implemented and validated on the Pi before a floor trial (its `_nolift` row shows the unmodified controller).
- Pi speed cap, 5 s floor limit, 15.0 deg tilt and every other protection are unchanged; nothing here was deployed.

Files: `summary.csv`, `episodes.csv`, `final.json`, `selected.json`, `videos/` (representative + one failure per arm; side | front | top; 50 mm floor ruler).
