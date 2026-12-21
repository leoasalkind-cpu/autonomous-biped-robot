# SPEEDSTERS round 2: interim bundles (window checkpoints), 12-14 19:50

These are the V81 and V101 window checkpoints, bundled so you can test them before the round's final at 21:14.
- Held-out sim walks: 32 per model (rug 16, friction 8, parquet 8), seeds 81100000+.
- The final run adds the final checkpoints and re-scores everything on new seeds. Bundle names are the same, so these bundles stay valid.

| model | sim score | good | steady cm/s | notes |
|---|---|---|---|---|
| V81 w1 g0_50800k | 164.4 | 0.97 | 9.40 | +2.5 % over V80 final (9.17), lift +0.9 mm, pitch as V80 |
| V81 w2 g1_58000k | 136.3 | 0.78 | 9.79 | +6.8 % over V80, lift +1.6 mm. In sim the Pi joint-step check (> 0.12 rad per tick) ended 6/32 walks |
| V101 w1 g0_48800k | 87.8 | 0.66 | 21.2 | straightest (drift 5.2 cm/m vs V100 8.1). Rug backward tips 4/16 |
| V101 w2 g1_56000k | 89.9 | 0.69 | 20.9 | backward-lean guard: rug 14/16 (= V100). Parquet 2/8 (= V100) |

V100 / V101 are runners: keep a hand ready and start on the rug.
