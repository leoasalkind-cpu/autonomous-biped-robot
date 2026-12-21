# What a friction mismatch looks like (simulation, healthy servos, self pace, trained lead)

24 standing starts per row. Pitch + = nose down, roll + = left side up, at the moment the run stopped. Foot slide = horizontal travel of a foot while it carries > 20 % of body weight, per second.

| Walker | Floor mu | Full | Stops: broke / tilt | Median stop time | Pitch at stop (median) | Roll at stop (median abs) | Foot slide, all runs |
|---|---|---|---|---|---|---|---|
| `v126_fric1_8000k` | 1.0 | 18/24 | 5 / 1 | 3.8 s | +11.8° | 2.8° | 11.62 cm/s |
| `v126_fric1_8000k` | 2.5 | 5/24 | 3 / 16 | 2.1 s | -28.2° | 12.4° | 9.11 cm/s |
| `v126_fric2_8000k` | 1.0 | 10/24 | 14 / 0 | 1.3 s | +15.2° | 4.8° | 7.63 cm/s |
| `v126_fric2_8000k` | 2.0 | 19/24 | 2 / 3 | 8.3 s | +10.2° | 6.1° | 11.93 cm/s |
| `v126_fric2_8000k` | 2.5 | 8/24 | 2 / 14 | 3.0 s | +16.1° | 8.9° | 10.23 cm/s |
| `v126_fric2p5_10000k` | 1.0 | 8/24 | 16 / 0 | 0.9 s | +13.6° | 2.8° | 9.25 cm/s |
| `v126_fric2p5_10000k` | 2.5 | 20/24 | 0 / 4 | 2.0 s | -28.9° | 8.1° | 9.12 cm/s |
