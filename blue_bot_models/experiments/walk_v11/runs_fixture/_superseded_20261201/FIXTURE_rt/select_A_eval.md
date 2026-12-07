# V11 shared-A selection (2026-12-01T16:30:46)

Recommendation: **parent**: neither A25 nor A50 passes every gate AND improves the weaker-foot 25 mm hit rate by >= 0.10 without more toe contact

| | checkpoint | score11 | travel mm | stops | weaker-foot hit 25 / 50 mm | clearance L / R mm | toe-contact share | peak cross-track mm | step-through |
|---|---|---|---|---|---|---|---|---|---|
| parent | parent | 0.741 | 624 | 0.00 | 0.00 / 0.00 | 11 / 9 | 0.235 | 51 | 0.99 |
| A25 | checkpoint_20k | 0.747 | 628 | 0.00 | 0.00 / 0.00 | 11 / 9 | 0.228 | 50 | 0.99 |
| A50 | checkpoint_20k | 0.742 | 628 | 0.00 | 0.00 / 0.00 | 11 / 9 | 0.234 | 50 | 0.98 |

**A25**: gates PASS (stops low <= parent + 0.03 ok, stops normal <= parent + 0.03 ok, travel >= 0.9 x parent and >= 219 mm ok, peak cross-track <= parent + 10 mm ok, weaker-foot step-through >= 0.8 ok); improves clearance: False; paired score11 vs parent +0.006 [+0.002, +0.010]

**A50**: gates PASS (stops low <= parent + 0.03 ok, stops normal <= parent + 0.03 ok, travel >= 0.9 x parent and >= 219 mm ok, peak cross-track <= parent + 10 mm ok, weaker-foot step-through >= 0.8 ok); improves clearance: False; paired score11 vs parent +0.000 [-0.005, +0.005]
