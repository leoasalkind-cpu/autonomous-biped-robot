# V11 shared-A selection (2026-12-02T01:02:02)

Rule (frozen before training): ONE shared A per parent, chosen automatically on SELECT seeds (disjoint from DEV and FINAL) x 2 mass placements x low / normal grips, 20 s profile, identical episodes, COMMON absolute 25 mm basis for both arms. Candidates: the frozen parent (= A at 0k) and the top_per_branch ELIGIBLE checkpoints of A25 and of A50 by their DEV score. GATES vs the parent on the same episodes: stops <= parent + max_stop_increase in each grip; travel >= min_travel_frac x parent; stance-foot slip <= parent x max_slip_ratio + slip_allow_mmps; bilateral clean forward steps >= parent - max_bilateral_drop; peak forward pitch <= parent + max_pitch_increase_deg. A_score = 0.35 clear_q25 (weaker foot, gated credit at 25 mm) + 0.25 (1 - min(1, weaker-foot swing toe-contact share / toe_full)) + 0.25 bilateral + 0.15 prog_q. Highest A_score among candidates passing every gate (the parent always passes). TIE (|difference| < tie): less weaker-foot toe contact, then the higher clear_q25, then the earlier step count, then A25 before A50. Frozen before training; no physical step is required, so the overnight sequence continues to B.

Choice: **A25@40k**: 5 candidates within the tie margin 0.01 of the top A_score 0.461 -> less weaker-foot toe contact, then clearance, then fewer steps, then A25

| candidate | checkpoint | A_score | score11 | travel mm | stops | weaker-foot clear_q25 | clearance L / R mm | weaker-foot toe share | bilateral | slip mm/s | fwd pitch deg | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent | parent (0k) | 0.460 | 0.601 | 1261 | 0.00 | 0.28 | 9 / 7 | 0.384 | 0.85 | 19.6 | 7.1 | PASS |
| A25@20k | checkpoint_20k | 0.461 | 0.603 | 1264 | 0.00 | 0.28 | 9 / 7 | 0.380 | 0.85 | 19.1 | 7.0 | PASS |
| A25@40k | checkpoint_40k | 0.460 | 0.599 | 1269 | 0.00 | 0.28 | 9 / 7 | 0.378 | 0.85 | 19.5 | 7.0 | PASS |
| A50@20k | checkpoint_20k | 0.459 | 0.603 | 1266 | 0.00 | 0.27 | 9 / 7 | 0.382 | 0.85 | 19.3 | 7.1 | PASS |
| A50@40k | checkpoint_40k | 0.458 | 0.602 | 1280 | 0.00 | 0.28 | 9 / 7 | 0.383 | 0.84 | 19.5 | 6.9 | PASS |
