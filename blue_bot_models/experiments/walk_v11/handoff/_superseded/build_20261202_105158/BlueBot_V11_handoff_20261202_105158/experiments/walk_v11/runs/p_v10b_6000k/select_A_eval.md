# V11 shared-A selection (2026-12-02T03:03:03)

Rule (frozen before training): ONE shared A per parent, chosen automatically on SELECT seeds (disjoint from DEV and FINAL) x 2 mass placements x low / normal grips, 20 s profile, identical episodes, COMMON absolute 25 mm basis for both arms. Candidates: the frozen parent (= A at 0k) and the top_per_branch ELIGIBLE checkpoints of A25 and of A50 by their DEV score. GATES vs the parent on the same episodes: stops <= parent + max_stop_increase in each grip; travel >= min_travel_frac x parent; stance-foot slip <= parent x max_slip_ratio + slip_allow_mmps; bilateral clean forward steps >= parent - max_bilateral_drop; peak forward pitch <= parent + max_pitch_increase_deg. A_score = 0.35 clear_q25 (weaker foot, gated credit at 25 mm) + 0.25 (1 - min(1, weaker-foot swing toe-contact share / toe_full)) + 0.25 bilateral + 0.15 prog_q. Highest A_score among candidates passing every gate (the parent always passes). TIE (|difference| < tie): less weaker-foot toe contact, then the higher clear_q25, then the earlier step count, then A25 before A50. Frozen before training; no physical step is required, so the overnight sequence continues to B.

Choice: **A25@2000k**: highest A_score 0.627 among 5 gate-passing candidates

| candidate | checkpoint | A_score | score11 | travel mm | stops | weaker-foot clear_q25 | clearance L / R mm | weaker-foot toe share | bilateral | slip mm/s | fwd pitch deg | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent | parent (0k) | 0.488 | 0.646 | 1237 | 0.00 | 0.27 | 8 / 7 | 0.291 | 0.95 | 18.1 | 7.0 | PASS |
| A25@500k | checkpoint_500k | 0.554 | 0.667 | 1363 | 0.00 | 0.32 | 9 / 8 | 0.240 | 0.98 | 17.5 | 6.6 | PASS |
| A25@2000k | checkpoint_2000k | 0.627 | 0.684 | 1495 | 0.00 | 0.39 | 11 / 10 | 0.189 | 0.99 | 19.0 | 6.4 | PASS |
| A50@1000k | checkpoint_1000k | 0.575 | 0.668 | 1414 | 0.00 | 0.33 | 9 / 9 | 0.224 | 0.99 | 18.1 | 6.8 | PASS |
| A50@3000k | checkpoint_3000k | 0.584 | 0.667 | 1413 | 0.00 | 0.34 | 10 / 9 | 0.218 | 0.98 | 19.1 | 6.9 | PASS |
