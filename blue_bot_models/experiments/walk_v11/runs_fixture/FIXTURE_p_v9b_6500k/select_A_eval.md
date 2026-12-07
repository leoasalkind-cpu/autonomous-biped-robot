# V11 shared-A selection (2026-12-02T01:01:05)

Rule (frozen before training): ONE shared A per parent, chosen automatically on SELECT seeds (disjoint from DEV and FINAL) x 2 mass placements x low / normal grips, 20 s profile, identical episodes, COMMON absolute 25 mm basis for both arms. Candidates: the frozen parent (= A at 0k) and the top_per_branch ELIGIBLE checkpoints of A25 and of A50 by their DEV score. GATES vs the parent on the same episodes: stops <= parent + max_stop_increase in each grip; travel >= min_travel_frac x parent; stance-foot slip <= parent x max_slip_ratio + slip_allow_mmps; bilateral clean forward steps >= parent - max_bilateral_drop; peak forward pitch <= parent + max_pitch_increase_deg. A_score = 0.35 clear_q25 (weaker foot, gated credit at 25 mm) + 0.25 (1 - min(1, weaker-foot swing toe-contact share / toe_full)) + 0.25 bilateral + 0.15 prog_q. Highest A_score among candidates passing every gate (the parent always passes). TIE (|difference| < tie): less weaker-foot toe contact, then the higher clear_q25, then the earlier step count, then A25 before A50. Frozen before training; no physical step is required, so the overnight sequence continues to B.

Choice: **A25@40k**: highest A_score 0.513 among 5 gate-passing candidates

| candidate | checkpoint | A_score | score11 | travel mm | stops | weaker-foot clear_q25 | clearance L / R mm | weaker-foot toe share | bilateral | slip mm/s | fwd pitch deg | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent | parent (0k) | 0.493 | 0.657 | 961 | 0.00 | 0.31 | 10 / 8 | 0.269 | 0.84 | 16.6 | 7.3 | PASS |
| A25@20k | checkpoint_20k | 0.490 | 0.659 | 957 | 0.00 | 0.31 | 10 / 8 | 0.271 | 0.82 | 16.6 | 7.1 | PASS |
| A25@40k | checkpoint_40k | 0.513 | 0.666 | 966 | 0.00 | 0.32 | 10 / 8 | 0.258 | 0.86 | 16.5 | 7.3 | PASS |
| A50@40k | checkpoint_40k | 0.495 | 0.662 | 940 | 0.00 | 0.31 | 10 / 8 | 0.264 | 0.82 | 16.8 | 7.3 | PASS |
| A50@20k | checkpoint_20k | 0.497 | 0.666 | 951 | 0.00 | 0.31 | 10 / 8 | 0.266 | 0.84 | 16.6 | 7.1 | PASS |
