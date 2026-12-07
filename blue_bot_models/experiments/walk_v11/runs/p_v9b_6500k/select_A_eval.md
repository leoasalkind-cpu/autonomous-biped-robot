# V11 shared-A selection (2026-12-02T03:02:34)

Rule (frozen before training): ONE shared A per parent, chosen automatically on SELECT seeds (disjoint from DEV and FINAL) x 2 mass placements x low / normal grips, 20 s profile, identical episodes, COMMON absolute 25 mm basis for both arms. Candidates: the frozen parent (= A at 0k) and the top_per_branch ELIGIBLE checkpoints of A25 and of A50 by their DEV score. GATES vs the parent on the same episodes: stops <= parent + max_stop_increase in each grip; travel >= min_travel_frac x parent; stance-foot slip <= parent x max_slip_ratio + slip_allow_mmps; bilateral clean forward steps >= parent - max_bilateral_drop; peak forward pitch <= parent + max_pitch_increase_deg. A_score = 0.35 clear_q25 (weaker foot, gated credit at 25 mm) + 0.25 (1 - min(1, weaker-foot swing toe-contact share / toe_full)) + 0.25 bilateral + 0.15 prog_q. Highest A_score among candidates passing every gate (the parent always passes). TIE (|difference| < tie): less weaker-foot toe contact, then the higher clear_q25, then the earlier step count, then A25 before A50. Frozen before training; no physical step is required, so the overnight sequence continues to B.

Choice: **A25@3000k**: highest A_score 0.678 among 5 gate-passing candidates

| candidate | checkpoint | A_score | score11 | travel mm | stops | weaker-foot clear_q25 | clearance L / R mm | weaker-foot toe share | bilateral | slip mm/s | fwd pitch deg | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent | parent (0k) | 0.509 | 0.659 | 926 | 0.00 | 0.28 | 9 / 8 | 0.254 | 0.89 | 16.1 | 7.3 | PASS |
| A25@2500k | checkpoint_2500k | 0.653 | 0.701 | 1276 | 0.00 | 0.39 | 11 / 10 | 0.151 | 0.97 | 15.6 | 6.8 | PASS |
| A25@3000k | checkpoint_3000k | 0.678 | 0.705 | 1338 | 0.00 | 0.43 | 12 / 11 | 0.137 | 0.96 | 16.5 | 6.5 | PASS |
| A50@500k | checkpoint_500k | 0.566 | 0.674 | 1061 | 0.00 | 0.32 | 10 / 9 | 0.217 | 0.93 | 15.2 | 7.0 | PASS |
| A50@1500k | checkpoint_1500k | 0.626 | 0.681 | 1195 | 0.00 | 0.34 | 10 / 9 | 0.167 | 0.98 | 15.3 | 7.1 | PASS |
