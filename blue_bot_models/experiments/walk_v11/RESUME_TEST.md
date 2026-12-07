# V11 resume test (2026-12-01, labelled fixture run `runs_fixture/FIXTURE_rt`, 45,056 steps per branch)

**Session 1:** `run_v11.sh all FIXTURE_rt`
- pre-integrity ALL MATCH and a quick preflight PASSED;
- A25 and A50 handed off from the frozen parent: fresh Adam state, warm-up, monitors at 0k, 20k and 40k, DONE;
- shared-A evaluation, then the rule froze `parent` (no improvement in 45k steps);
- B1 handed off and was **interrupted** after checkpoint_20k (`pkill`).

**Session 2:** the same command.
- A25 and A50 were skipped (DONE).
- `select_A.json` was kept.
- B1 **resumed from checkpoint_20k**:
  - no second warm-up;
  - `lineage.json` unchanged;
  - the earlier monitor records (0k, 20k) were kept identical;
  - `resumes` was logged.
- B1 finished, then B2 ran, then `select_B.json` was frozen (C1 ← B1 20k, C2 ← B2 40k).
- C1 and C2 handed off from those checkpoints.
- The held-out final ran, with C1 vs C2 = TIE at this size.
- Post-integrity: ALL MATCH. Exit 0.

**Also tested:**
- The trainer refuses to resume when the lineage changes (init sha, target, budget, config or parent).
- `select_A.json` cannot change once B has started.
- Videos render: side, front and top at 1×, plus quarter-speed startup and touchdown.
