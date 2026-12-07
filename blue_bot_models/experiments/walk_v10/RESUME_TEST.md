# V10 timing and resume test (2026-12-01, `results/resume_test/`)

The real launcher was run on a test copy: 45k steps per arm, monitoring every 20,480 steps, 2 seeds.

1. **First launch (12:22:19):**
   - pre-integrity: ALL MATCH;
   - quick preflight: PASSED;
   - V10-A: DONE;
   - V10-B: checkpoint_20k saved.
2. **Pause (12:24:10):** `pkill -f walk_v10/run_v10.sh; pkill -f walk_v10/v10/` ran before V10-B's checkpoint_20k was evaluated.
   No process was left behind. The evaluation workers print BrokenPipe tracebacks at that moment, which is expected.
3. **Relaunch (identical command):**
   - "arm A complete (DONE.json) - skipped";
   - V10-B: "RESUME from checkpoint_20k", then "evaluating unevaluated checkpoint checkpoint_20k";
   - V10-B, C, D and E: DONE;
   - the held-out final across 4 grips ran, with the frozen ranking (V9-D first, since every tiny-budget arm chose checkpoint_0k);
   - both videos were rendered;
   - post-integrity: ALL MATCH;
   - "sequence done" at 12:28:34.

**Timing:**

| Item | Measured |
|---|---|
| Training | 1,484 steps/s (`results/bench.log`) |
| Monitor evaluation | 22.9 s per 72 episodes |
| Videos | 18 s per episode for 2 walkers |

**Budget:** 7.5M steps per arm, 7.6 h estimated in total (`results/budget.json`).
