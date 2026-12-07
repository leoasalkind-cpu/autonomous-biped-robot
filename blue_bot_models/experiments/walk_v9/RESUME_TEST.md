# V9 timing and resume test (2026-11-30, `results/resume_test/`)

The real launcher was run on a test copy: `RUNS=results/resume_test/runs`, 45k steps per branch, monitoring every 20,480 steps,
2 seeds.

1. **First launch (23:20:31):** the preflight passed. V9-A trained, evaluated checkpoints 0k, 20k, 40k and 45k, and wrote DONE.json.
   V9-B started.
2. **Pause (23:22:11):** the documented pause command (`pkill -f walk_v9/run_v9.sh; pkill -f walk_v9/v9/`) ran while V9-B's
   checkpoint_20k was being evaluated, so its result had not been recorded. No V9, worker or caffeinate process was left behind.
   The evaluation workers print BrokenPipe tracebacks at that moment, which is expected.
3. **Relaunch (23:22:21, identical command):**
   - "branch A complete (DONE.json) - skipped";
   - V9-B: "RESUME from checkpoint_20k | steps 20,480 -> 45,000", then "evaluating unevaluated checkpoint checkpoint_20k
     (interrupted before its monitor run)";
   - V9-B continued to 45k and was DONE;
   - C, D and E ran;
   - the held-out final, both videos and the integrity check finished ("ALL MATCH", 2,655 files plus BOTH's 10) at 23:27:02.

**Timing:**

| Item | Measured |
|---|---|
| Training | 1,378 steps/s (160k steps of V9-E, `results/bench.log`) |
| One development-seed monitor of a checkpoint (72 episodes) | 23 s |
| 2-walker videos for one seed | 29 s |

**Budget:** 6.9M steps per branch (`results/budget.json`). Estimated total 7.7 h: 6.95 h training, 0.5 h monitors, 0.25 h final and
videos.

**Video fixes after reviewing frames:**
- the top view was flipped and re-zoomed, and the upper body made translucent in that view;
- the quarter-speed window now ends at the second real step.
