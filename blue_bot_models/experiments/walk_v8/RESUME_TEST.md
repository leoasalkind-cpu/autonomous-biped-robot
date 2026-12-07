# V8 resume test (2026-11-30, scratch folders, tiny budgets: 61,440 steps per branch, monitor every 20,480)

- Pass 1: A trained to its budget and wrote DONE.json. B was killed 3 s after saving checkpoint_20k (during its monitor run);
  run_v8.sh logged "branch B did not finish - stopping here; rerun the same command to resume" and exited 1.
- Pass 2 (same command): "branch A complete (DONE.json) - skipped"; "B: RESUME from checkpoint_20k | steps 20,480 -> 61,440"; B and C
  finished with DONE.json; the held-out final started.
- Found and fixed: a checkpoint saved but not yet evaluated when the kill came had no monitor record after the resume. v8_train now
  evaluates such checkpoints first and always records the resume. Re-test: kill 3 s after checkpoint_20k -> rerun printed
  "evaluating unevaluated checkpoint checkpoint_20k", recorded resumes=[from checkpoint_20k], finished; a third run printed
  "DONE.json present - branch complete, skipped".
- The final + videos were verified separately (v8_final end-to-end on fake runs; v8_video on parent + initial V8).
