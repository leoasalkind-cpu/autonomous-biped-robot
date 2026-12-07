# V10 pause and physical screen (Mac tools; you operate the robot)

V10 was stopped at 15:43:11 on 2026-12-01; these tools did not stop it.

**State:**
- V10-A: complete (7.5M steps).
- V10-B: PARTIAL. Its latest complete, evaluated checkpoint is 6500k; the 285,440 steps trained after it are retrained on resume.
- No incomplete checkpoint files.

## Commands

**Pause** (if V10 is running again):
```bash
.venv/bin/python experiments/walk_v10/physical/v10_pause.py         # SAFE: waits for the next saved + evaluated checkpoint, then stops; 0 trained steps lost
.venv/bin/python experiments/walk_v10/physical/v10_pause.py --now   # immediate; prints the steps at risk (up to 500k since the last checkpoint)
```

**Verify the stop and the checkpoints** (read-only, except that it moves an incomplete newest checkpoint aside):
```bash
.venv/bin/python experiments/walk_v10/physical/v10_pause.py --verify
```

**Resume V10** later (finished arms are skipped; an unfinished arm continues from its latest complete checkpoint):
```bash
nohup caffeinate -i -m -s bash experiments/walk_v10/run_v10.sh >> experiments/walk_v10/runs/v10_sequence.log 2>&1 &
```

**Collect, verify and export** (~3 min; refuses while V10 runs):
```bash
.venv/bin/python experiments/walk_v10/physical/v10_collect.py
```
Output: `export_<stamp>/`
- `TRIAL_PLAN.md`
- `BlueBot_V10_Pi_inputs_<stamp>.tar.gz`
- `MANIFEST.json`
- `collect.json`
- `screen_episodes.csv`
- `trial_log.csv`
- `insights_<walker>.txt`

**Record the trials** after copying the Pi's `trial_records/`:
```bash
.venv/bin/python experiments/walk_v10/physical/v10_trial_record.py --export <export dir> --records <archive or folder>
```

**Current export:** `export_20261201_160402`. Follow its `TRIAL_PLAN.md`.
