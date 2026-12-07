# 08:00 status (2026-12-04 08:00)

## V14
```
V14 v14_20261204 | stage: training | supervisor pid 19235 (alive) | updated 2026-12-04 08:00:33
steps 23,000,000 / 60,000,000 (38 %), budget 30,000,000 per run | 1707 steps/s | training ends ~14:01 | gallery ~14:31
  A_straight   running  11,747,608  last monitor checkpoint_10000k  best checkpoint_5000k
      last monitor checkpoint_10000k: NOT_ELIGIBLE score 0.867 | reliable 0 mm | nominal balance failures 2/40 | robust 1/40
  B_clearance  running  13,021,928  last monitor checkpoint_13000k  best checkpoint_2000k
      clearance target 30 mm; milestones saved: none yet
      last monitor checkpoint_13000k: ELIGIBLE score 0.750 | reliable 25 mm | nominal balance failures 0/40 | robust 1/40
live total 24,769,536 / 60,000,000 steps (41.3 %)
flagged: none | Claude repairs used: 0/2
   {'t': '07:09:00', 'msg': 'B_clearance -> 10,000,000 complete (exit 0)'}
   {'t': '07:09:00', 'msg': 'launch B_clearance -> 15,000,000 steps (pid 23437)'}
   {'t': '07:31:11', 'msg': 'A_straight -> 10,000,000 complete (exit 0)'}
   {'t': '07:31:11', 'msg': 'launch A_straight -> 15,000,000 steps (pid 23856)'}
   {'t': '08:00:03', 'msg': 'morning snapshot started (pid 24412; log experiments/walk_v14/runs/v14_20261204/logs/snapshot.log)'}
```

## V15
stage: waiting for V14 (both lanes finished + selected checkpoints written and loadable)
- V15 has not started: it waits for both V14 lanes to finish (by design).
