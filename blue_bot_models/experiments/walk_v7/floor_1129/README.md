# 29 Nov Goal V2 floor trials vs the 1.806 kg simulator (analysis only; no training, no deployment)

Robot logs (read-only): ~/Desktop/trial_records/ppo_floor_goal_v2_20261129_{181342,182608}*/policy_log.json, Goal V2 (model sha f8218cc5),
0.025 m/s Pi profile, 1.806 kg with both covers. Both runs stopped on tilt 15.1 deg (A 0.660 s, B 0.680 s).

- `phys.py` parse logs; fits the IMU sensor->robot rotation from the log itself; recovers every individual joint read
- `sim.py`, `run_sims.py` Goal V2 in the V7 1.806 kg env: matched start (nominal physics, floor tilt 1.40 deg to the measured start attitude,
  measured start joints) + the 96-episode V7_BASE ensemble -> results/sim_traces.json
- `analyze.py` divergence onsets (both runs outside the sim p05-p95 band, same side, held)
- `plot.py` -> results/floor_1129_sync.png, aligned_ticks_run{A,B}.csv, aligned_reads_run{A,B}.csv, summary.json

Rerun: `PYTHONDONTWRITEBYTECODE=1 ../../../.venv/bin/python run_sims.py && PYTHONDONTWRITEBYTECODE=1 ../../../.venv/bin/python plot.py`
