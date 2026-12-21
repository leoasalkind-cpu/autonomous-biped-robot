#!/usr/bin/env python3
"""Train one arm in resumable 2 h chunks until a wall-clock deadline (SIMULATION ONLY), 10 envs (the same PPO settings v32-v34 used).
No evaluations here: the runs are compared at MATCHED steps by compare_v35.py.
    arm_run.py ARM DEADLINE('YYYY-mm-dd HH:MM')     log f1_speed_20261210/<arm>.log"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orchestrate_f1 as O  # noqa: E402

ARM = sys.argv[1]
DEADLINE = time.mktime(time.strptime(sys.argv[2], '%Y-%m-%d %H:%M'))
O.LOG = HERE / f'{ARM}.log'
RUN = O.L.RUNS / ARM
CHUNK_H = 2.0

O.log(f'{ARM}: train until {sys.argv[2]} in {CHUNK_H} h chunks (run {RUN.name})')
while time.time() < DEADLINE - 120:
    O.train_chunk([(ARM, RUN, None)], min(CHUNK_H, (DEADLINE - time.time()) / 3600))
O.log(f'{ARM}: done')
