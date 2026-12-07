#!/usr/bin/env python3
"""startup_v20 status: phase, counters, training progress, time left.   .venv/bin/python experiments/startup_v20/s20/status20.py"""
import json
import os
import sys
import time
from pathlib import Path

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'runs' / 's20_20261206'
st = json.loads((run / 'status.json').read_text())
alive = False
try:
    os.kill(int(st['pid']), 0)
    alive = True
except (OSError, ValueError, KeyError):
    pass
print(f"run {run} | supervisor pid {st.get('pid')} {'RUNNING' if alive else 'not running'} | updated {st.get('updated')} | deadline "
      f"{time.strftime('%H:%M:%S', time.localtime(st['deadline']))} ({(st['deadline'] - time.time()) / 60:.0f} min left)")
for k, v in st['phases'].items():
    if k == '_eval':
        for t, e in v.items():
            print(f"  eval {t}: {e.get('done_tasks', 0)}/{e['n_tasks']} sequences, {e.get('elapsed_min', 0)} min")
    else:
        print(f"  {k}: {'done ' + v.get('ended', '') if v.get('done') else 'running since ' + v.get('started', '')}")
tl = st.get('train_last')
if tl:
    print(f"  training: {tl['timesteps']} learner steps, {tl['elapsed_min']} min, reward(last 200 eps) {tl['ep_reward_mean_last200']}, "
          f"useful {tl['useful_rate_last200']}, env totals {tl['env_totals']}, last ckpt {tl['ckpt']} at {tl['at']}")
print('last log:', *st['log'][-4:], sep='\n  ')
