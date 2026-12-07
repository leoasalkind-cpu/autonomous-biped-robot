#!/usr/bin/env python3
"""turn_90_v3 status:  .venv/bin/python experiments/turn_models/turn_90_v3/t3/progress3.py --run v3_20261205"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3 as C3  # noqa: E402


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


ap = argparse.ArgumentParser()
ap.add_argument('--run', default='v3_20261205')
a = ap.parse_args()
run = C3.RUNS / a.run
rd = lambda f: json.loads((run / f).read_text()) if (run / f).exists() else {}
sup, st, pr = rd('supervisor_state.json'), rd('state.json'), rd('progress.json')
pid = (run / 'supervisor.pid').read_text().strip() if (run / 'supervisor.pid').exists() else None
print(f"run {run}\nsupervisor PID {pid} {'ALIVE' if pid and alive(pid) else 'not running'} | phase {sup.get('phase')} | train PID {sup.get('train_pid')} "
      f"{'ALIVE' if alive(sup.get('train_pid')) else '-'} | restarts {sup.get('restarts')}")
if pr:
    am, bm = pr['active_min'], pr['budget_min']
    eta = ''
    if am > 0.5:
        upd = time.mktime(time.strptime(pr['wall'], '%Y-%m-%d %H:%M:%S'))
        eta = time.strftime('%H:%M', time.localtime(upd + (bm - am) * 60))
    print(f"steps {pr['steps']:,} | active training {am:.1f} / {bm:.0f} min | updated {pr['wall']} | training ends ~{eta}")
print(f"first optimizer update: {st.get('first_update_wall')} | checkpoints: {[c['stem'] for c in st.get('checkpoints', [])]}")
for k, v in (sup.get('evaluated') or {}).items():
    print(f"  DEV {k}: left {v['left']}/{v['n_dir']} right {v['right']}/{v['n_dir']} weaker {v['weaker_rate']:.3f} protective {v['protective']} ({v['tag']})")
print(f"best: {sup.get('best')}")
