#!/usr/bin/env python3
"""Night V19 status:  .venv/bin/python experiments/night_v19/n19/progress19.py"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
run = EXP / 'runs' / (sys.argv[1] if len(sys.argv) > 1 else 'n19_20261206')


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def rd(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                          # noqa: BLE001
        return {}


st, camp = rd(run / 'status.json'), rd(run / 'campaign.json')
pid = (run / 'supervisor.pid').read_text().strip() if (run / 'supervisor.pid').exists() else None
print(f"Night V19 | supervisor PID {pid} {'ALIVE' if alive(pid) else 'NOT RUNNING'} | started {camp.get('started')} | training cutoff {camp.get('cutoff')} | "
      f"deadline {camp.get('deadline')} | now {time.strftime('%H:%M')}")
for n, s in st.get('jobs', {}).items():
    if s.get('state') in ('RUNNING', 'FAILED', 'RETRY'):
        print(f"  {s['state']:8s} {n} pid {s.get('pid')} since {s.get('started')}")
done = [n for n, s in st.get('jobs', {}).items() if s.get('state') == 'DONE']
print(f"  done: {', '.join(done)}")
tr = rd(PKG / 'experiments/turn_models/turn_90_v4/runs' / camp.get('turn', {}).get('run', '') / 'progress.json')
if tr:
    print(f"TURN v4: steps {tr['steps']:,} | active {tr['active_min']:.0f} / {tr['budget_min']:.0f} min (block) | updated {tr['wall']}")
for k, v in sorted(st.get('turn', {}).get('evaluated', {}).items(), key=lambda x: x[1].get('steps', 0)):
    if not v.get('pending'):
        print(f"  DEV {k}: L {v['left']}/{v['n_dir']} R {v['right']}/{v['n_dir']} weaker {v['weaker']:.3f} protective {v['protective']} walk-away {v['walkaway']} "
              f"completed {v['completed']}")
print(f"  best: {st.get('turn', {}).get('best')}  (parent V3 frozen at the selected profile: weaker 0.531, protective 7)")
wl = EXP / 'runs' / camp.get('walk', {}).get('run', '') / camp.get('walk', {}).get('lane', '')
wp = rd(wl / 'progress.json') or rd(wl / 'state.json')
if wp:
    print(f"WALK C_L125: {json.dumps({k: wp[k] for k in list(wp)[:6]})}")
for e in st.get('events', [])[-6:]:
    print('  ' + e)
