#!/usr/bin/env python3
"""Stop and Stand V15 status (read-only):  .venv/bin/python experiments/stop_and_stand_v15/s15/progress15.py --run s15_20261204"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common15 as C15  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--run', default='s15_20261204'); a = ap.parse_args()
root = C15.RUNS / a.run
sf, pf = root / 'supervisor_state.json', root / 'supervisor.pid'
st = json.loads(sf.read_text()) if sf.exists() else {}
pid = pf.read_text().strip() if pf.exists() else '-'
alive = False
try:
    os.kill(int(pid), 0); alive = True
except Exception:
    pass
print(f"V15 {a.run} | stage: {st.get('stage')} | supervisor pid {pid} ({'alive' if alive else 'NOT running'})")
b = json.loads((root / 'budget.json').read_text()) if (root / 'budget.json').exists() else None
if b:
    print(f"budget {b['steps']:,} per run | {b['lanes']} lanes | training ETA ~{b['eta_training_end']}")
P = json.loads((root / 'parents.json').read_text()) if (root / 'parents.json').exists() else {}
for n in C15.load_config()['order']:
    p = P.get(n)
    if p is None:
        print(f"  {n:20s} waiting for its parent (V14)" if 'v14' in n else f"  {n:20s} queued (starts after V14)"); continue
    if p.get('missing'):
        print(f"  {n:20s} MISSING parent: {p['missing']}"); continue
    d = root / n
    s = json.loads((d / 's15_state.json').read_text()) if (d / 's15_state.json').exists() else {}
    last = (s.get('checkpoints') or [{}])[-1]
    tag = 'DONE' if (d / 'DONE.json').exists() else ('flagged' if n in st.get('flagged', {}) else 'running/queued')
    print(f"  {n:20s} {tag:14s} {s.get('steps', 0):>9,} steps | best {(s.get('best') or {}).get('checkpoint')} | last monitor {last.get('checkpoint')}"
          + (f" stop success {last['cand']['success']['k']}/{last['cand']['n_stop']} (v1 baseline {last['baseline_v1_on_parent']['success']['k']})" if last.get('cand') else ''))
for e in st.get('events', [])[-5:]:
    print('  ', e)
for f in ('STATUS_0800.md', 'gallery/index.html', 'SUMMARY.md'):
    if (root / f).exists():
        print(f"{f}: {root / f}")
