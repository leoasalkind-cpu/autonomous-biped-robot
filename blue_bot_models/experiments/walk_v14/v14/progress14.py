#!/usr/bin/env python3
"""V14 status (read-only):  .venv/bin/python experiments/walk_v14/v14/progress14.py --run <RUN_ID>"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C13  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); a = ap.parse_args()
root = C13.RUNS / a.run
f = root / 'status.json'
if not f.exists():
    raise SystemExit(f'{f}: no status yet')
s = json.loads(f.read_text())
alive = False
try:
    os.kill(int(s['supervisor_pid']), 0); alive = True
except Exception:
    pass
print(f"V14 {a.run} | stage: {s['stage']} | supervisor pid {s['supervisor_pid']} ({'alive' if alive else 'NOT running'}) | updated {s['updated']}")
if s.get('total_budget'):
    print(f"steps {s['total_steps']:,} / {s['total_budget']:,} ({100 * s['total_steps'] / s['total_budget']:.0f} %), budget {s['budget_per_run']:,} per run"
          + (f" | {s.get('aggregate_steps_per_s', 0):.0f} steps/s | training ends ~{s.get('eta_training_end')} | gallery ~{s.get('eta_gallery')}" if s.get('eta_training_end') else ''))
def live_steps(n, v):
    f = root / n / 'episodes_train.csv'
    try:
        with open(f, 'rb') as fh:
            fh.seek(max(0, f.stat().st_size - 4000))
            last = [x for x in fh.read().decode(errors='ignore').splitlines() if x and x[0].isdigit()][-1]
        return max(v['steps'], int(last.split(',')[0]))
    except Exception:
        return v['steps']


tot = 0
for n, v in (s.get('runs') or {}).items():
    v['steps'] = live_steps(n, v)
    tot += v['steps']
for n, v in (s.get('runs') or {}).items():
    tag = 'DONE' if v['done'] else 'FLAGGED' if v['flagged'] else 'running' if v['running'] else 'queued'
    print(f"  {n:12s} {tag:8s} {v['steps']:>10,}  last monitor {v['last_monitor']}  best {v['best']}")
    sf = root / n / 'v14_state.json'
    if sf.exists():
        st = json.loads(sf.read_text())
        cur = st.get('curriculum')
        if cur:
            print(f"      clearance target {cur['H_mm']} mm{' (direct 75 mm attempt)' if cur.get('direct75') else ''}; milestones saved: "
                  + (', '.join(f"{m['H_mm']} mm -> {m['checkpoint']} (reliable {m['reliable_mm']} mm)" for m in cur['milestones']) or 'none yet'))
        last = (st.get('checkpoints') or [{}])[-1]
        if last.get('checkpoint'):
            print(f"      last monitor {last['checkpoint']}: {last.get('verdict')} score {last.get('score', 0):.3f} | reliable {last.get('reliable_mm')} mm | "
                  f"nominal balance failures {last['nominal']['balance_fail']['k']}/{last['nominal']['n']} | robust {last['robust']['balance_fail']['k']}/{last['robust']['n']}")
if s.get('total_budget'):
    print(f"live total {tot:,} / {s['total_budget']:,} steps ({100 * tot / s['total_budget']:.1f} %)")
print(f"flagged: {list(s['flagged']) or 'none'} | Claude repairs used: {s['repairs_used']}/2")
for ev in s['events_tail'][-5:]:
    print('  ', ev)
for g in (root / 'snapshot' / 'index.html', root / 'gallery' / 'index.html'):
    if g.exists():
        print(f'{g.parent.name.upper()}: open {g}')
