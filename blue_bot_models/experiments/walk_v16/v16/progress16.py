#!/usr/bin/env python3
"""V16 status (read-only):  .venv/bin/python experiments/walk_v16/v16/progress16.py [--run v16_20261204]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='v16_20261204')
    a = ap.parse_args()
    root = C16.RUNS / a.run
    sf = root / 'status.json'
    if not sf.exists():
        print(f'{root}: no status yet')
        return
    s = json.loads(sf.read_text())
    pid = s.get('supervisor_pid')
    try:
        os.kill(int(pid), 0)
        live = 'alive'
    except Exception:                                        # noqa: BLE001
        live = 'NOT running'
    age = time.time() - time.mktime(time.strptime(s['updated'], '%Y-%m-%d %H:%M:%S'))
    print(f"V16 {a.run} | stage: {s['stage']} | supervisor pid {pid} ({live}) | updated {s['updated']} ({age / 60:.0f} min ago)")
    if s.get('lanes_parallel'):
        print(f"lanes in parallel: {s['lanes_parallel']} | steps {s.get('total_steps', 0):,} of {s.get('cleared_steps', 0):,} cleared"
              + (f" | {s['aggregate_steps_per_s']:.0f} steps/s | cleared work done ~{s['eta_cleared_work']}" if s.get('aggregate_steps_per_s') else ''))
    for n, v in (s.get('runs') or {}).items():
        st = 'DONE' if v['done'] else 'running' if v['running'] else 'FLAGGED' if v['flagged'] else 'queued'
        lift = f"last DEV lift L/R {v['last_lift_cm_L_R'][0]:.2f}/{v['last_lift_cm_L_R'][1]:.2f} cm" if v.get('last_lift_cm_L_R') else ''
        print(f"  {n:6s} {st:8s} {v['steps']:>11,} / {v['cleared_to'] or 0:>11,}  best {v['best']}  last {v['last_monitor']} {v.get('last_verdict') or ''} "
              f"score {v['last_score'] if v.get('last_score') is None else round(v['last_score'], 3)}  {lift}")
    print(f"flagged: {s.get('flagged') or 'none'} | Claude repairs used: {s.get('repairs_used', 0)}/2")
    for e in s.get('events_tail', [])[-6:]:
        print('   ', e)
    if (root / 'gallery' / 'index.html').exists():
        print(f"gallery: open {root / 'gallery' / 'index.html'}")


if __name__ == '__main__':
    main()
