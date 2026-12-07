#!/usr/bin/env python3
"""V17 status (read-only):  .venv/bin/python experiments/night_v17/n17/progress17.py [--run v17_20261205]"""
import argparse
import json
import os
import re
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / 'runs'


def live_steps(root, arm):
    """latest 'total_timesteps' seen in the trainer's tensorboard-free log: fall back to the newest checkpoint / state."""
    sf = root / arm / 'v17_state.json'
    s = json.loads(sf.read_text()) if sf.exists() else {}
    n = int(s.get('steps', 0))
    lg = root / 'logs' / f'{arm}.log'
    if lg.exists():
        txt = lg.read_text(errors='ignore')[-20000:]
        m = re.findall(r'total_timesteps\s*\|\s*(\d+)', txt)
        if m:
            n = max(n, int(m[-1]))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='v17_20261205')
    a = ap.parse_args()
    root = RUNS / a.run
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
    print(f"V17 {a.run} | stage: {s['stage']} | supervisor pid {pid} ({live}) | updated {age / 60:.0f} min ago | training deadline {s.get('deadline')}")
    b = s.get('budget')
    if b:
        print(f"benchmark: {b['aggregate_steps_per_s']:.0f} steps/s aggregate, measured split turn {b['share']['turn']:.2f} / stop {b['share']['stop']:.2f} / lift "
              f"{b['share']['lift']:.2f} -> env counts {b['n_envs']}")
    for arm, L in (s.get('lanes') or {}).items():
        st = 'DONE' if L['done'] else 'running' if L['running'] else 'FLAGGED' if L['flagged'] else 'queued'
        extra = ''
        if L.get('turn_LR'):
            t = L['turn_LR']
            extra = f"DEV turns L {t[0]}/{t[1]} R {t[2]}/{t[3]}, turned {100 * (L.get('turned_frac') or 0):.0f}% of 90 deg"
        if L.get('stop_success'):
            extra = f"DEV stop-and-hold {L['stop_success'][0]}/{L['stop_success'][1]}"
        if L.get('lift_cm_LR'):
            extra = f"DEV ankle lift L/R {L['lift_cm_LR'][0]:.2f}/{L['lift_cm_LR'][1]:.2f} cm" + (f" milestones {L['milestones']}" if L.get('milestones') else '')
        print(f"  {arm:13s} {L['exp']:4s} {st:8s} steps {live_steps(root, arm):>10,}  chunk to {L.get('until') or 0:>10,}  envs {L.get('n_envs')}  best {L['best']}  "
              f"last {L['last']} score {None if L['last_score'] is None else round(L['last_score'], 3)}  {extra}")
    if s.get('lift_choice'):
        print(f"lift exploratory arm: {s['lift_choice']['arm']} (supported {s['lift_choice']['supported']})")
    for e in s.get('events_tail', [])[-6:]:
        print('   ', e.get('t'), e.get('msg', '')[:220])
    g = root / 'gallery' / 'index.html'
    if g.exists():
        print(f'gallery: open {g}')


if __name__ == '__main__':
    main()
