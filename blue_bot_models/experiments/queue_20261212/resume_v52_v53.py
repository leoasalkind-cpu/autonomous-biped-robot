#!/usr/bin/env python3
"""Resume after V62 (12-12 ~21:20, SIMULATION ONLY; never touches the Pi). Stages 3-4 of queue_new_runs.py, which was stopped at 18:49 for V62:
  3. resume V52 (lock_v52_20261212, paused 13:57; remaining time from its pause.json; round clock shifted by the pause; each arm restarts
     from its newest checkpoint as gen 1)
  4. start the V53 queue (bus_v53_20261212/queue_v53.py: waits for V52's final, then one vs two controllers for 2 h)"""
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
LOG = HERE / 'queue_new_runs.log'
V52D, V53D = EXP / 'lock_v52_20261212', EXP / 'bus_v53_20261212'


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def main():
    log(f'resume pid {os.getpid()}: V62 done -> V52 resume -> V53 queue')
    P = json.loads((V52D / 'pause.json').read_text())
    S52 = json.loads((V52D / 'orchestrator_state.json').read_text())
    shift = time.time() - time.mktime(time.strptime(P['paused_at'], '%Y-%m-%d %H:%M:%S'))
    S52['t0'] = S52['t0'] + shift
    S52.setdefault('pauses', []).append({'paused_at': P['paused_at'], 'resumed_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'shift_s': shift})
    tmp = V52D / 'orchestrator_state.tmp'
    tmp.write_text(json.dumps(S52, indent=1, default=float))
    tmp.replace(V52D / 'orchestrator_state.json')
    dl = time.time() + float(P['remaining_s'])
    with open(V52D / 'orchestrator.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} RESUMED after V60 / V61 / V60.7-9 / V62 (round clock shifted {shift / 60:.1f} min), new deadline "
                f"{time.strftime('%H:%M', time.localtime(dl))}\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.Popen([PY, str(V52D / 'orchestrate_v52.py'), '--deadline-unix', str(dl)], cwd=str(V52D), env=env,
                         stdout=open(V52D / 'logs' / 'orchestrator.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V52 resumed: pid {p.pid}, deadline {time.strftime("%H:%M", time.localtime(dl))}')
    time.sleep(20)
    q = subprocess.Popen([PY, str(V53D / 'queue_v53.py'), '--hours', '2'], cwd=str(V53D), env=env,
                         stdout=open(V53D / 'logs' / 'queue.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V53 queue started: pid {q.pid}')


if __name__ == '__main__':
    main()
