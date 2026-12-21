#!/usr/bin/env python3
"""Queue after V60 (SIMULATION ONLY). User 12-12 ~13:55: "pause the current training and start this one first. when this finishes you can
resume the other training runs in the queue."
  1. wait until V60 is done (pitch_v60_20261212/orchestrator_state.json phase 'done'; or its controller gone for 10 min)
  2. resume V52 (lock_v52_20261212, paused 13:56 with lock_v52_20261212/pause.json remaining_s): shift its round clock t0 by the pause,
     restart orchestrate_v52.py with deadline = now + remaining_s (its crash watch restarts each arm from its newest checkpoint)
  3. start bus_v53_20261212/queue_v53.py (waits for V52 'done', then V53 one vs two controllers for 2 h)
    queue_after_v60.py"""
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
V52D = EXP / 'lock_v52_20261212'
V53D = EXP / 'bus_v53_20261212'
LOG = HERE / 'queue_after_v60.log'


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def alive(pid, word):
    try:
        out = subprocess.run(['ps', '-o', 'command=', '-p', str(int(pid))], capture_output=True, text=True).stdout
    except Exception:                                                    # noqa: BLE001
        return False
    return word in out


def main():
    log(f'queue pid {os.getpid()}: waiting for V60, then resume V52, then V53 queue')
    gone = None
    while True:
        sf = HERE / 'orchestrator_state.json'
        S = json.loads(sf.read_text()) if sf.exists() else {}
        if S.get('phase') == 'done':
            break
        if S and not alive(S.get('controller_pid', 0), 'orchestrate_v60.py'):
            gone = gone or time.time()
            if time.time() - gone > 600:
                log('V60 controller gone without finishing -> continuing the queue anyway')
                break
        else:
            gone = None
        time.sleep(60)
    P = json.loads((V52D / 'pause.json').read_text())
    S52 = json.loads((V52D / 'orchestrator_state.json').read_text())
    paused_unix = time.mktime(time.strptime(P['paused_at'], '%Y-%m-%d %H:%M:%S'))
    shift = time.time() - paused_unix
    S52['t0'] = S52['t0'] + shift                                        # rounds keep their spacing relative to training time
    S52.setdefault('pauses', []).append({'paused_at': P['paused_at'], 'resumed_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'shift_s': shift})
    tmp = V52D / 'orchestrator_state.tmp'
    tmp.write_text(json.dumps(S52, indent=1, default=float))
    tmp.replace(V52D / 'orchestrator_state.json')
    dl = time.time() + float(P['remaining_s'])
    with open(V52D / 'orchestrator.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} RESUMED after V60 (round clock shifted {shift / 60:.1f} min), new deadline "
                f"{time.strftime('%H:%M', time.localtime(dl))}\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.Popen([PY, str(V52D / 'orchestrate_v52.py'), '--deadline-unix', str(dl)], cwd=str(V52D), env=env,
                         stdout=open(V52D / 'logs' / 'orchestrator.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V52 resumed: orchestrate_v52.py pid {p.pid}, deadline {time.strftime("%H:%M", time.localtime(dl))}')
    time.sleep(20)
    q = subprocess.Popen([PY, str(V53D / 'queue_v53.py'), '--hours', '2'], cwd=str(V53D), env=env,
                         stdout=open(V53D / 'logs' / 'queue.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V53 queue started: queue_v53.py pid {q.pid} (starts V53 when V52 is done)')


if __name__ == '__main__':
    main()
