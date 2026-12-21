#!/usr/bin/env python3
"""V53 queue (SIMULATION ONLY): waits until the V52 controller is done (lock_v52_20261212/orchestrator_state.json phase 'done'), picks
the best V52 final model (highest final held-out score among the 4 arms), writes fork.json and starts orchestrate_v53.py for HOURS hours.
Fallback if V52 ends without a final evaluation: the arm whose best-so-far had the highest last round score.
    queue_v53.py [--hours 2]"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V52D = EXP / 'lock_v52_20261212'
PY = str(EXP.parent / '.venv/bin/python')
HOURS = float(sys.argv[sys.argv.index('--hours') + 1]) if '--hours' in sys.argv else 2.0
LOG = HERE / 'queue_v53.log'


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def alive(pid):
    try:
        out = subprocess.run(['ps', '-o', 'command=', '-p', str(int(pid))], capture_output=True, text=True).stdout
    except Exception:                                                    # noqa: BLE001
        return False
    return 'orchestrate_v52.py' in out


def main():
    log(f'queue pid {os.getpid()}: waiting for V52 to finish, then V53 for {HOURS} h')
    gone_since = None
    while True:
        S = json.loads((V52D / 'orchestrator_state.json').read_text())
        if S.get('phase') == 'done' and (V52D / 'results' / 'final.json').exists():
            break
        if not alive(S.get('controller_pid', 0)):
            gone_since = gone_since or time.time()
            if time.time() - gone_since > 600:
                log('V52 controller gone without a final evaluation -> fallback pick from the rounds')
                break
        else:
            gone_since = None
        time.sleep(60)
    S = json.loads((V52D / 'orchestrator_state.json').read_text())
    arms = [a for a in S['arms']]
    fin = V52D / 'results' / 'final.json'
    if S.get('phase') == 'done' and fin.exists():
        F = json.loads(fin.read_text())
        scores = {a: F['models'][a]['score'] for a in arms if a in F['models']}
        why = 'highest V52 final held-out score'
    else:
        F = {}
        scores = {}
        for a in arms:
            R = S['arms'][a].get('rounds') or []
            scores[a] = max([r['score_cand'] if r['decision'] == 'promote' else r['score_inc'] for r in R] or [-1e9])
        why = 'fallback: best last-round score'
    best = max(scores, key=scores.get)
    inc = S['arms'][best]['incumbent']
    fresh = inc in (None, 'start')
    start = json.loads((V52D / 'fork.json').read_text())[best] if fresh else inc
    wd = (F.get('wd') or {}).get(best)
    if wd is None:
        try:
            wd = json.loads((V52D / 'runs' / best / 'train_state.json').read_text())['dir']['wd']
        except Exception:                                                # noqa: BLE001
            wd = None
    fork = {'parent_arm': best, 'start': start, 'wd': wd, 'fresh_rms': fresh, 'picked_by': why, 'scores': scores,
            'at': time.strftime('%Y-%m-%d %H:%M:%S')}
    (HERE / 'fork.json').write_text(json.dumps(fork, indent=1))
    log(f'picked {best} ({Path(start).name}, wd {wd}, fresh normaliser {fresh}) by {why}: {scores}')
    dl = time.time() + 3600 * HOURS
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.Popen([PY, str(HERE / 'orchestrate_v53.py'), '--deadline-unix', str(dl)], cwd=str(HERE), env=env,
                         stdout=open(HERE / 'logs' / 'orchestrator.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'started orchestrate_v53.py pid {p.pid}, deadline {time.strftime("%H:%M", time.localtime(dl))}')


if __name__ == '__main__':
    main()
