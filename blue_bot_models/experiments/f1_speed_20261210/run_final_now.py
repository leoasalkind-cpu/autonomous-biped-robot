#!/usr/bin/env python3
"""12-11 01:30 user: "i meant 2 am, start the eval and videos now". Pause the three trainers (SIGSTOP, verified train_line.py PIDs + their
env workers), run final_1211.py at the matched step all three have (newest common 400k checkpoint), then resume them (SIGCONT)."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = ['queue_v35.py', '2026-12-11 12:00']
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402

if __name__ == '__main__':
    Q.LOG = HERE / 'pair_run.log'
    paused = []
    for arm in ('v36', 'v38', 'v40'):
        tp = Q.trainer_pid(arm)
        if tp:
            kids = [int(k) for k in Q.sh('pgrep', '-P', str(tp)).split()]
            os.kill(tp, signal.SIGSTOP)
            for k in kids:
                os.kill(k, signal.SIGSTOP)
            paused += [tp] + kids
            Q.log(f'final-now: paused {arm} trainer {tp} (+{len(kids)}) at steps {Q.steps(arm)}')
    (HERE / 'final_now_paused.json').write_text(json.dumps(paused))
    try:
        subprocess.run([str(Q.ROOT / '.venv/bin/python'), str(HERE / 'final_1211.py')], cwd=str(Q.ROOT), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    finally:
        for p in paused:
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass
        Q.log(f'final-now: resumed {len(paused)} processes')
