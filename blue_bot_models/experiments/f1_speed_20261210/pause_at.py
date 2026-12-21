#!/usr/bin/env python3
"""User 12-10 18:25: stop training at the matched 11.6M point and give the Mac to the video render; compute is reallocated afterwards
to the model judged best. Pauses (SIGSTOP) each run's verified train_line.py trainer + env workers as soon as its ln_<K>k checkpoint
is complete, same mechanism as catchup_v34.py. Paused PIDs -> pause_state.json (resume: kill -CONT <pids>; or restart from ln_<K>k)."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 11600
import catchup_v34 as C  # noqa: E402
C.T = K
C.STF = HERE / 'pause_state.json'

st = json.loads(C.STF.read_text()) if C.STF.exists() else {'T': K, 'paused': {}}
todo = [a for a in ('v32', 'v33', 'v34') if a not in st['paused']]
C.log(f'pause_at {K}k for {todo} (user: stop training, all compute to the video render)')
while todo:
    for arm in list(todo):
        if C.reached(arm, K):
            C.pause(arm, st)
            todo.remove(arm)
    time.sleep(3)
C.log(f'pause_at {K}k: all paused')
