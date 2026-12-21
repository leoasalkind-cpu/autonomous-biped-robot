#!/usr/bin/env python3
"""User 12-10 20:00: v35 = v34 + foot / torso forward-vector terms (line.py ARMS['v35']); 20:05: v32.2 = v32 + the same terms.
Each new run starts as a FORK of its parent run at the 11.6M checkpoint the comparison and the videos used: checkpoint ln_11600k (+ its
VecNormalize), the parent's tuner weight (dir_weight.json, train_state 'dir'), pitch k (pitch.json, 'pk') and history are copied into
runs/<new>/, so training resumes at 11.6M with identical PPO / tuner state and step counts stay matched with the parent (v34 continues
from 11.6M in its own run dir as the control). The parent's run dir is only read. Refuses to overwrite an existing run dir."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'v13_line_20261209' / 'runs'
K = 'ln_11600k'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fork(src, dst, K=K):
    s, d = RUNS / src, RUNS / dst
    if d.exists():
        sys.exit(f'{d} exists - not touching it')
    (d / 'checkpoints').mkdir(parents=True)
    for suf in ('.zip', '_vecnormalize.pkl'):
        shutil.copy2(s / 'checkpoints' / f'{K}{suf}', d / 'checkpoints' / f'{K}{suf}')
    for f in ('dir_weight.json', 'pitch.json'):
        shutil.copy2(s / f, d / f)
    st = json.loads((s / 'train_state.json').read_text())
    for k in ('final', 'done', 'pid'):
        st.pop(k, None)
    st['arm'] = dst
    st['fork'] = {'from_run': src, 'checkpoint': K, 'zip_sha256': sha(s / 'checkpoints' / f'{K}.zip'), 'at': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'parent_wd': st.get('dir', {}).get('wd'), 'parent_pitch_k': st.get('pk', {}).get('k'),
                  'note': 'history / tuner state up to here are the parent run; the arm weights (line.ARMS[arm]) apply from the first resume'}
    (d / 'train_state.json').write_text(json.dumps(st, indent=1, default=float))
    print(f"{src} -> {dst}: {K} sha {st['fork']['zip_sha256'][:12]}, wd {st['fork']['parent_wd']}, pitch k {st['fork']['parent_pitch_k']}")


if __name__ == '__main__':
    if len(sys.argv) == 4:                                 # 21:12: fork_v35.py v35 v36 ln_14400k
        fork(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        fork('v34', 'v35')
        fork('v32', 'v32.2')
