#!/usr/bin/env python3
"""Reward audit of the BASELINE (v19_sess_w6000k, deterministic) in its own training env (ss.VSS, w_drift 0) at 1.839 kg: parquet and rug
(eval specs from the surface campaign), commands 0.025 and 0.05 m/s, 16 seeds each. Writes results/audit_rows.json + results/audit.json."""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss  # noqa: E402

SEED0 = 29650000


def one(task):
    import torch as th
    th.set_num_threads(1)
    import ss as SS
    import surf as S
    from stable_baselines3 import PPO
    cd = SS.cfg_d()
    import c3
    import common16 as C16
    import walk19
    walk19.patch()
    c3.install_1839()
    e = SS._cls()(cd, 0.0)
    C16.push_state(e)
    ev = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']
    e.force_surface = ev[task['surface']]
    e.set_cmd(task['cmd'])
    P = PPO.load(str(SS.BASE) + '.zip', device='cpu')
    rows = []
    for i in range(task['n']):
        o, _ = e.reset(seed=task['seed'] + i)
        while True:
            a = P.predict(o[None], deterministic=True)[0][0]
            o, r, term, trunc, info = e.step(a)
            if term or trunc:
                break
        row = info['ss']
        row.update({'seed': task['seed'] + i, 'surface_eval': task['surface'], 'cmd_set': task['cmd'], 'stop9': (info.get('v9') or {}).get('stop')})
        rows.append(row)
    return rows


def main():
    ss.RES.mkdir(exist_ok=True)
    T = [{'surface': s, 'cmd': c, 'seed': SEED0 + 1000 * k + 100 * j, 'n': 4} for k, s in enumerate(('parquet', 'rug')) for c in (0.025, 0.05) for j in range(4)]
    rows = []
    with mp.get_context('spawn').Pool(8, maxtasksperchild=1) as p:
        for r in p.imap_unordered(one, T):
            rows += r
            print(len(rows), flush=True)
    (ss.RES / 'audit_rows.json').write_text(ss.dumps(rows))


if __name__ == '__main__':
    main()
