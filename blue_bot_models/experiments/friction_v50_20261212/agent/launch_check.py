#!/usr/bin/env python3
"""Launch check for the agent walker (SIMULATION ONLY): does Stop_and_Stand hurt the following launch?
Agent sequence in the V19 session simulator (evalc.run19: walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s from the hold ->
Stop_and_Stand -> hold 2 s), 1.839 kg, parquet (+ optional surface), nominal + weak-right robot, V17 hybrid stop.
  first launch ok  = the first walk has no protective stop in its first 5 s (from the start-up stand)
  restart ok       = the 5 s walk after the stop + 3 s hold has no protective stop (from the stop controller's stand)
    launch_check.py OUT.json label=zip [label=zip ...] [--n 32] [--surface parquet]"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
KP = {'nominal': {}, 'weakR': {4: 0.45}}


def seq_task(task):
    sys.path.insert(0, str(EXP / 'overnight_20261208'))
    import evalc as E
    env = E._env19()
    base = env.env
    if not getattr(env, '_kp_wrapped', False):
        orig = env.reset

        def reset(*a, **k):
            o, i = orig(*a, **k)
            for j, f in env._kp.items():
                base.servo.kp[j] = base.servo.kp[j] * f
            return o, i
        env.reset = reset
        env._kp_wrapped = True
    env._kp = KP[task['robot']]
    t = {k: v for k, v in task.items() if k != 'robot'}
    r = E.run19(t)
    b, rs = r.get('brake') or {}, r.get('restart') or {}
    st = r.get('stop_t')
    out = {'label': task['label'], 'robot': task['robot'], 'seed': task['seed'], 'walk_ok': bool(r['completed']), 'walk_stop': r.get('stop'), 'walk_stop_t': st,
           'launch5_ok': bool(r['completed']) or (st is not None and st > 5.0), 'stop_standing': bool(b.get('standing')), 'hold1_ok': bool(b.get('hold_ok')),
           'restart_reached': bool(r.get('restart_reached')), 'restart_ok': bool(rs.get('ok')), 'restart_stop': rs.get('stop'),
           'stop2_standing': bool(rs.get('standing')), 'hold2_ok': bool(rs.get('hold_ok'))}
    out['sequence_ok'] = all(out[k] for k in ('walk_ok', 'stop_standing', 'hold1_ok', 'restart_ok', 'stop2_standing', 'hold2_ok'))
    return out


def run(models, n=32, surface='parquet', seed0=30100000):
    T = [{'label': lab, 'zip': str(z), 'family': 'v19', 'seed': seed0 + i, 'surface': surface, 'placement': 'v7_cad', 'cond': 'nominal',
          'set': 'X', 'mass': '1.839', 'robot': rb} for lab, z in models for rb in KP for i in range(n)]
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        rows = list(p.imap_unordered(seq_task, T, chunksize=1))
    S = {}
    for lab, _ in models:
        for rb in KP:
            R = [r for r in rows if r['label'] == lab and r['robot'] == rb]
            reached = [r for r in R if r['restart_reached']]
            S.setdefault(lab, {})[rb] = {'n': len(R), **{k: sum(r[k] for r in R) for k in ('launch5_ok', 'walk_ok', 'stop_standing', 'hold1_ok', 'restart_reached', 'restart_ok', 'sequence_ok')},
                                         'restart_ok_given_reached': f"{sum(r['restart_ok'] for r in reached)}/{len(reached)}",
                                         'first_stops': sorted({r['walk_stop'] for r in R if r['walk_stop']}), 'restart_stops': sorted({str(r['restart_stop']) for r in reached if r['restart_stop']})}
    return S, rows


if __name__ == '__main__':
    out = Path(sys.argv[1])
    a = sys.argv[2:]
    n = int(a[a.index('--n') + 1]) if '--n' in a else 32
    sf = a[a.index('--surface') + 1] if '--surface' in a else 'parquet'
    models = [tuple(x.split('=', 1)) for x in a if '=' in x]
    S, rows = run(models, n, sf)
    out.write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
    print(json.dumps(S, indent=1, default=float))
