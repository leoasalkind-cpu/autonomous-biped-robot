#!/usr/bin/env python3
"""V67 one EXPERIMENT (SIMULATION ONLY; never touches the Pi): the tracks (arms) of cycles/v67_K.json train IN PARALLEL for `hours` of active
PPO each (train_v67.py, own run directory, checkpoints every ckpt_min), then the parent and the last N_CK checkpoints of every arm are evaluated
on the SAME selection seeds with eval_v67 (per-phase pitch, per-command excursions, completion, falls). Selection score per experiment kind:
  stop      0.35 restart (SW) + 0.25 stop-and-stand (SS) + 0.20 stop-then-turn (SL / SR) completion + 0.20 standing in 5-7 deg + 0.10 standing
            mean near 6 deg - 0.5 falls  (surfaces: 2 x rug + parquet + friction 8)
  turn      0.25 SL + 0.25 SR completion + 0.15 turn-start in 6-8 deg + 0.15 (1 - first-1-s excursion / 8 deg) + 0.10 (1 - first-3-s
            excursion / 10 deg) + 0.10 post-turn standing in 5-7 deg - 0.5 falls
  combined  0.45 FULL + 0.20 mean(SL, SR) + 0.10 SW completion + 0.10 mean in-band (stand, turn_init, turn_stand) + 0.15 (1 - first-1-s
            turn excursion / 8 deg) - 0.5 falls; REGRESSION GUARD: a candidate whose SL, SR or SW completion is more than 0.10 below its
            starting pair on the same seeds is not selected
Writes results/v67_K.json + V67_K.md.
    loop_v67.py K [--eval-only]"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
sys.path.insert(0, str(HERE))
import eval_v67 as EV  # noqa: E402

EVAL_ONLY = '--eval-only' in sys.argv
N_CK = int(os.environ.get('V67_NCK', '3'))
WORKERS = int(os.environ.get('V67_WORKERS', '10'))
SURF_N = dict(zip(('rug', 'parquet', 'fric8'), (int(v) for v in os.environ.get('V67_N', '8,2,2').split(','))))


def log(msg, k):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(HERE / 'loop.log', 'a') as f:
        f.write(f'[V67.{k}] ' + line + '\n')


def ckpts(run):
    st = json.loads((run / 'state.json').read_text()) if (run / 'state.json').exists() else {'checkpoints': []}
    return [str(run / 'checkpoints' / (c['stem'] + '.zip')) for c in st['checkpoints']]


def comp(s):
    """completion with rug weighted x2"""
    if not s:
        return 0.0
    bs = s.get('by_surface') or {}
    w = {sf: (2.0 if sf == 'rug' else 1.0) for sf in bs}
    return sum(w[sf] * bs[sf] for sf in bs) / max(1e-9, sum(w.values())) if bs else s.get('completed', 0.0)


def ph(s, name, key='in_band'):
    v = ((s or {}).get('phase') or {}).get(name) or {}
    return v.get(key)


def exc(s, cmds, key):
    E = (s or {}).get('events') or {}
    X = [E[c][key] for c in cmds if c in E]
    return float(np.mean(X)) if X else None


def falls(S, tests):
    X = [S[t]['fall_fwd'] + S[t]['fall_back'] for t in tests if t in S]
    return float(np.mean(X)) if X else 0.0


def score(kind, S):
    """S = {test: summary}; returns (score, parts)"""
    nz = lambda v, d=0.0: d if v is None else v  # noqa: E731
    if kind == 'stop':
        st_in = [ph(S.get(t), 'stand') for t in ('SS', 'SW', 'SL', 'SR')]
        st_mu = [ph(S.get(t), 'stand', 'mean') for t in ('SS', 'SW', 'SL', 'SR')]
        st_in = float(np.mean([v for v in st_in if v is not None] or [0.0]))
        st_mu = float(np.mean([v for v in st_mu if v is not None] or [10.0]))
        P = {'SW': comp(S.get('SW')), 'SS': comp(S.get('SS')), 'SLR': (comp(S.get('SL')) + comp(S.get('SR'))) / 2, 'stand_in': st_in,
             'stand_mean': st_mu, 'falls': falls(S, ('SS', 'SW', 'SL', 'SR'))}
        sc = 0.35 * P['SW'] + 0.25 * P['SS'] + 0.20 * P['SLR'] + 0.20 * st_in + 0.10 * max(0.0, 1.0 - abs(st_mu - 6.0) / 3.0) - 0.5 * P['falls']
        return sc, P
    if kind == 'turn':
        e1 = nz(exc_turn(S, 'exc_1s'), 8.0)
        e3 = nz(exc_turn(S, 'exc_3s'), 10.0)
        ti = float(np.mean([nz(ph(S.get(t), 'turn_init')) for t in ('SL', 'SR')]))
        ts = float(np.mean([nz(ph(S.get(t), 'turn_stand')) for t in ('SL', 'SR')]))
        P = {'SL': comp(S.get('SL')), 'SR': comp(S.get('SR')), 'turn_init_in': ti, 'exc_1s': e1, 'exc_3s': e3, 'turn_stand_in': ts, 'falls': falls(S, ('SL', 'SR'))}
        sc = (0.25 * P['SL'] + 0.25 * P['SR'] + 0.15 * ti + 0.15 * max(0.0, 1.0 - e1 / 8.0) + 0.10 * max(0.0, 1.0 - e3 / 10.0) + 0.10 * ts - 0.5 * P['falls'])
        return sc, P
    e1 = nz(exc_turn(S, 'exc_1s'), 8.0)
    ib = [ph(S.get(t), p_) for t in ('FULL', 'SL', 'SR', 'SW') for p_ in ('stand', 'turn_init', 'turn_stand')]
    ib = float(np.mean([v for v in ib if v is not None] or [0.0]))
    P = {'FULL': comp(S.get('FULL')), 'SLR': (comp(S.get('SL')) + comp(S.get('SR'))) / 2, 'SL': comp(S.get('SL')), 'SR': comp(S.get('SR')),
         'SW': comp(S.get('SW')), 'in_band': ib, 'exc_1s': e1, 'falls': falls(S, ('FULL', 'SL', 'SR', 'SW'))}
    sc = 0.45 * P['FULL'] + 0.20 * P['SLR'] + 0.10 * P['SW'] + 0.10 * ib + 0.15 * max(0.0, 1.0 - e1 / 8.0) - 0.5 * P['falls']
    return sc, P


def exc_turn(S, key):
    X = [exc(S.get(t), ('L', 'R'), key) for t in ('SL', 'SR', 'FULL') if S.get(t)]
    X = [x for x in X if x is not None]
    return float(np.mean(X)) if X else None


def candidates(tr):
    run = HERE / 'runs' / tr['run']
    C = ckpts(run)
    sel = C[-N_CK:] if N_CK > 0 else C
    return [('parent', tr['config']['parent_zip'])] + [(Path(c).stem, c) for c in sel]


def eval_tasks(k, spec, t, tr, nm, z):
    """per-track evaluation tasks of one candidate (the track's kind decides which network the candidate replaces)"""
    E = spec['eval']
    kp = float(tr['config'].get('k_post', 0.15))
    if tr['config']['kind'] == 'stop':
        walker, stop, turn = spec['walker'], z, tr.get('eval_turn', spec['base_turn'])
    else:
        walker, stop, turn = spec['walker'], tr.get('eval_stop', spec['base_stop']), z
    T = []
    for i, test in enumerate(tr.get('tests') or E['tests']):
        T += EV.tasks(f'{t}|{nm}', test, walker, stop, turn, E['seed0'] + 10000 * i, SURF_N, surfaces=tuple(SURF_N), profile=spec['profile'],
                      v_turn=spec['v_turn'], k_post=kp)
    return T


def wait_v67_1_clean(k):
    """V67.1's first selection evaluation (16:23) failed in every sequence (eval_v67 bug, fixed 16:28) and is re-run with --eval-only.
    V67.3 starts from the V67.1 / V67.2 bests and the queue writes its spec from results/v67_1.json, so wait (at most 90 min) for a clean
    V67.1 evaluation, then rebuild cycles/v67_3.json from it (the queue's version is kept as cycles/v67_3_queue_written.json)."""
    rows = HERE / 'results' / 'v67_1_rows.jsonl'

    def clean():
        try:
            L = [json.loads(x) for x in rows.read_text().splitlines() if x.strip()]
            return bool(L) and not any('error' in r for r in L)
        except Exception:                                                 # noqa: BLE001
            return False
    t0 = time.time()
    if not clean():
        log('waiting for the clean V67.1 re-evaluation before building V67.3', k)
    while not clean() and time.time() - t0 < 5400:
        time.sleep(30)
    if not clean():
        log('V67.1 re-evaluation not clean after 90 min: keeping the queue-written V67.3 spec', k)
        return
    import queue_v67 as Q
    p = HERE / 'cycles' / 'v67_3.json'
    keep = HERE / 'cycles' / 'v67_3_queue_written.json'
    if p.exists() and not keep.exists():
        keep.write_text(p.read_text())
    sp = Q.spec3()
    p.write_text(json.dumps(sp, indent=1))
    log(f"V67.3 spec rebuilt from the clean V67.1 evaluation after {(time.time() - t0) / 60:.1f} min: stop {sp['from']['stop']['track']} "
        f"{sp['from']['stop']['name']} (k_post {sp['from']['stop']['k_post']:g}), turn {sp['from']['turn']['track']} {sp['from']['turn']['name']}", k)


def main():
    k = int(sys.argv[1])
    if k == 3 and not EVAL_ONLY:
        wait_v67_1_clean(k)
    spec = json.loads((HERE / 'cycles' / f'v67_{k}.json').read_text())
    hours, ckmin = float(spec.get('hours', 1.0)), float(spec.get('ckpt_min', 10.0))
    procs = {}
    log(f"start: {', '.join(f'{t}={v['run']}' for t, v in spec['tracks'].items())}; {hours} h each", k)
    t0 = time.time()
    for t, tr in spec['tracks'].items():
        if EVAL_ONLY:
            break
        run = HERE / 'runs' / tr['run']
        if (run / 'state.json').exists():
            raise SystemExit(f'{run} exists: refusing to overwrite (new experiments get new run names)')
        run.mkdir(parents=True, exist_ok=False)
        (run / 'config.json').write_text(json.dumps(tr['config'], indent=1))
        fh = open(run / 'train.log', 'a')
        p = subprocess.Popen([PY, str(HERE / 'train_v67.py'), '--run', str(run), '--n-envs', str(tr.get('n_envs', 3)), '--hours', str(hours), '--ckpt-min', str(ckmin)],
                             cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V67_RUNS=str(HERE / 'runs')),
                             start_new_session=True)
        procs[t] = p
        log(f'{t}: trainer pid {p.pid} ({run.name}, {tr.get("n_envs", 3)} envs)', k)
    limit = hours * 3600 + 1800
    while any(p.poll() is None for p in procs.values()) and time.time() - t0 < limit:
        time.sleep(30)
    for t, p in procs.items():
        if p.poll() is None:
            log(f'{t}: still running after the limit -> CHECKPOINT_NOW', k)
            (HERE / 'runs' / spec['tracks'][t]['run'] / 'CHECKPOINT_NOW').touch()
    t1 = time.time()
    while any(p.poll() is None for p in procs.values()) and time.time() - t1 < 300:
        time.sleep(10)
    for t, p in procs.items():
        log(f'{t}: trainer exit {p.returncode}', k)
    # ------------------------------------------------------------ selection evaluation (paired seeds across arms and the parent)
    T, cands = [], {}
    for t, tr in spec['tracks'].items():
        cands[t] = candidates(tr)
        for nm, z in cands[t]:
            T += eval_tasks(k, spec, t, tr, nm, z)
    te = time.time()
    R = EV.pool(T, workers=WORKERS)
    log(f'evaluated {len(R)} sequences in {(time.time() - te) / 60:.1f} min, errors {sum("error" in r for r in R)}', k)
    S = EV.summarize(R)
    best = {}
    for t, tr in spec['tracks'].items():
        kind = spec.get('score_kind') or tr['config']['kind']
        res = {nm: score(kind, S.get(f'{t}|{nm}') or {}) for nm, _ in cands[t]}
        ok = dict(res)
        if kind == 'combined':                                            # regression guard vs the starting pair (the parent row)
            P0 = res['parent'][1]
            ok = {nm: v for nm, v in res.items() if nm == 'parent' or all(v[1][x] >= P0[x] - 0.10 for x in ('SL', 'SR', 'SW'))}
        bn = max(ok, key=lambda n: ok[n][0])
        newest = cands[t][-1][0]
        best[t] = {'name': bn, 'zip': dict(cands[t])[bn], 'score': res[bn][0], 'parent_score': res['parent'][0], 'parts': res[bn][1],
                   'parent_parts': res['parent'][1], 'scores': {n: v[0] for n, v in res.items()}, 'all_parts': {n: v[1] for n, v in res.items()},
                   'export': bn if bn != 'parent' else newest, 'export_zip': dict(cands[t])[bn if bn != 'parent' else newest],
                   'guard_excluded': sorted(set(res) - set(ok)), 'k_post': float(tr['config'].get('k_post', 0.15)), 'kind': tr['config']['kind']}
        log(f"{t}: best {bn} {res[bn][0]:.3f} vs parent {res['parent'][0]:.3f} | " + ', '.join(f'{n} {v[0]:.3f}' for n, v in res.items()), k)
    out = {'experiment': k, 'spec': spec, 'summary': S, 'best': best, 'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'train_minutes': round((t1 - t0) / 60, 1)}
    if EVAL_ONLY:                                                         # evaluation re-run: keep the training time of the original run
        try:
            prev = json.loads((HERE / 'results' / f'v67_{k}.json').read_text())
            out['train_minutes'] = prev.get('train_minutes', out['train_minutes'])
        except Exception:                                                 # noqa: BLE001
            pass
        out['eval_rerun'] = out['finished']
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / f'v67_{k}.json').write_text(json.dumps(out, indent=1, default=float))
    with open(HERE / 'results' / f'v67_{k}_rows.jsonl', 'w') as fh:
        for r in R:
            fh.write(json.dumps({x: y for x, y in r.items() if x != 'trace'}, default=float) + '\n')
    L = [f'# V67.{k}: {spec.get("idea", "")}', '', f"Finished {out['finished']}; training {out['train_minutes']} min (arms in parallel).", '',
         '| arm | idea | best | score | parent score | parts (best) | parts (parent) |', '|---|---|---|---|---|---|---|']
    f3 = lambda d: ', '.join(f'{a} {b:.2f}' if isinstance(b, float) else f'{a} {b}' for a, b in d.items())  # noqa: E731
    for t, b in best.items():
        L.append(f"| {t} | {spec['tracks'][t].get('idea', '')} | {b['name']} | {b['score']:.3f} | {b['parent_score']:.3f} | {f3(b['parts'])} | {f3(b['parent_parts'])} |")
    L += ['', 'All candidates: ' + '; '.join(f"{t}: " + ', '.join(f'{n} {v:.3f}' for n, v in b['scores'].items()) for t, b in best.items())]
    (HERE / f'V67_{k}.md').write_text('\n'.join(L) + '\n')
    log('done', k)


if __name__ == '__main__':
    main()
