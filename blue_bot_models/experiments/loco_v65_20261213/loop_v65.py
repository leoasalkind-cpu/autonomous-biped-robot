#!/usr/bin/env python3
"""V65 one CYCLE (SIMULATION ONLY; never touches the Pi): the three tracks of cycles/cycleK.json (L = left turn, R = right turn, S = stop)
train IN PARALLEL for HOURS of active PPO each (train_v65.py, own run directory, checkpoints every CKPT_MIN), then every checkpoint of the
block (+ the track's parent) is evaluated on the SAME new held-out seeds (eval_v65: rug x N_RUG, parquet x N_OTHER, friction 8 x N_OTHER;
from rest after a real V60.2 walk + stop, 1.839 kg, Pi bus A, Pi tilt rule). Score per model = (2 x rug + parquet + friction 8) / 4 success
share of the scored segment(s), ties -> fewer Pi-rule stops. Then the FULL target sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)
for the best L and best R turn networks (each with the best stop network) and the parents. Writes results/cycleK.json + CYCLE_K.md and exits
(the controlling session reads them, decides the next cycle and writes cycles/cycle{K+1}.json).
    loop_v65.py K"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
sys.path.insert(0, str(HERE))
import eval_v65 as EV  # noqa: E402

N_RUG, N_OTHER, N_FULL_RUG, N_FULL_OTHER = (int(v) for v in os.environ.get('V65_N', '32,12,16,8').split(','))   # V65_N only for tests
EVAL_ONLY = '--eval-only' in sys.argv                # recovery / test: skip training, evaluate the run directories as they are
TEST_OF = {'L': 'L', 'R': 'R', 'S': 'S'}


def log(msg, k):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(HERE / 'loop.log', 'a') as f:
        f.write(f'[cycle {k}] ' + line + '\n')


TEST_SEED = {'L': 0, 'R': 10000, 'S': 20000}          # same test -> same seeds in every track (paired across tracks too)


def tests_of(t, tr):
    """the tests a track is judged on: L / R / S tracks their own; a joint turn track (e.g. 'J') both directions"""
    return list(tr.get('eval_tests') or {'L': ['L'], 'R': ['R'], 'S': ['S']}.get(t, ['L', 'R']))


def is_stop(tr):
    return tr['config'].get('kind') == 'stop'


def ckpts(run):
    st = json.loads((run / 'state.json').read_text()) if (run / 'state.json').exists() else {'checkpoints': []}
    return [str(run / 'checkpoints' / (c['stem'] + '.zip')) for c in st['checkpoints']]


DEF_SURF = {'rug': N_RUG, 'parquet': N_OTHER, 'fric8': N_OTHER}


def score(s, surfs=None):
    """(2 x rug + every other surface) / (2 + number of others); default surfaces = (2 rug + parquet + fric8) / 4. Ties -> fewer Pi-rule stops."""
    if not s or not s.get('all'):
        return -1.0
    surfs = list(surfs or DEF_SURF)
    g = lambda sf: (s.get(sf) or {}).get('ok') or 0.0  # noqa: E731
    w = {sf: (2.0 if sf == 'rug' else 1.0) for sf in surfs}
    return sum(w[sf] * g(sf) for sf in surfs) / sum(w.values()) - 0.01 * ((s['all'] or {}).get('pi_rule') or 0.0)


def main():
    k = int(sys.argv[1])
    spec = json.loads((HERE / 'cycles' / f'cycle{k}.json').read_text())
    hours, ckmin = float(spec.get('hours', 1.0)), float(spec.get('ckpt_min', 15.0))
    procs = {}
    log(f"start: {', '.join(f'{t}={v['run']}' for t, v in spec['tracks'].items())}; {hours} h each", k)
    for t, tr in spec['tracks'].items():
        if EVAL_ONLY:
            break
        run = HERE / 'runs' / tr['run']
        run.mkdir(parents=True, exist_ok=True)
        if not (run / 'config.json').exists():
            (run / 'config.json').write_text(json.dumps(tr['config'], indent=1))
        fh = open(run / 'train.log', 'a')
        p = subprocess.Popen([PY, str(HERE / 'train_v65.py'), '--run', str(run), '--n-envs', str(tr.get('n_envs', 4)), '--hours', str(hours), '--ckpt-min', str(ckmin)],
                             cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), start_new_session=True)
        procs[t] = p
        log(f'{t}: trainer pid {p.pid} ({run.name})', k)
    t0 = time.time()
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
    # ---------------------------------------------------------------- evaluation of every checkpoint + parent, paired seeds
    seed0 = 67000000 + 100000 * k
    T, cands = [], {}
    for t, tr in spec['tracks'].items():
        run = HERE / 'runs' / tr['run']
        C = ckpts(run)
        cands[t] = [('parent', tr['config']['parent_zip'])] + [(Path(c).stem, c) for c in C]
        for nm, z in cands[t]:
            turn = tr.get('eval_turn', spec['base_turn']) if is_stop(tr) else z
            stop = z if is_stop(tr) else spec['base_stop']
            ES = tr.get('eval_surfaces') or DEF_SURF
            for test in tests_of(t, tr):
                T += EV.tasks(f'{t}|{nm}', test, turn, stop, seed0 + TEST_SEED[test], ES, surfaces=tuple(ES), walker=tr.get('eval_walker', EV.V60_2),
                              profile=tr['config'].get('profile', 'LATE'), v_turn=tr['config'].get('v_turn', 0.015))
    te = time.time()
    R = EV.pool(T)
    log(f'evaluated {len(R)} sequences in {(time.time() - te) / 60:.1f} min, errors {sum("error" in r for r in R)}', k)
    S = EV.summarize(R)
    best = {}
    for t, tr in spec['tracks'].items():
        per = {nm: {test: score((S.get(f'{t}|{nm}') or {}).get(test), tr.get('eval_surfaces')) for test in tests_of(t, tr)} for nm, _ in cands[t]}
        sc = {nm: sum(v.values()) / len(v) for nm, v in per.items()}
        bn = max(sc, key=lambda n: sc[n])
        best[t] = {'name': bn, 'zip': dict(cands[t])[bn], 'score': sc[bn], 'parent_score': sc['parent'], 'scores': sc, 'per_test': per}
        log(f"{t}: best {bn} {sc[bn]:.3f} vs parent {sc['parent']:.3f} | " + ', '.join(f'{n} {v:.3f}' for n, v in sc.items()), k)
    # ---------------------------------------------------------------- FULL target sequence
    stop_best = best['S']['zip'] if 'S' in best else spec['base_stop']
    FT = []
    pairs = [('parent turn + parent stop', spec['base_turn'], spec['base_stop'])]
    if spec.get('anchor_turn') and spec['anchor_turn'] != spec['base_turn']:
        pairs.append((f"anchor turn ({spec.get('anchor_label', 'deployed V3')}) + parent stop", spec['anchor_turn'], spec['base_stop']))
    for t, tr in spec['tracks'].items():
        if not is_stop(tr) and best[t]['name'] != 'parent':
            pairs.append((f'best {t} turn + best stop', best[t]['zip'], stop_best))
    if 'S' in best and best['S']['name'] != 'parent':
        pairs.append(('parent turn + best stop', spec['base_turn'], stop_best))
    for nm, tz, sz in pairs:
        FT += EV.tasks(nm, 'FULL', tz, sz, seed0 + 50000, {'rug': N_FULL_RUG, 'parquet': N_FULL_OTHER, 'fric8': N_FULL_OTHER},
                       profile=spec.get('profile', 'LATE'), v_turn=spec.get('v_turn', 0.015))
    # one-direction turn tracks: does the selected network (and its parent) still turn the OTHER way? (needed for the one-network bundle)
    XT = []
    for t, tr in spec['tracks'].items():
        tt = tests_of(t, tr)
        if is_stop(tr) or len(tt) != 1:
            continue
        other = {'L': 'R', 'R': 'L'}[tt[0]]
        for nm in dict.fromkeys(['parent', best[t]['name']]):
            XT += EV.tasks(f'X{t}|{nm}', other, dict(cands[t])[nm], spec['base_stop'], seed0 + TEST_SEED[other], DEF_SURF,
                           profile=tr['config'].get('profile', 'LATE'), v_turn=tr['config'].get('v_turn', 0.015))
    RF = EV.pool(FT + XT)
    SX = EV.summarize([r for r in RF if r['test'] != 'FULL'])
    RF = [r for r in RF if r['test'] == 'FULL'] + [r for r in RF if r['test'] != 'FULL']
    SF = EV.summarize([r for r in RF if r['test'] == 'FULL'])
    other_dir = {}
    for key, v in SX.items():
        for test, s_ in v.items():
            other_dir[key] = {'test': test, 'score': score(s_), 'rug': (s_.get('rug') or {}).get('ok'), 'parquet': (s_.get('parquet') or {}).get('ok'),
                              'fric8': (s_.get('fric8') or {}).get('ok'), 'fails': (s_.get('all') or {}).get('fails')}
            log(f"other direction {key} on {test}: score {other_dir[key]['score']:.3f} (rug {other_dir[key]['rug']})", k)
    for nm in SF:
        log(f"FULL {nm}: completed {SF[nm]['FULL']['all']['ok']:.2f} (rug {(SF[nm]['FULL'].get('rug') or {}).get('ok')}) fails {SF[nm]['FULL']['all']['fails']}", k)
    out = {'cycle': k, 'spec': spec, 'summary': S, 'best': best, 'full': SF, 'other_direction': other_dir, 'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
           'train_minutes': round((t1 - t0) / 60, 1)}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / f'cycle{k}.json').write_text(json.dumps(out, indent=1, default=float))
    with open(HERE / 'results' / f'cycle{k}_rows.jsonl', 'w') as fh:
        for r in R + RF:
            fh.write(json.dumps(r, default=float) + '\n')
    L = [f'# V65 cycle {k} ({spec.get("idea", "")})', '', f"Finished {out['finished']}; training {out['train_minutes']} min per track.", '',
         '| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |',
         '|---|---|---|---|---|---|---|---|']
    for t, b in best.items():
        s = (S.get(f"{t}|{b['name']}") or {}).get(tests_of(t, spec['tracks'][t])[0]) or {}
        per = ', '.join(f"{sf} {(s.get(sf) or {}).get('ok', 0):.2f}" for sf in (spec['tracks'][t].get('eval_surfaces') or DEF_SURF))
        L.append(f"| {t} | {spec['tracks'][t].get('idea', '')} | {b['name']} | {b['score']:.3f} | {b['parent_score']:.3f} | {per} | "
                 f"{(s.get('all') or {}).get('pi_rule')} | {(s.get('all') or {}).get('fails')} |")
    ntest = lambda b: len(next(iter((b.get('per_test') or {'-': {}}).values())))  # noqa: E731
    if any(ntest(b) > 1 for b in best.values()):
        L += ['', '## Per-test scores (joint tracks)', '']
        for t, b in best.items():
            if ntest(b) > 1:
                L += [f"- {t} {nm}: " + ', '.join(f'{te} {v:.3f}' for te, v in per.items()) for nm, per in b['per_test'].items()]
    if other_dir:
        L += ['', '## Other direction (one-direction tracks: the selected network and its parent turning the other way)', '',
              '| network | test | score | rug | parquet | fric8 | failures |', '|---|---|---|---|---|---|---|']
        L += [f"| {key} | {v['test']} | {v['score']:.3f} | {v['rug']} | {v['parquet']} | {v['fric8']} | {v['fails']} |" for key, v in other_dir.items()]
    L += ['', '## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)', '', '| pair | completed | rug | parquet | fric8 | first failures |', '|---|---|---|---|---|---|']
    for nm, v in SF.items():
        f = v['FULL']
        L.append(f"| {nm} | {f['all']['ok']:.2f} | {(f.get('rug') or {}).get('ok')} | {(f.get('parquet') or {}).get('ok')} | {(f.get('fric8') or {}).get('ok')} | {f['all']['fails']} |")
    (HERE / f'CYCLE_{k}.md').write_text('\n'.join(L) + '\n')
    log('done', k)


if __name__ == '__main__':
    main()
