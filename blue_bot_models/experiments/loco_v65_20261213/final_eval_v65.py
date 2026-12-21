#!/usr/bin/env python3
"""V65 final comparison (SIMULATION ONLY): every candidate turn network on the SAME large seed set, at the 30 s and 36 s profiles.
Tests per candidate x profile: L, R (turn from standing after a V60.2 walk + stop) and FULL (walk, stop, left, right, walk, stop), each on
rug 24 + parquet 8 + friction 8 = 40 sequences, stop = deployed V17 S_hybrid_res 3500k, 0.025 m/s during the turn.
Results go to results/final/<candidate>__<profile>.json (one file per pair; existing pairs are skipped, so candidates can be added later).
    final_eval_v65.py [--workers N] [--profiles P1,P2] name=zip [name=zip ...]      (no names: the built-in candidate list)
    final_eval_v65.py --table                                    (prints / writes results/final/FINAL_TABLE.md)"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / 'results' / 'final'
R = HERE / 'runs'
EXP = HERE.parent
CANDS = {
    'V3_deployed': str(EXP / 'turn_models/turn_90_v3/runs/v3_20261205/best/ckpt_15418k.zip'),
    'c2_R365': str(R / 'c2_R_cont584/checkpoints/ckpt_365k.zip'),
    'c4_L1490': str(R / 'c4_L_noshape_slow30/checkpoints/ckpt_1490k.zip'),
    'c5_R700': str(R / 'c5_R_noshape/checkpoints/ckpt_700k.zip'),
    'c6_J1728': str(R / 'c6_J_slow36_backfloor/checkpoints/ckpt_1728k.zip'),
    'c6_soupA': str(R / 'soup_c6/soupA_L1601_J1728.zip'),
}
PROFILES = ('LATE_SLOW4', 'LATE_SLOW6')
N = {'rug': 24, 'parquet': 8, 'fric8': 8}
SEED = {'L': 71000000, 'R': 71100000, 'FULL': 71200000}


def score(s):
    return (2 * s['rug']['ok'] + s['parquet']['ok'] + s['fric8']['ok']) / 4


def run(cands, workers, profiles=PROFILES):
    import eval_v65 as EV
    import common4 as C4
    OUT.mkdir(parents=True, exist_ok=True)
    T, todo = [], []
    for nm, z in cands.items():
        assert Path(z).exists(), z
        for prof in profiles:
            if (OUT / f'{nm}__{prof}.json').exists():
                continue
            todo.append((nm, prof))
            for test in ('L', 'R', 'FULL'):
                T += EV.tasks(f'{nm}__{prof}', test, z, C4.S_ZIP, SEED[test], N, profile=prof, v_turn=0.025)
    if not T:
        print('nothing to do')
        return
    t0 = time.time()
    rows = EV.pool(T, workers=workers)
    S = EV.summarize(rows)
    for nm, prof in todo:
        key = f'{nm}__{prof}'
        (OUT / f'{key}.json').write_text(json.dumps({'candidate': nm, 'zip': cands[nm], 'profile': prof, 'summary': S[key],
                                                     'rows': [r for r in rows if r['name'] == key]}, indent=1, default=float))
    print(f'{len(rows)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in rows)}', flush=True)


def table():
    L = ['| candidate | profile | left | right | FULL | FULL rug | mean L/R | Pi-rule stops (L/R) | main failures (FULL) |', '|---|---|---|---|---|---|---|---|---|']
    rows = []
    for f in sorted(OUT.glob('*__*.json')):
        d = json.loads(f.read_text())
        S = d['summary']
        l, r, fu = score(S['L']), score(S['R']), score(S['FULL'])
        pi = (S['L']['all']['pi_rule'] + S['R']['all']['pi_rule']) / 2
        rows.append((fu + (l + r) / 2, f"| {d['candidate']} | {d['profile']} | {l:.3f} | {r:.3f} | {fu:.3f} | {S['FULL']['rug']['ok']:.2f} | {(l + r) / 2:.3f} | "
                                        f"{pi:.2f} | {S['FULL']['all']['fails']} |"))
    L += [x[1] for x in sorted(rows, key=lambda x: -x[0])]
    txt = ('# V65 final comparison (simulation; same seeds for every row)\n\nScores = (2 x rug + parquet + friction 8) / 4 success share; 40 sequences '
           'per test (rug 24, parquet 8, friction 8). Sorted by FULL + mean of left / right. Standard error of one score about 0.06.\n\n' + '\n'.join(L) + '\n')
    (OUT / 'FINAL_TABLE.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--table' in a:
        table()
        sys.exit(0)
    w = int(a[a.index('--workers') + 1]) if '--workers' in a else 10
    named = dict(x.split('=', 1) for x in a if '=' in x)
    profs = tuple(a[a.index('--profiles') + 1].split(',')) if '--profiles' in a else PROFILES
    run(named or CANDS, w, profs)
    table()
