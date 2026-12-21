#!/usr/bin/env python3
"""PHASE 5 videos (SIMULATION ONLY): the same model and the same start, LEFT config A (current single controller), RIGHT config C (expected
dual controller), in the usual layout (behind view on the green start line, front / side, map with the black torso path and blue / orange
footprints, speed / forward / sideways / heading / pitch / roll, measured feedback rate and configuration in the column header, safety-stop
reason, slow-motion launch with tilt and joint plots). Seeds are picked from the core results (parquet, normal robot):
  successful = both complete, C's lateral mean closest to the C median;  typical = both complete, A's lateral mean closest to A's median;
  failed = a start that one configuration loses and the other completes, from the model's more common direction (else both stop).
    dual_videos.py MODEL [test] [--filter]     (--filter adds a third column: C with a 55 ms joint-speed window, the 12-11 diagnostic)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VID = HERE.parent / 'videos_20261209'
sys.path.insert(0, str(VID))
sys.path.insert(0, str(HERE))
import straight_line_videos as S  # noqa: E402
import eval_dual as ED  # noqa: E402


def pick(model):
    R = [json.loads(l) for l in (HERE / 'results' / 'core.jsonl').read_text().splitlines() if l.strip()]
    R = [r for r in R if r['model'] == model and r['surface'] == 'parquet' and r['robot'] == 'nominal']
    by = {(r['bus'], r['seed']): r for r in R}
    seeds = sorted({r['seed'] for r in R if ('A', r['seed']) in by and ('C', r['seed']) in by})
    both = [s for s in seeds if by[('A', s)]['completed'] and by[('C', s)]['completed']]
    out = {}
    if both:
        mc = np.median([by[('C', s)]['lat_mean_abs_cm'] for s in both])
        ma = np.median([by[('A', s)]['lat_mean_abs_cm'] for s in both])
        out['successful'] = min(both, key=lambda s: abs(by[('C', s)]['lat_mean_abs_cm'] - mc))
        out['typical'] = min([s for s in both if s != out['successful']] or both, key=lambda s: abs(by[('A', s)]['lat_mean_abs_cm'] - ma))
    fa = [s for s in seeds if not by[('A', s)]['completed'] and by[('C', s)]['completed']]
    fc = [s for s in seeds if by[('A', s)]['completed'] and not by[('C', s)]['completed']]
    fb = [s for s in seeds if not by[('A', s)]['completed'] and not by[('C', s)]['completed']]
    one = max((fa, fc), key=len)                       # the model's more common split (which configuration loses the start)
    if one:                                            # the most common stop reason within that split, earliest start number
        lose = 'A' if one is fa else 'C'
        from collections import Counter
        top = Counter(by[(lose, s)]['stop'] for s in one).most_common(1)[0][0]
        out['failed'] = next(s for s in one if by[(lose, s)]['stop'] == top)
    elif fb:
        out['failed'] = fb[0]
    return out, by


def main():
    global PARQ
    sys.path.insert(0, str(HERE.parent / 'surface_20261209'))
    import surf as SF
    PARQ = dict(SF.PARQUET)        # the evaluation's parquet (friction draw + contact model), so the video replays the evaluated start
    model = sys.argv[1]
    filt = '--filter' in sys.argv
    test = 'test' in sys.argv[2:]
    fam, z = ED.MODELS[model]
    picks = {'test': ED.MODELS and 30100003} if test else pick(model)[0]
    names = []
    for kind, seed in picks.items():
        nm = f"dual_{model.split(' ')[0]}_{kind}_{seed}"
        cols = [(f'{model.split(" ")[0]}  |  A: 1 controller', 'today: 8 servos, 1 bus', z, 0.0, 'A'),
                (f'{model.split(" ")[0]}  |  C: 2 controllers', 'dual: 4 + 4 servos', z, 0.0, 'C')]
        title = f'{kind.upper()}, start {seed}: LEFT A 1 controller | RIGHT C 2 controllers'
        if filt:
            nm += '_3col'
            cols.append((f'{model.split(" ")[0]}  |  C + speed filter', 'dual + 55 ms speed window', z, 0.0, 'C+v55'))
            title = f'{kind.upper()}, start {seed}: A 1 ctrl | C 2 ctrl | C + speed filter'
        S.VIDEOS.append({'surf': PARQ, 'name': nm, 'title': title, 'family': fam, 'seed': int(seed), 'placement': 'v7_cad',
                         'surface': 'parquet', 'models': cols, 'walk_s': 6.0 if test else 30.0, 'launch': True})
        names.append(nm)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '6']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)
    print(json.dumps({'videos': [str(S.OUT / f'{n}.mp4') for n in names], 'picks': picks}))


if __name__ == '__main__':
    main()
