#!/usr/bin/env python3
"""PHASE 5 videos (SIMULATION ONLY): the same model and the same start, LEFT config A (current single controller), RIGHT config C (expected
dual controller), in the usual layout (behind view on the green start line, front / side, map with the black torso path and blue / orange
footprints, speed / forward / sideways / heading / pitch / roll, measured feedback rate and configuration in the column header, safety-stop
reason, slow-motion launch with tilt and joint plots). Seeds are picked from the core results (parquet, normal robot):
  successful = both complete, C's lateral mean closest to the C median;  typical = both complete, A's lateral mean closest to A's median;
  failed = A stops and C completes if such a start exists (else both stop).
    dual_videos.py MODEL [test]"""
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
    fb = [s for s in seeds if not by[('A', s)]['completed'] and not by[('C', s)]['completed']]
    if fa or fb:
        out['failed'] = (fa or fb)[0]
    return out, by


def main():
    model = sys.argv[1]
    test = len(sys.argv) > 2
    fam, z = ED.MODELS[model]
    picks = {'test': ED.MODELS and 30100003} if test else pick(model)[0]
    names = []
    for kind, seed in picks.items():
        nm = f"dual_{model.split(' ')[0]}_{kind}_{seed}"
        cols = [(f'{model.split(" ")[0]}  |  A: 1 controller', 'current: 8 servos on one bus', z, 0.0, 'A'),
                (f'{model.split(" ")[0]}  |  C: 2 controllers', 'expected dual: 4 + 4 servos', z, 0.0, 'C')]
        S.VIDEOS.append({'name': nm, 'title': f'{kind.upper()} trial, start {seed}: LEFT 1 controller (A) vs RIGHT 2 controllers (C), parquet', 'family': fam, 'seed': int(seed), 'placement': 'v7_cad',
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
