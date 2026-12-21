#!/usr/bin/env python3
"""V50 comparison videos (SIMULATION ONLY), the usual layout (experiments/videos_20261209/straight_line_videos.py: behind view on the green
start line, front + side views, top-down map, live stats, slow-motion 5 s launch with torso pitch / roll + joint plots).
User 12-12: "show me the comparison videos of the 4 new friction models vs their parent".
  v50_vs_parent_fric<L>   parent v13_CL_clearance_3500k | v50_<L>_friction_steangth (final), on friction level L
  v50_all_rug             parent | v50_4 | v50_6 | v50_8 | v50_10 on the simulated rug (the user's real test surface)
Starts: from the FINAL held-out evaluation (results/final.jsonl, same harness: bus A, nominal robot, 1.839 kg, 30 s): a TYPICAL start =
all shown models complete it, and the child's mean sideways offset is closest to its median (no cherry-picking).
    videos_v50.py [test]"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
VID = EXP / 'videos_20261209'
DC = EXP / 'dual_controller_20261211'
for p in (str(VID), str(DC), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import straight_line_videos as S  # noqa: E402
import friction_study as FS  # noqa: E402
import eval_dual as ED  # noqa: E402

LEVELS = (4, 6, 8, 10)


def typical(R, models, surface, ref_model):
    by = {(r['model'], r['seed']): r for r in R if r['surface'] == surface}
    seeds = sorted({s for (m, s) in by if all((mm, s) in by for mm in models)})
    ok = [s for s in seeds if all(by[(m, s)]['completed'] for m in models)] or seeds
    med = np.median([by[(ref_model, s)]['lat_mean_abs_cm'] for s in ok])
    s = min(ok, key=lambda s: abs(by[(ref_model, s)]['lat_mean_abs_cm'] - med))
    return s, {m: (by[(m, s)]['completed'], by[(m, s)]['stop'], round(by[(m, s)]['dist_m'], 2), round(by[(m, s)]['lat_end_cm'], 1)) for m in models}


def main():
    test = 'test' in sys.argv[1:]
    F = json.loads((HERE / 'results' / 'final.json').read_text())
    R = [json.loads(l) for l in (HERE / 'results' / 'final.jsonl').read_text().splitlines() if l.strip()]
    rel = {m: str(Path(F['paths'][m] + '.zip').relative_to(EXP)) if F['paths'][m] != 'parent' else
           'walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip' for m in F['paths']}
    stem = {m: F['stems'][m] for m in F['paths']}
    par = ('parent v13_CL_clearance_3500k', 'original walk (agent bundle v3late)', rel['parent'], 0.0, 'A')
    names, picks = [], {}
    allk = [f'v50_{L}_friction_steangth' for L in LEVELS]
    rug_seed = typical(R, ['parent'] + allk, 'rug', 'parent')[0]        # one rug start for both rug videos (3 columns fit the launch panel)
    jobs = [(f'fric{L}', [f'v50_{L}_friction_steangth']) for L in LEVELS] + [('rug', allk[:2]), ('rug', allk[2:])]
    if test:
        jobs = jobs[:1]
    for surface, kids in jobs:
        seed, outc = typical(R, ['parent'] + kids, surface, kids[0] if len(kids) == 1 else 'parent')
        if surface == 'rug':
            by = {(r['model'], r['seed']): r for r in R if r['surface'] == 'rug'}
            seed = rug_seed
            outc = {m: (by[(m, seed)]['completed'], by[(m, seed)]['stop'], round(by[(m, seed)]['dist_m'], 2), round(by[(m, seed)]['lat_end_cm'], 1)) for m in ['parent'] + kids}
        cols = [par] + [(f'{k.replace("_friction_steangth", "")} {stem[k]}', f'trained on friction {k.split("_")[1]}', rel[k], 0.0, 'A') for k in kids]
        nm = f'v50_vs_parent_{surface}' if len(kids) == 1 else 'v50_vs_parent_rug_' + '_'.join(k.split('_')[1] for k in kids)
        if test:
            nm += '_test'
        what = (f'friction level {surface[4:]} (mu {0.45 + 0.205 * int(surface[4:]):.2f})' if surface.startswith('fric') else 'simulated rug (ESTIMATE)')
        S.VIDEOS.append({'surf': FS.surf_spec(surface), 'name': nm, 'title': f'V50 vs parent - {what}, typical held-out start {seed} / v7_cad, 1.839 kg',
                         'family': 'v13', 'seed': int(seed), 'placement': 'v7_cad', 'surface': 'parquet', 'models': cols,
                         'walk_s': 6.0 if test else 30.0, 'launch': True, 'bus': 'A'})
        names.append(nm)
        picks[nm] = {'seed': seed, 'eval_outcome (completed, stop, dist m, sideways end cm)': outc}
        print(nm, seed, outc, flush=True)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '3']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)
    (HERE / 'results' / ('videos_test.json' if test else 'videos.json')).write_text(json.dumps({'videos': {n: str(S.OUT / f'{n}.mp4') for n in names}, 'picks': picks}, indent=1, default=str))
    print(json.dumps({'videos': [str(S.OUT / f'{n}.mp4') for n in names]}, default=str))


if __name__ == '__main__':
    main()
