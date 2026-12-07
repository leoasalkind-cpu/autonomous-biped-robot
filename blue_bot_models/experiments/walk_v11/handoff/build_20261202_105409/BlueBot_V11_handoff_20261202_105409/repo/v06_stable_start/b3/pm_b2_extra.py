#!/usr/bin/env python3
"""Postmortem addendum (EVALUATION ONLY): V06-B2 50K / 150K / 250K vs V06-A2 at 0.070, same seeds as pm_b2 (legacy n 16, robot n 10)
-> results/pm_b2_extra.json. Used to choose experiment C's starting checkpoint."""
import json, multiprocessing as mp, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_b2 as PM
if __name__ == '__main__':
    pool = mp.get_context('spawn').Pool(8); t0 = time.time(); out = {}
    v = 0.070
    pols = {f'v06a2@{v:.3f}': (PM.B.b_spec(None), 'v2', v)}
    for ck in ('checkpoint_50k', 'checkpoint_150k', 'checkpoint_250k'):
        pols[f'{ck[11:]}@{v:.3f}'] = (PM.B.b_spec(PM.RUN / f'{ck}.zip'), 'v2', v)
    for start, n in (('legacy', 16), ('robot', 10)):
        seeds = PM.AE.seed_set('V06B3_PM', n, PM.AE.VV.GOAL_CELLS, offset=0 if start == 'legacy' else 500)
        r = PM.evaluate(pols, seeds, pool, start)
        if start == 'robot':
            r, _ = PM.AE.VV.standable_only(r)
        for by in r.values():
            for rows in by.values():
                for x in rows:
                    x['late'] = float(x['unsafe'] > 0 and x.get('su_back_stop', 0) + x.get('su_fwd_stop', 0) == 0)
        base = r[f'v06a2@{v:.3f}']
        for k in pols:
            if k.startswith('v06a2'):
                continue
            for key in ('unsafe', 'cruise_mps', 'late'):
                out[f'{start}|{k}|{key}'] = PM.paired(r[k], base, key)
            out[f'{start}|{k}|stiffslow'] = PM.paired(r[k], base, 'unsafe', [c for c in PM.AE.VV.STIFFSLOW_CELLS if c in r[k]])
        print(start, 'done', f'{time.time() - t0:.0f}s', flush=True)
    pool.close()
    (HERE.parent / 'results' / 'pm_b2_extra.json').write_text(json.dumps(out, indent=1))
    for k, x in out.items():
        print(k, [round(y, 4) for y in x[:3]], x[3])
