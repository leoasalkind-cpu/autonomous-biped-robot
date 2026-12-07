"""DEV (CMP_DEV) exploration of the scripted arc's distance / heading-lead parameters. SIMULATION ONLY."""
import json, sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmp_scenarios as SC, cmp_sim as CS
if __name__ == '__main__':
    out = {}
    combos = [(b, l) for b in (0.0, -0.03, -0.05) for l in (0.0, 0.04, 0.08)]
    for R in (0.2, 0.3):
        tasks = []
        for b, l in combos:
            cand = {'name': f'R{R}_b{b}_l{l}', 'kind': 'arc', 'radius': R, 'params': {'dist_bias_m': b, 'lead_m': l}}
            for A in (15, 45, 90):
                tasks += SC.matched_tasks(cand, 'CMP_DEV', 2, A, cells=['nominal', 'rand', 'grip_low', 'soft'], post_hold_s=0.5, sweep=False)
        rows = SC.run_many(tasks, 7)
        for b, l in combos:
            for A in (15, 45, 90):
                rr = [r for r in rows if r['cand'] == f'R{R}_b{b}_l{l}' and abs(r['angle_deg']) == A and r.get('standable') and 'error' not in r]
                ok = [r for r in rr if r['completed']]
                f = lambda k: round(float(np.mean([r[k] for r in ok])), 1) if ok else None
                g = lambda k: round(float(np.max([abs(r[k]) for r in ok])), 1) if ok else None
                key = f'R{R} bias {b} lead {l} A{A}'
                out[key] = dict(n=len(rr), unsafe=sum(r['unsafe'] for r in rr), err=f('heading_err_deg') if True else None,
                                err_signed=round(float(np.mean([r['heading_err_deg'] * (1 if r['angle_deg'] > 0 else -1) for r in ok])), 1) if ok else None,
                                along=f('end_along_mm'), across=f('end_across_mm'), end=f('end_err_mm'), endmax=g('end_err_mm'), dev=f('arc_dev_max_mm'), t=f('turn_s'))
                print(key, out[key], flush=True)
    (CS.EXP / 'results' / 'dev_arc_grid.json').write_text(json.dumps(out, indent=1))
