#!/usr/bin/env python3
"""DEV-seed tuning of the scripted baseline (SIMULATION ONLY; SAS_DEV seeds only, never the SELECT / FINAL sets).
    .venv/bin/python sas_tune.py <round-name> '<json list of {name, params}>' [n_seeds] [scenarios]"""
import json, sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sas_scenarios as SC

def summarize(rows):
    rows = [r for r in rows if r.get('standable')]
    req = [r for r in rows if r['stop_requested']]
    ok = [r for r in req if not r['unsafe_after_stop']]
    cr = [r['travel_after_stop_m'] for r in ok if r['scenario'] in ('stop_left', 'stop_right', 'stop_steady') and r['settle_s'] is not None]
    su = [r['travel_after_stop_m'] for r in ok if r['scenario'] == 'stop_startup' and r['settle_s'] is not None]
    st = [r['settle_s'] for r in ok if r['settle_s'] is not None]
    dr = [r['drift_m'] for r in ok if r['settle_s'] is not None]
    f = lambda x, q: float(np.percentile(x, q)) if x else float('nan')
    return dict(n=len(rows), pre=sum(r['unsafe_before_stop'] for r in rows), post=len(req) - len(ok),
                post_reasons=sorted({f"{r['cell']}/{r['scenario']}:{r['unsafe_reason']}" for r in req if r['unsafe_after_stop']}),
                stood=f"{len(st)}/{len(ok)}", trav_mean=1000 * float(np.mean(cr)) if cr else float('nan'), trav_p95=1000 * f(cr, 95),
                start_p95=1000 * f(su, 95), settle_p95=f(st, 95), settle_max=f(st, 100), drift_p95=1000 * f(dr, 95), drift_max=1000 * f(dr, 100),
                slide_max=1000 * max([r['foot_slide_m'] for r in ok if r['settle_s'] is not None] or [float('nan')]),
                both_min=min([r['both_loaded_frac'] for r in ok if r['settle_s'] is not None] or [float('nan')]),
                tilt_max=max([max(abs(r['pitch_change_deg']), abs(r['roll_change_deg'])) for r in ok if r['settle_s'] is not None] or [float('nan')]),
                knee_max=max([r['knee_asym_deg'] for r in ok if r['settle_s'] is not None] or [float('nan')]),
                lift=sum(r['liftoffs_standing'] for r in ok))

if __name__ == '__main__':
    rnd, variants = sys.argv[1], json.loads(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    scen = sys.argv[4].split(',') if len(sys.argv) > 4 else ['stop_startup', 'stop_left', 'stop_right', 'stop_steady']
    out = Path(__file__).resolve().parents[1] / 'results' / 'dev_tuning'
    res = {}
    for v in variants:
        rows = SC.run_many(SC.tasks_for('SAS_DEV', n, scenarios=scen, params=v['params']), 7, label=v['name'])
        bad = [r for r in rows if 'error' in r]
        if bad: print(bad[0]['tb']); sys.exit(1)
        s = summarize(rows); res[v['name']] = {'params': v['params'], **s}
        print(v['name'], json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in s.items()}), flush=True)
    (out / f'{rnd}.json').write_text(json.dumps(res, indent=1, default=float))
