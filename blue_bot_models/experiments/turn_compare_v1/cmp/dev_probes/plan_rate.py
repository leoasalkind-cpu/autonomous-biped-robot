"""DEV (CMP_DEV): does rate-limiting the arc's heading plan remove the protective stops at the walking start? SIMULATION ONLY."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmp_scenarios as SC, cmp_sim as CS


def main():
    out = {}
    tasks = []
    variants = {'rate0': {}, 'rate10': {'plan_rate_dps': 10.0}, 'rate15': {'plan_rate_dps': 15.0}, 'rate25': {'plan_rate_dps': 25.0}}
    for v, prm in variants.items():
        for br, R in CS.RADII.items():
            cand = {'name': f'{v}/{br}', 'kind': 'arc', 'radius': R, 'params': prm}
            for A in (15, 45, 90):
                tasks += SC.matched_tasks(cand, 'CMP_DEV', 3, A, offset=500, post_hold_s=0.5, sweep=False)
    rows = [r for r in SC.run_many(tasks, 7) if r.get('standable') and 'error' not in r]
    for v in variants:
        for br in CS.RADII:
            for A in (15, 45, 90):
                rr = [r for r in rows if r['cand'] == f'{v}/{br}' and abs(r['angle_deg']) == A]
                ok = [r for r in rr if r['completed']]
                und = [r['heading_err_deg'] * (1 if r['angle_deg'] > 0 else -1) for r in ok]
                k = f'{v} {br} A{A}'
                out[k] = dict(n=len(rr), stops=sum(r['unsafe'] for r in rr), err_mean=round(float(np.mean(und)), 1),
                              err_p95=round(float(np.percentile(np.abs(und), 95)), 1), end_med=round(float(np.median([r['end_err_mm'] for r in ok])), 0))
                print(k, out[k], flush=True)
    (CS.EXP / 'results' / 'dev_plan_rate.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
