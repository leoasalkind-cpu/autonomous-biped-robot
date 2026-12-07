import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import turn18 as T
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'turn'
def q(a, p):
    a = [x for x in a if x is not None and np.isfinite(x)]
    return round(float(np.percentile(a, p)), 2) if a else None
def main(tag):
    R = json.loads((OUT / f'{tag}_rows.json').read_text())
    rep = {}
    for n in sorted({r['name'] for r in R}):
        rep[n] = {}
        for d in ('left', 'right'):
            X = [r for r in R if r['name'] == n and r['dir'] == d]
            N = len(X); k = int(sum(r['success'] for r in X))
            o = {'n': N, 'success': k, 'ci95': [round(x, 2) for x in T.C17.wilson(k, N)], 'heading_ok': int(sum(r['heading_ok'] for r in X)),
                 'strict_hold': int(sum(r['strict_hold'] for r in X)), 'v17_success': int(sum(r['v17_success'] for r in X)),
                 'protective': int(sum(r['protective'] for r in X)), 'protective_by': {}}
            for r in X:
                if r['protective_stop']: o['protective_by'][r['protective_stop']] = o['protective_by'].get(r['protective_stop'], 0) + 1
            ok = [r for r in X if not r['protective']]
            for key in ('err_brake', 'err_feet', 'err_stand', 'err_end'):
                v = [r['m18'][key] for r in ok]
                o[key] = {'median': q(v, 50), 'p10': q(v, 10), 'p90': q(v, 90), 'abs_p90': q([abs(x) for x in v if x is not None], 90),
                          'within5': int(sum(1 for x in v if x is not None and abs(x) <= 5))}
            o['rot_during_stop_deg'] = {'median': q([r['m18']['err_end'] - r['m18']['err_brake'] for r in ok if r['m18']['err_end'] is not None and r['m18']['err_brake'] is not None], 50),
                                        'abs_p90': q([abs(r['m18']['err_end'] - r['m18']['err_brake']) for r in ok if r['m18']['err_end'] is not None and r['m18']['err_brake'] is not None], 90)}
            for key in ('cmd_to_brake_s', 'settle_s', 'displacement_m', 'hold_slide_mm', 'hold_speed_mmps', 'extra_steps'):
                o[key] = q([r.get(key) for r in ok], 50)
            o['brake_timeouts'] = int(sum(1 for r in X if r['m18'].get('brake_timeout')))
            fc = {}
            for r in X:
                for c, v in (r.get('strict_checks') or {}).items():
                    if not v: fc[c] = fc.get(c, 0) + 1
            o['strict_failed'] = fc
            rep[n][d] = o
    (OUT / f'{tag}_report.json').write_text(json.dumps(rep, indent=1))
    for n, v in rep.items():
        for d, o in v.items():
            print(f"{n:22s} {d:5s} SUCCESS {o['success']:2d}/{o['n']} head±5 {o['heading_ok']:2d} quiet {o['strict_hold']:2d} prot {o['protective']:2d} {o['protective_by']} | err brake {o['err_brake']['median']} feet {o['err_feet']['median']} stand {o['err_stand']['median']} end {o['err_end']['median']} (|end| p90 {o['err_end']['abs_p90']}) rot {o['rot_during_stop_deg']} | t {o['cmd_to_brake_s']}/{o['settle_s']} s disp {o['displacement_m']} slide {o['hold_slide_mm']} spd {o['hold_speed_mmps']} TO {o['brake_timeouts']} fails {o['strict_failed']}")
if __name__ == '__main__':
    main(sys.argv[1])
