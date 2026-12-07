import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'walk_v16' / 'v16')); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'night_v17' / 'n17'))
import common17  # noqa
import eval16 as E16
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'lift'
def summ(R, name, st):
    S = [r for r in R if r['name'] == name and r['set'] == st]
    L = E16.lift_summary(S)
    stops = {}
    for r in S:
        if r['stop']: stops[r['stop']] = stops.get(r['stop'], 0) + 1
    return {'n': len(S), 'lift_cm_LR': [round(100 * L['lift_mean_L'], 2), round(100 * L['lift_mean_R'], 2)], 'steps_per_ep': round(float(np.mean([r['n_completed'] for r in S])), 1),
            'travel_m': round(float(np.mean([r['travel_m'] for r in S])), 3), 'slip_mm': round(float(np.nanmean([r['slip_mm'] for r in S])), 1),
            'falls': int(sum(r['fell'] for r in S)), 'balance_fail': int(sum(r['balance_fail'] for r in S)), 'stops': stops,
            'share_ge2cm_LR': [round(L['meet_at']['20']['L'], 2), round(L['meet_at']['20']['R'], 2)], 'n_swings_LR': [L['n_L'], L['n_R']]}
def main(fn):
    R = json.loads((OUT / fn).read_text())
    names = sorted({r['name'] for r in R}, key=lambda n: (n.rstrip('0123456789.'), float(''.join(c for c in n if c.isdigit() or c == '.') or 0)))
    rep = {n: {st: summ(R, n, st) for st in ('nominal', 'robust')} for n in names}
    (OUT / fn.replace('_rows', '_report')).write_text(json.dumps(rep, indent=1))
    for n, v in rep.items():
        for st, o in v.items():
            print(f"{n:14s} {st:7s} lift L/R {o['lift_cm_LR']} cm | steps/ep {o['steps_per_ep']} travel {o['travel_m']} m slip {o['slip_mm']} mm | falls {o['falls']} balfail {o['balance_fail']} stops {o['stops']} | >=2cm {o['share_ge2cm_LR']}")
if __name__ == '__main__':
    main(sys.argv[1])
