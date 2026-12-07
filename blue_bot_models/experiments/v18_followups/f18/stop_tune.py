"""Offline DEV analysis: fixed-delay curve, and predicted success of every sensor rule from the recorded pre-handoff Pi traces
(before the handoff the hybrid = V15 alone, so a rule's outcome = the outcome of a handoff at the rule's fire time; approximated by the
nearest measured delay). Shortlists rules for exact DEV verification."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
DT = 0.02


def ekey(r):
    return (r['seed'], r['placement'], r['grip'])


def fire_time(tr, g_th, q_th, quiet_s, min_s, tmax):
    acc = 0.0
    for ts, g, q, _l0, _l1 in tr:
        acc = acc + DT if (g < g_th and q < q_th) else 0.0
        if ts >= min_s - 1e-9 and (acc >= quiet_s - 1e-9 or ts >= tmax - 1e-9):
            return ts
    return tmax


def main():
    rows = json.loads((OUT / 'dev_rows.json').read_text())
    by = {}
    for r in rows:
        by.setdefault(ekey(r), {})[r['name']] = r
    eps = sorted(by)
    delays = sorted({float(n[5:]) for n in rows[0:0] or [r['name'] for r in rows] if n.startswith('delay')})
    succ = {d: np.array([by[k][f'delay{d}']['success'] for k in eps]) for d in delays}
    load = np.array([by[k]['load']['success'] for k in eps])
    never = np.array([by[k]['trace']['success'] for k in eps])
    rep = {'n': len(eps), 'load': int(load.sum()), 'never': int(never.sum()), 'delay': {d: int(succ[d].sum()) for d in delays}}
    tl = [by[k]['load']['handoff']['after_req_s'] for k in eps]
    rep['load_handoff_s'] = {'median': float(np.nanmedian([x for x in tl if x is not None])), 'p10': float(np.nanpercentile([x for x in tl if x is not None], 10)),
                             'p90': float(np.nanpercentile([x for x in tl if x is not None], 90)), 'none': sum(x is None for x in tl)}
    # per-swing-phase delay curve
    sw = [str(by[k]['load'].get('swing_at_req')) for k in eps]
    rep['delay_by_swing'] = {s: {d: int(sum(succ[d][i] for i in range(len(eps)) if sw[i] == s)) for d in delays} for s in sorted(set(sw))}
    rep['n_by_swing'] = {s: sw.count(s) for s in set(sw)}
    traces = [by[k]['trace']['x18']['trace'] for k in eps]
    grid = list(itertools.product([0.15, 0.25, 0.4, 0.6], [0.3, 0.5, 0.8, 1.2], [0.06, 0.1, 0.2, 0.3], [0.3, 0.5], [1.2, 1.6]))
    pred = []
    for g, q, qs, mn, tm in grid:
        ft = [fire_time(tr, g, q, qs, mn, tm) for tr in traces]
        idx = [min(delays, key=lambda d: abs(d - f)) for f in ft]
        p = int(sum(succ[d][i] for i, d in enumerate(idx)))
        pred.append({'gyro_th': g, 'qd_th': q, 'quiet_s': qs, 'min_after_req_s': mn, 't_max_s': tm, 'pred': p, 'fire_med': float(np.median(ft)),
                     'fallback_share': float(np.mean([f >= tm - 1e-9 for f in ft]))})
    pred.sort(key=lambda x: (-x['pred'], x['fallback_share'], x['fire_med']))
    rep['sensor_pred_top'] = pred[:15]
    # trace statistics around the true load-accept time (what the Pi signals look like when the feet have accepted weight)
    (OUT / 'dev_tune.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'sensor_pred_top'}, indent=0))
    for p in pred[:15]:
        print(p)


if __name__ == '__main__':
    main()
