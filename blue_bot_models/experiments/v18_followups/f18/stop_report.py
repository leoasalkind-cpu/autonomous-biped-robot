import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop18 as S
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
def wil(k, n): return S.C17.wilson(k, n)
def main(fn='fresh_rows.json'):
    R = [r for r in json.loads((OUT / fn).read_text()) if r.get('stop_spec') is not None]
    names = ['v1', 'V15'] + [f'{p}|{k}' for p in ('untrained', 'res3500') for k in ('load', 'delay0.8', 'sensor')]
    rep = {}
    for n in names:
        X = [r for r in R if r['name'] == n]
        k = int(sum(r['success'] for r in X)); N = len(X)
        o = {'n': N, 'success': k, 'ci95': wil(k, N), 'protective': int(sum(r['protective'] for r in X)), 'falls': int(sum(r['fall'] for r in X))}
        fc = {}
        for r in X:
            for c, ok in (r.get('checks') or {}).items():
                if not ok: fc[c] = fc.get(c, 0) + 1
        o['failed_checks'] = fc
        hold = [r for r in X if (r.get('hold') or {}).get('n')]
        o['hold_slide_med_mm'] = float(np.median([1000 * r['hold']['slide_m'] for r in hold])) if hold else None
        o['hold_speed_med_mmps'] = float(np.median([1000 * r['hold'].get('speed_avg_max', np.nan) for r in hold])) if hold else None
        if 'x18' in (X[0] if X else {}):
            fs = np.array([r['x18']['foot_slide_mm'] for r in hold])
            o['foot_slide_med_mm_LR'] = np.median(fs, 0).round(2).tolist() if len(fs) else None
            o['foot_slide_p90_mm_LR'] = np.percentile(fs, 90, 0).round(2).tolist() if len(fs) else None
            o['foot_slide_over5_LR'] = [int((fs[:, 0] > 5).sum()), int((fs[:, 1] > 5).sum())] if len(fs) else None
            cl = [S.classify(r) for r in X]
            o['handoff_class'] = {c: cl.count(c) for c in ('early', 'on_time', 'late', 'none')}
            o['handoff_class_success'] = {c: int(sum(r['success'] for r, cc in zip(X, cl) if cc == c)) for c in ('early', 'on_time', 'late', 'none')}
            ha = [r['handoff']['after_req_s'] for r in X if r['handoff']['after_req_s'] is not None]
            dl = [r['handoff']['after_req_s'] - r['x18']['t_load_after_req'] for r in X if r['handoff']['after_req_s'] is not None and r['x18']['t_load_after_req'] is not None]
            o['handoff_after_req_med_s'] = float(np.median(ha)) if ha else None
            o['handoff_minus_load_s'] = {'median': float(np.median(dl)), 'p10': float(np.percentile(dl, 10)), 'p90': float(np.percentile(dl, 90))} if dl else None
            o['extra_steps_after_handoff'] = int(sum(1 for r in X if r['handoff'].get('post_steps', 0) > 0))
            o['post_handoff_slide_med_mm'] = float(np.median([r['handoff']['post_slide_mm'] for r in X if r['handoff']['after_req_s'] is not None]))
        o['by_swing'] = {}
        for sw in ('left swing', 'right swing', 'double support', 'both unloaded'):
            Y = [r for r in X if r.get('swing_at_req') == sw]
            if Y: o['by_swing'][sw] = [int(sum(r['success'] for r in Y)), len(Y)]
        rep[n] = o
    (OUT / fn.replace('_rows', '_report')).write_text(json.dumps(rep, indent=1))
    for n, o in rep.items():
        print(n, {k: v for k, v in o.items() if k not in ('ci95',)}, 'CI', [round(x, 2) for x in o['ci95']])
if __name__ == '__main__':
    main(*sys.argv[1:])
