#!/usr/bin/env python3
"""V130 tables (SIMULATION ONLY, 12-19 23:40): parent v127_a_16000k vs each run's best and final, on the ranking seeds (12,000,000; fin_*)
and the fresh seeds (13,000,000; conf_*), and both combined. Back-to-walk share = training-log back_ok_share over the 2M steps before the
checkpoint (share of disturbances after which the robot is back in band 1 s later; run A logs it with no reward). -> tables_v130.md / .json"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
E = HERE / 'eval'
W = ['v127_a_16000k', 'v130_a_24000k', 'v130_a_final_27644k', 'v130_b_20000k', 'v130_b_final_27464k']
KINDS = ('push', 'trip', 'slip', 'sag')
def S(tag): return {s['stem']: s for s in json.loads((E / f'{tag}.json').read_text())['summary']}
R = {'rank': {'clean': {mu: S(f'fin_clean_mu{mu}_n96') for mu in (1.0, 1.5, 2.0)}, 'weak': S('fin_weak_mu1.5_n48'), 'pert': S('fin_pert_mu1.5_n96')},
     'fresh': {'clean': {mu: S(f'conf_clean_mu{mu}_n96') for mu in (1.0, 1.5, 2.0)}, 'weak': S('conf_weak_mu1.5_n48'), 'pert': S('conf_pert_mu1.5_n192')}}
def back(stem):
    if not stem.startswith('v130_'): return None
    run = '_'.join(stem.split('_')[:2])
    st = json.loads((HERE.parent / 'runs' / run / 'checkpoints' / f'{stem}_state.json').read_text())['steps']
    L = [json.loads(l) for l in open(HERE.parent / 'logs' / f'train_{run}.log') if l.startswith('{"steps"')]
    x = [d['back_ok_share'] for d in L if st - 2_000_000 < d['steps'] <= st and d.get('back_ok_share') is not None]
    return float(np.mean(x)) if x else None
rows = []
for w in W:
    o = {'walker': w}
    for k in ('rank', 'fresh'):
        c = [R[k]['clean'][mu][w] for mu in (1.0, 1.5, 2.0)]
        p = R[k]['pert'][w]
        o[k] = {'clean_by_mu': [x['full'] for x in c], 'clean': sum(x['full'] for x in c), 'clean_n': sum(x['n'] for x in c),
                'weak': R[k]['weak'][w]['full'], 'weak_n': R[k]['weak'][w]['n'], 'pert': p['full'], 'pert_n': p['n'],
                'surv': [p['pert_ok'], p['pert_n']], 'kinds': {kk: p[f'pert_{kk}'] for kk in KINDS},
                'v_end': float(np.mean([x['v_end_med'] for x in c])), 'first2s': sum(x['falls_first_2s'] for x in c)}
    o['all'] = {'clean': o['rank']['clean'] + o['fresh']['clean'], 'clean_by_mu': [a + b for a, b in zip(o['rank']['clean_by_mu'], o['fresh']['clean_by_mu'])],
                'weak': o['rank']['weak'] + o['fresh']['weak'], 'pert': o['rank']['pert'] + o['fresh']['pert'],
                'surv': [o['rank']['surv'][0] + o['fresh']['surv'][0], o['rank']['surv'][1] + o['fresh']['surv'][1]],
                'kinds': {kk: [o['rank']['kinds'][kk][0] + o['fresh']['kinds'][kk][0], o['rank']['kinds'][kk][1] + o['fresh']['kinds'][kk][1]] for kk in KINDS},
                'first2s': o['rank']['first2s'] + o['fresh']['first2s']}
    o['back_ok_share'] = back(w)
    rows.append(o)
pc = lambda a: f"{100 * a[0] / a[1]:.0f} %" if a[1] else '-'   # noqa: E731
md = ['# V130 tables (simulation; standing start, 12 s, self pace, trained lead 0.03; parent v127_a_16000k)', '',
      '## Combined: ranking seeds (12,000,000) + fresh seeds (13,000,000)', '',
      '| Walker | Clean mu 1.0 / 1.5 / 2.0 (of 192 each) | Clean total (of 576) | Weak hip (of 96) | Disturbance test full (of 288) | Disturbances survived | push / trip / slip / sag survived | Falls in first 2 s (clean) | End speed (fresh) | Back in band 1 s after (training log) |',
      '|---|---|---|---|---|---|---|---|---|---|']
for o in rows:
    a = o['all']
    bk = '-' if o['back_ok_share'] is None else f"{o['back_ok_share']:.2f}"
    md.append(f"| `{o['walker']}` | {' / '.join(map(str, a['clean_by_mu']))} | {a['clean']} | {a['weak']} | {a['pert']} | {pc(a['surv'])} | "
              f"{' / '.join(pc(a['kinds'][k]) for k in KINDS)} | {a['first2s']} | {o['fresh']['v_end']:.3f} | "
              f"{bk} |")
for k, title in (('rank', 'Ranking seeds only (12,000,000; the checkpoints were picked on these)'), ('fresh', 'Fresh seeds only (13,000,000; not used for picking)')):
    md += ['', f'## {title}', '', '| Walker | Clean mu 1.0 / 1.5 / 2.0 | Clean total | Weak | Disturbance test full | Survived | push / trip / slip / sag | End speed |', '|---|---|---|---|---|---|---|---|']
    for o in rows:
        r = o[k]
        md.append(f"| `{o['walker']}` | {' / '.join(map(str, r['clean_by_mu']))} | {r['clean']}/{r['clean_n']} | {r['weak']}/{r['weak_n']} | {r['pert']}/{r['pert_n']} | "
                  f"{r['surv'][0]}/{r['surv'][1]} ({pc(r['surv'])}) | {' / '.join(f'{a}/{b}' for a, b in r['kinds'].values())} | {r['v_end']:.3f} |")
(HERE / 'tables_v130.md').write_text('\n'.join(md) + '\n')
(HERE / 'tables_v130.json').write_text(json.dumps(rows, indent=1, default=float))
print('\n'.join(md))
