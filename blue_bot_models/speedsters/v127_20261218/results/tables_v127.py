#!/usr/bin/env python3
"""SIMULATION ONLY (12-19 08:40, V127 wrap-up): tables of the V127 Pi walkers vs their parents -> results/tables_v127.md / .json.
Sources (results/eval):
  fin_*    the orchestrator's final evaluation (seeds 12,000,000 + 101 k; every 4M checkpoint was ranked on these)
  fresh_*  the wrap-up re-test on NEW seeds (13,000,000 + 101 k): clean n 96 at mu 1.0 / 1.5 / 2.0, weak n 48, disturbance test n 192
The disturbance test is the same fixed protocol (eval_v127 --pert std): push 0.6 (0.24 m/s) at 3 s, trip 0.7 at 6 s, slip or sag 1.0 at 9 s.
    tables_v127.py"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / 'eval'
ROWS = [('A', 'v126_fric1_8000k', 'parent A (V126, mu 1.0)'), ('A', 'v127_a_16000k', 'best A (score)'), ('A', 'v127_a_40000k', 'A, best clean sum'),
        ('A', 'v127_a_final_46019k', 'final A'),
        ('B', 'v126_fric2_8000k', 'parent B (V126, mu 2.0)'), ('B', 'v127_b_40000k', 'best B (score)'), ('B', 'v127_b_final_46336k', 'final B')]
KINDS = ('push', 'trip', 'slip', 'sag')


def load(tag):
    return {s['stem']: s for s in json.loads((E / f'{tag}.json').read_text())['summary']}


def ci(k, n):
    """95 % Wilson interval of k/n, in %"""
    if not n:
        return (float('nan'), float('nan'))
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (100 * (c - h), 100 * (c + h))


def main():
    T = {}
    for src in ('fin', 'fresh'):
        T[src] = {'clean': {mu: load(f'{src}_clean_mu{mu}_n96') for mu in ('1.0', '1.5', '2.0')},
                  'weak': load(f'{src}_weak_mu1.5_n48'),
                  'pert': load('fin_pert_mu1.5_n96' if src == 'fin' else 'fresh_pert_mu1.5_n192')}
    out, md = {}, ['# V127 tables (simulation; trained governor lead, self pace, real-servo settings, standing start, 12 s)', '',
                   '`fin` = the seeds every checkpoint was ranked on (12,000,000 + 101 k). `fresh` = new seeds (13,000,000 + 101 k), a re-test '
                   'free of the best-of-12 selection effect.', '']
    for src, title in (('fin', 'Ranking seeds (fin)'), ('fresh', 'Fresh seeds (re-test)')):
        npert = 96 if src == 'fin' else 192
        md += [f'## {title}', '',
               f'| Walker | Role | Clean full mu 1.0 / 1.5 / 2.0 (of 96) | Sum | Weak hip (48) | Disturbance test full (of {npert}) | Disturbances survived (95 % CI) '
               '| push / trip / slip / sag | Falls in first 2 s (clean, 3 mu) | Median end speed (clean) | Drift cm/m |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for run, stem, role in ROWS:
            c = [T[src]['clean'][mu][stem] for mu in ('1.0', '1.5', '2.0')]
            w, p = T[src]['weak'][stem], T[src]['pert'][stem]
            lo, hi = ci(p['pert_ok'], p['pert_n'])
            row = {'clean': [x['full'] for x in c], 'clean_sum': sum(x['full'] for x in c), 'weak': w['full'], 'pert_full': p['full'],
                   'pert_n_eps': npert, 'pert_ok': [p['pert_ok'], p['pert_n']], 'pert_kinds': {k: p[f'pert_{k}'] for k in KINDS},
                   'first2s': sum(x.get('falls_first_2s', 0) for x in c), 'v_end_med': sum(x['v_end_med'] for x in c) / 3,
                   'drift': sum(x['drift_med_cm_per_m'] for x in c) / 3}
            out.setdefault(src, {})[stem] = row
            pk = ' / '.join(f"{a}/{b}" for a, b in row['pert_kinds'].values())
            md.append(f"| `{stem}` | {role} | {' / '.join(map(str, row['clean']))} | {row['clean_sum']} | {row['weak']} | {row['pert_full']} | "
                      f"{p['pert_ok']}/{p['pert_n']} = {100 * p['pert_ok'] / max(p['pert_n'], 1):.0f} % ({lo:.0f}–{hi:.0f}) | {pk} | {row['first2s']} | "
                      f"{row['v_end_med']:.3f} | {row['drift']:.1f} |")
        md.append('')
    # pooled disturbance test (fin 96 + fresh 192 = 288 starts)
    md += ['## Disturbance test pooled over both seed sets (96 + 192 = 288 starts, mu 1.5)', '',
           '| Walker | Full runs | Disturbances survived (95 % CI) | Push survived | Trip survived |', '|---|---|---|---|---|']
    for run, stem, role in ROWS:
        a, b = out['fin'][stem], out['fresh'][stem]
        ok, n = a['pert_ok'][0] + b['pert_ok'][0], a['pert_ok'][1] + b['pert_ok'][1]
        pu = [a['pert_kinds']['push'][i] + b['pert_kinds']['push'][i] for i in (0, 1)]
        tr = [a['pert_kinds']['trip'][i] + b['pert_kinds']['trip'][i] for i in (0, 1)]
        lo, hi = ci(ok, n)
        out.setdefault('pooled', {})[stem] = {'full': a['pert_full'] + b['pert_full'], 'ok': [ok, n], 'push': pu, 'trip': tr}
        md.append(f"| `{stem}` ({role}) | {a['pert_full'] + b['pert_full']}/288 | {ok}/{n} = {100 * ok / n:.0f} % ({lo:.0f}–{hi:.0f}) | "
                  f"{pu[0]}/{pu[1]} = {100 * pu[0] / pu[1]:.0f} % | {tr[0]}/{tr[1]} = {100 * tr[0] / tr[1]:.0f} % |")
    md.append('')
    (HERE / 'tables_v127.md').write_text('\n'.join(md))
    (HERE / 'tables_v127.json').write_text(json.dumps(out, indent=1))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
