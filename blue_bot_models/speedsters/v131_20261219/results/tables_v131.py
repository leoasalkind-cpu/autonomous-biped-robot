#!/usr/bin/env python3
"""V131 tables (SIMULATION ONLY, 12-20 08:50): parent v130_b_20000k vs each strategy's best (corrected ranking over all 4M checkpoints)
and final, on the ranking seeds (12,000,000; rk_* parent + finals, rka_* 4M checkpoints) and the fresh seeds (13,000,000; cf_* parent +
finals, cfa_* bests), and both combined. Same score as the orchestrator (0.25 hard clean + 0.35 soft floors + 0.10 weak + 0.30
disturbance test, full-run shares), here on the combined runs. -> tables_v131.md / .json"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / 'eval'
PARENT = 'v130_b_20000k'
SEL = json.loads((HERE / 'final_selection_all.json').read_text())
ARMS = ('v131_steps', 'v131_calm', 'v131_smooth')
STRAT = {'v131_steps': 'steps (capture-point reward)', 'v131_calm': 'calm (near-fall barrier)', 'v131_smooth': 'smooth (gentle commands)'}
FINAL = {a: next(r['stem'] for r in SEL[a]['rows'] if '_final_' in r['stem']) for a in ARMS}
BEST = {a: SEL[a]['best']['stem'] for a in ARMS}
W = [PARENT] + [x for a in ARMS for x in (BEST[a], FINAL[a])]
MUS = (1.0, 1.5, 2.0)
RUGS = ('soft_mild', 'rug_soft', 'rug_thick')
KINDS = ('push', 'trip', 'slip', 'sag')


def S(tag):
    p = E / f'{tag}.json'
    return {s['stem']: s for s in json.loads(p.read_text())['summary']} if p.exists() else {}


def merged(*tags):
    out = {}
    for t in tags:
        out.update(S(t))
    return out


SETS = {'rank': {'clean': {mu: merged(f'rk_clean_mu{mu}_n96', f'rka_clean_mu{mu}_n96') for mu in MUS},
                 'rug': {g: merged(f'rk_{g}_n96', f'rka_{g}_n96') for g in RUGS},
                 'weak': merged('rk_weak_mu1.5_n48', 'rka_weak_mu1.5_n48'), 'pert': merged('rk_pert_mu1.5_n96', 'rka_pert_mu1.5_n96')},
        'fresh': {'clean': {mu: merged(f'cf_clean_mu{mu}_n96', f'cfa_clean_mu{mu}_n96') for mu in MUS},
                  'rug': {g: merged(f'cf_{g}_n96', f'cfa_{g}_n96') for g in RUGS},
                  'weak': merged('cf_weak_mu1.5_n48', 'cfa_weak_mu1.5_n48'), 'pert': merged('cf_pert_mu1.5_n192', 'cfa_pert_mu1.5_n192')}}


def row(stem):
    r = {'stem': stem, 'clean': [0, 0, 0], 'clean_n': [0, 0, 0], 'rug': [0, 0, 0], 'rug_n': [0, 0, 0], 'weak': 0, 'weak_n': 0, 'pert': 0, 'pert_n': 0,
         'pert_ok': 0, 'pert_ev': 0, 'kinds': {k: [0, 0] for k in KINDS}, 'first2': 0, 'v_hard': [], 'v_rug': [], 'rug_stops': {}, 'hard_stops': {},
         'imp_p99': [], 'drift': [], 'by_set': {}}
    for name, D in SETS.items():
        b = {}
        for i, mu in enumerate(MUS):
            s = D['clean'][mu][stem]
            r['clean'][i] += s['full']; r['clean_n'][i] += s['n']; r['first2'] += s['falls_first_2s']
            r['v_hard'].append(s['v_end_med']); r['imp_p99'].append(s['imp_p99_bw']); r['drift'].append(s['drift_med_cm_per_m'])
            for k, v in s['stops'].items():
                r['hard_stops'][k] = r['hard_stops'].get(k, 0) + v
            b[f'clean_mu{mu}'] = s['full']
        for i, g in enumerate(RUGS):
            s = D['rug'][g][stem]
            r['rug'][i] += s['full']; r['rug_n'][i] += s['n']
            if s['v_end_med'] == s['v_end_med']:
                r['v_rug'].append(s['v_end_med'])
            for k, v in s['stops'].items():
                r['rug_stops'][k] = r['rug_stops'].get(k, 0) + v
            b[g] = s['full']
        s = D['weak'][stem]; r['weak'] += s['full']; r['weak_n'] += s['n']; b['weak'] = s['full']
        s = D['pert'][stem]; r['pert'] += s['full']; r['pert_n'] += s['n']; b['pert'] = [s['full'], s['n']]
        r['pert_ok'] += s['pert_ok']; r['pert_ev'] += s['pert_n']
        for k in KINDS:
            r['kinds'][k][0] += s[f'pert_{k}'][0]; r['kinds'][k][1] += s[f'pert_{k}'][1]
        r['by_set'][name] = b
    sh = lambda a, n: sum(a) / sum(n)
    r['score'] = 0.25 * sh(r['clean'], r['clean_n']) + 0.35 * sh(r['rug'], r['rug_n']) + 0.10 * r['weak'] / r['weak_n'] + 0.30 * r['pert'] / r['pert_n']
    r['v_hard'] = sum(r['v_hard']) / len(r['v_hard'])
    r['v_rug'] = sum(r['v_rug']) / len(r['v_rug']) if r['v_rug'] else float('nan')
    r['imp_p99'] = sum(r['imp_p99']) / len(r['imp_p99'])
    r['drift'] = sum(r['drift']) / len(r['drift'])
    return r


def name(stem):
    if stem == PARENT:
        return f'parent `{stem}`'
    a = next(x for x in ARMS if stem.startswith(x + '_'))
    return f"`{stem}`" + (' **best**' if stem == BEST[a] else ' (final)')


def main():
    R = [row(s) for s in W]
    md = ['# V131 tables: parent vs each strategy\'s best and final (simulation)', '',
          'Standing start, 12 s, real-servo timing, trained speed governor. Each test ran on the ranking seeds (12,000,000; the bests were '
          'picked on these, which flatters them) and on fresh seeds (13,000,000; not used for picking). **Combined below = both sets.** '
          'Bests = the corrected ranking over all 4M checkpoints (`final_selection_all.md`). 4000k / 8000k are from before the 02:25 shared '
          'change (soft floor in 60 % of episodes, mu 0.9-2.2; after: 40 %, mu 0.9-2.0).', '',
          '## Combined (ranking + fresh seeds)', '',
          '| Walker | Hard floor mu 1.0 / 1.5 / 2.0 (of 192 each) | Hard total (of 576) | Soft mild / rug soft / rug thick (of 192 each) | Soft total (of 576) | '
          'Weak right hip (of 96) | Disturbance test, full runs (of 288) | Disturbances survived | Trips survived | Falls in first 2 s (hard) | '
          'End speed hard / rug (m/s sim) | Score |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in R:
        md.append(f"| {name(r['stem'])} | {' / '.join(map(str, r['clean']))} | {sum(r['clean'])} | {' / '.join(map(str, r['rug']))} | {sum(r['rug'])} | "
                  f"{r['weak']} | {r['pert']} | {100 * r['pert_ok'] / r['pert_ev']:.0f} % | {100 * r['kinds']['trip'][0] / r['kinds']['trip'][1]:.0f} % | "
                  f"{r['first2']} | {r['v_hard']:.3f} / {r['v_rug']:.3f} | {r['score']:.3f} |")
    md += ['', 'The disturbance test is a push of 0.24 m/s at 3 s, a toe trip at 6 s, and a slip or leg sag at 9 s, at mu 1.5. '
           'Score = 0.25 hard + 0.35 soft + 0.10 weak + 0.30 disturbance (full-run shares of the combined runs).', '',
           '## How the soft-floor runs ended (combined, all three soft floors, 576 runs each)', '',
           '| Walker | Finished | Tip-over (tilt stop) | Breakage stop (hard impact or overloaded joint) | Hard-floor stops: tilt / breakage (of 576) | Impact p99 hard (body weights) |',
           '|---|---|---|---|---|---|']
    for r in R:
        md.append(f"| {name(r['stem'])} | {sum(r['rug'])} | {r['rug_stops'].get('pi_tilt', 0)} | {r['rug_stops'].get('broke', 0)} | "
                  f"{r['hard_stops'].get('pi_tilt', 0)} / {r['hard_stops'].get('broke', 0)} | {r['imp_p99']:.2f} |")
    md += ['', '## Each set separately', '',
           '| Walker | Set | Hard 1.0 / 1.5 / 2.0 (of 96) | Soft mild / rug soft / rug thick (of 96) | Weak (of 48) | Disturbance test |', '|---|---|---|---|---|---|']
    for r in R:
        for nm_, b in r['by_set'].items():
            md.append(f"| {name(r['stem'])} | {nm_} | {b['clean_mu1.0']} / {b['clean_mu1.5']} / {b['clean_mu2.0']} | {b['soft_mild']} / {b['rug_soft']} / "
                      f"{b['rug_thick']} | {b['weak']} | {b['pert'][0]} of {b['pert'][1]} |")
    (HERE / 'tables_v131.md').write_text('\n'.join(md) + '\n')
    (HERE / 'tables_v131.json').write_text(json.dumps({'best': BEST, 'final': FINAL, 'rows': R}, indent=1, default=float))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
