"""Overnight campaign report -> experiments/overnight_20261208/REPORT_OVERNIGHT.md (SIMULATION ONLY)."""
import json
import math
from pathlib import Path

import evalc as E

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
PAR = {'v13': 'v13_cl_str_4000k', 'v19': 'v19_sess_w6000k'}


def f(x, d=1):
    return '-' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{d}f}'


def pct(lo_hi):
    return f'{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f} %'


def reasons(s):
    return ', '.join(f'{k} {v}' for k, v in sorted(s['watchdog'].items(), key=lambda kv: -kv[1])) or '-'


def row(lbl, sf, s, fam):
    b = s.get('brake') or {}
    br = (f"{b.get('standing', 0)}/{b.get('n_walks_completed', 0)} standing, {b.get('hold_ok', 0)} hold ok, {b.get('strict', 0)} strict"
          if fam == 'v19' else '-')
    early = '; '.join(f"{x['stop']} @ {x['t']} s ({x['dist_m']} m)" for x in s['early_failures'][:4]) or '-'
    return (f"| {lbl} | {sf} | {s['completed']}/{s['n']} | {s['failures']}/{s['n']} ({pct(s['failure_ci95'])}) | {s['sim_falls']} | {reasons(s)} | {early} | "
            f"{f(s['dist_m_med_all'], 3)} | {f(100 * s['lat_end_m_signed_mean'] if s['lat_end_m_signed_mean'] is not None else None)} | "
            f"{f(100 * s['lat_end_abs_med'] if s['lat_end_abs_med'] is not None else None)} | {f(100 * s['cycle_lat_abs_mean'] if s['cycle_lat_abs_mean'] is not None else None)} | "
            f"{f(s['head_1p5_signed_mean'])} / {f(s['head_3_signed_mean'])} | {f(s['pitch_raw_median'])} / {f(s['pitch_raw_max_med'])} | "
            f"{f(s['pitch_adj_median'])} / {f(s['pitch_adj_max_med'])} | {f(s['above_s_mean']['raw_13'], 2)} / {f(s['above_s_mean']['adj_13'], 2)} | "
            f"{f(s['above_s_mean']['adj_14'], 2)} / {f(s['above_s_mean']['adj_15'], 2)} | {br} |")


HEAD = ('| model | surface | unassisted completions (10 s walk) | failures (95 % CI) | of which sim falls / broken | stops by reason | earliest failures (reason @ time, '
        'distance) | forward distance at 10 s, median of ALL walks incl. early failures (m) | signed lateral at 10 s, mean (cm, + = left) | |lateral| at 10 s, '
        'median (cm) | mean |cross-track| at gait-cycle ends (cm) | heading at 1.5 s / 3 s, mean (deg, + = left) | forward pitch raw: median / peak (deg) | '
        'offset-adjusted (+3.2) pitch: median / peak (deg) | time > 13 deg raw / adjusted (s) | adjusted time > 14 / > 15 deg (s) | braking after the walk (v19) |')
SEP = '|' + '---|' * 17


def tenfold(par, kid):
    kp, n_p = par['failures'], par['n']
    kc, n_c = kid['failures'], kid['n']
    rp, rc = kp / n_p, kc / n_c
    ci_c = E.wilson(kc, n_c)
    ci_p = E.wilson(kp, n_p)
    if kp < 10:
        verdict = 'tenfold reduction unverified (the parent has too few failures on these seeds to establish a tenfold reduction)'
    elif ci_c[1] <= rp / 10:
        verdict = 'tenfold reduction supported (child upper 95 % bound <= parent rate / 10)'
    else:
        verdict = 'tenfold reduction NOT shown'
    return (f"parent {kp}/{n_p} ({100 * rp:.1f} %, 95 % CI {pct(ci_p)}) vs child {kc}/{n_c} ({100 * rc:.1f} %, 95 % CI {pct(ci_c)}): {verdict}")


def build(st):
    sel = st['phases']['P3_select']['out']
    L = ['# Overnight walking campaign 2026-12-08 (SIMULATION ONLY)', '',
         'Parents, lineage and hashes: `experiments/overnight_20261208/parents.json`; evaluation code `evalc.py`; orchestration `campaign.py`.', '']
    rec = {}
    for fam in ('v13', 'v19'):
        p = RES / f'final_{fam}_summary.json'
        if not p.exists():
            continue
        S = json.loads(p.read_text())
        kids = [k for k, v in sel.items() if v['family'] == fam]
        par = PAR[fam]
        L += [f"## {'V13 Straight -> v13.2_strait_improved' if fam == 'v13' else 'V19 w6000k -> v19.2_straiter'}: FINAL held-out seeds, nominal", '', HEAD, SEP]
        for lbl in [par] + kids:
            for sf in ('parquet', 'mat', 'all'):
                k = f'{lbl}|nominal|{sf}'
                if k in S:
                    L.append(row(lbl, sf, S[k], fam))
        L += ['', '### Stress (FINAL seeds, all surfaces; reported separately)', '', '| model | condition | completions | failures (95 % CI) | stops by reason | '
              'distance median (m) | signed lateral mean (cm) | |lateral| median (cm) | pitch raw peak (deg) |', '|' + '---|' * 9]
        for lbl in [par] + kids:
            for c in E.STRESS:
                if c == 'nominal':
                    continue
                k = f'{lbl}|{c}|all'
                if k in S:
                    s = S[k]
                    L.append(f"| {lbl} | {c} | {s['completed']}/{s['n']} | {s['failures']}/{s['n']} ({pct(s['failure_ci95'])}) | {reasons(s)} | {f(s['dist_m_med_all'], 3)} | "
                             f"{f(100 * s['lat_end_m_signed_mean'] if s['lat_end_m_signed_mean'] is not None else None)} | "
                             f"{f(100 * s['lat_end_abs_med'] if s['lat_end_abs_med'] is not None else None)} | {f(s['pitch_raw_max_med'])} |")
        L += ['', '### Fall / failure rate vs own parent (FINAL, nominal, both surfaces)', '']
        for kname in kids:
            pa, ki = S[f'{par}|nominal|all'], S[f'{kname}|nominal|all']
            L.append(f'- **{kname}**: ' + tenfold(pa, ki))
            pas = sum(S[f'{par}|{c}|all']['failures'] for c in E.STRESS if f'{par}|{c}|all' in S)
            kis = sum(S[f'{kname}|{c}|all']['failures'] for c in E.STRESS if f'{kname}|{c}|all' in S)
            nn = sum(S[f'{par}|{c}|all']['n'] for c in E.STRESS if f'{par}|{c}|all' in S)
            L.append(f'  - nominal + stress pooled: parent {pas}/{nn}, child {kis}/{nn}')
            # keep-parent rules
            prog = (ki['dist_m_med_all'] or 0) >= 0.9 * (pa['dist_m_med_all'] or 0)
            early = (ki['failures'] <= pa['failures'])
            ok = prog and early
            why = []
            if not prog:
                why.append(f"forward distance {f(ki['dist_m_med_all'], 3)} m < 90 % of the parent's {f(pa['dist_m_med_all'], 3)} m")
            if ki['failures'] > pa['failures']:
                why.append('more failures than the parent')
            if fam == 'v19':
                xs = {sf: (S[f'{kname}|nominal|{sf}']['cycle_lat_abs_mean'], S[f'{par}|nominal|{sf}']['cycle_lat_abs_mean']) for sf in ('parquet', 'mat')}
                both = all(c is not None and p is not None and c < p for c, p in xs.values())
                b, pb = ki['brake'], pa['brake']
                brake_ok = b['hold_ok'] >= pb['hold_ok'] - max(2, int(0.02 * pb['n_walks_completed']))
                ok = ok and both and brake_ok
                L.append(f"  - cross-track at cycle ends (cm, child / parent): " + ', '.join(f"{sf} {f(100 * c if c is not None else None)} / {f(100 * p if p is not None else None)}" for sf, (c, p) in xs.items())
                         + f"; reduced on both surfaces: {'yes' if both else 'NO'}; braking hold ok {b['hold_ok']}/{b['n_walks_completed']} vs parent {pb['hold_ok']}/{pb['n_walks_completed']}")
                if not both:
                    why.append('cross-track not reduced on both surfaces')
                if not brake_ok:
                    why.append('braking / standing worse than the parent')
            rec[kname] = {'earned_floor_test': ok, 'why_not': why}
            L.append(f"  - **earned a floor test: {'YES' if ok else 'NO'}**" + (f" ({'; '.join(why)})" if why else ''))
        L.append('')
    L += ['## Best checkpoints (DEV-selected; FINAL seeds never used for selection)', '']
    for k, v in sel.items():
        L.append(f"- **{k}**: best `{v['best_path']}` (from `{v['from']}`)")
        for n, h in v['best_sha256'].items():
            L.append(f'  - `{n}` sha256 `{h}`')
        L.append(f"  - latest resumable checkpoint: `{v['latest_resumable']}` (+ `_vecnormalize.pkl`); final `{(v.get('final') or {}).get('stem')}`")
    (HERE / 'REPORT_OVERNIGHT.md').write_text('\n'.join(L) + '\n')
    (HERE / 'results' / 'recommendation_inputs.json').write_text(E.dumps(rec))
    return {'report': str(HERE / 'REPORT_OVERNIGHT.md'), 'earned': rec}
