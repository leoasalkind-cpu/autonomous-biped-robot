#!/usr/bin/env python3
"""V10 held-out comparison (EVALUATION ONLY) with the FROZEN comparison / ranking rule (results/selection_rule_frozen.json) + videos.

    .venv/bin/python experiments/walk_v10/v10/v10_final.py --runs experiments/walk_v10/runs --out experiments/walk_v10/runs/final [--seeds 40]

Each arm's checkpoint was chosen on V10_DEV seeds during training (best.json; checkpoint_0k = V9-D). Here every chosen checkpoint and the
frozen V9-D 2000k and V8-C 8500k run the SAME fresh V10_FINAL episodes (seeds x {v7_shell, v7_cad} x grips vlow / low / normal / high).
Comparisons: V10-A vs V9-D (common reward changes), V10-B vs V10-A (friction), V10-C / D / E vs V10-B (target size); parquet ranking on
the shared low + normal episodes by the frozen gates and order. Walking and the return to crouch are reported separately; every attempted
episode, early stops and exposure time included.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common10 as C10  # noqa: E402
import v10_eval as VE  # noqa: E402

SHOW = ['score10', 'travel_m', 'cmd_m', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'head_end_deg', 'slip_rate', 'drag_share', 'gap_med_mm_L', 'gap_med_mm_R',
        'hip_med_mm_L', 'hip_med_mm_R', 'width_med_mm_L', 'width_med_mm_R', 'through_rate_L', 'through_rate_R', 'bilateral', 'swing_med_mm_L', 'swing_med_mm_R',
        'first_two', 'loop_frac', 'rev_per_swing', 'stopped', 'exposure_s', 'ret_success']
PAIRS = [('V10-A', 'V9D', 'common reward changes'), ('V10-B', 'V10-A', 'friction'), ('V10-C', 'V10-B', 'target 32 vs 16 mm'),
         ('V10-D', 'V10-B', 'target 64 vs 16 mm'), ('V10-E', 'V10-B', 'target 128 vs 16 mm')]


def chosen(runs):
    out = {}
    for a in C10.ARMS:
        d = runs / f'v10_{a}'
        best = None
        if (d / 'best.json').exists():
            best = json.loads((d / 'best.json').read_text())
        elif (d / 'DONE.json').exists():
            best = json.loads((d / 'DONE.json').read_text()).get('best')
        if best is None:
            out[a] = None
        elif best['checkpoint'] == 'checkpoint_0k':
            out[a] = {'policy': 'V9D', 'checkpoint': 'checkpoint_0k (= V9-D)', 'dev_score': best['score']}
        else:
            out[a] = {'policy': f"V10:{d / 'checkpoints' / best['checkpoint']}.zip", 'checkpoint': best['checkpoint'], 'dev_score': best['score']}
    return out


def fmt(x, k):
    if x is None or not np.isfinite(x):
        return 'n/a'
    if k.endswith('_m'):
        return f'{1000 * x:.0f} mm'
    if k.endswith('_mm') or '_mm_' in k:
        return f'{x:.1f} mm'
    if k == 'slip_rate':
        return f'{x:.1f} mm/s'
    if k.endswith('_deg'):
        return f'{x:.1f} deg'
    if k == 'exposure_s':
        return f'{x:.2f} s'
    return f'{x:.3f}'


def rank(named, pols, rule):
    R = [r for r in named if r['grip'] in ('low', 'normal')]
    S = {p: VE.summarize(R, p) for p in pols}
    base = S['V9D']
    out = []
    for p in pols:
        if p in ('V9D', 'V8C') or pols[p] == 'V9D':          # an arm whose dev choice was checkpoint_0k is the parent itself
            continue
        s = S[p]
        g_stop = all(VE.summarize([r for r in R if r['grip'] == g], p)['stopped'] <= VE.summarize([r for r in R if r['grip'] == g], 'V9D')['stopped'] + 0.03 for g in ('low', 'normal'))
        g_prog = s['travel_m'] >= 0.9 * base['travel_m'] and s['travel_m'] >= 0.219
        dxp, dxf = VE.paired(R, p, 'V9D', 'xt_peak_m'), VE.paired(R, p, 'V9D', 'xt_final_abs_m')
        dsl = VE.paired(R, p, 'V9D', 'slip_rate')
        g_drift = dxp['mean'] <= 0 and dxf['mean'] <= 0
        g_slip = dsl['mean'] <= 1.0
        g_bil = min(s['through_rate_L'], s['through_rate_R']) >= 0.8
        gain = VE.paired(R, p, 'V9D', 'score10')
        out.append({'policy': p, 'passes': bool(g_stop and g_prog and g_drift and g_slip and g_bil), 'gates': {'stops': g_stop, 'retained_progress': g_prog,
                    'drift_not_worse': g_drift, 'slip_not_worse': g_slip, 'bilateral_step_through': g_bil}, 'score10_gain_vs_V9D': gain,
                    'xt_peak_change_m': dxp, 'xt_final_change_m': dxf, 'slip_change': dsl, 'travel_m': s['travel_m'], 'travel_V9D_m': base['travel_m'],
                    'weaker_foot_through_rate': min(s['through_rate_L'], s['through_rate_R'])})
    passing = sorted([o for o in out if o['passes']], key=lambda o: (-round(o['score10_gain_vs_V9D']['mean'], 2), o['xt_peak_change_m']['mean']))
    return {'first': passing[0]['policy'] if passing else 'V9D', 'order': [o['policy'] for o in passing] + ['V9D'], 'candidates': out, 'rule': rule['parquet_ranking']}


def pick_videos(named, first):
    R = [r for r in named if r['policy'] == first]
    nor = [r for r in R if r['grip'] == 'normal']
    med = float(np.median([r['score10'] for r in nor]))
    rep = min(nor, key=lambda r: (abs(r['score10'] - med), r['seed'], r['placement']))
    fail = max([r for r in R if r['grip'] in ('low', 'normal')], key=lambda r: (max(r['xt_final_abs_m'] / 0.1, 1.0 - min(r['through_rate_L'], r['through_rate_R'])), -r['seed']))
    sel = lambda r: {'grip': r['grip'], 'seed': int(r['seed']), 'placement': r['placement'], 'score10': r['score10'], 'xt_final_abs_m': r['xt_final_abs_m'],
                     'weaker_through': min(r['through_rate_L'], r['through_rate_R'])}
    return {'policy': first, 'representative': sel(rep), 'failure': sel(fail)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(C10.RUNS))
    ap.add_argument('--out', default=None)
    ap.add_argument('--seeds', type=int, default=None)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out or runs / 'final')
    out.mkdir(parents=True, exist_ok=True)
    cfg_p = runs / 'config_used.json'
    cfg = C10.load_config(cfg_p if cfg_p.exists() else None)
    rule = json.loads((C10.RESULTS / 'selection_rule_frozen.json').read_text())
    n = a.seeds or cfg['final']['seeds']
    ch = chosen(runs)
    pols = {'V9D': 'V9D', 'V8C': 'V8C'}
    for arm, c in ch.items():
        if c:
            pols[f'V10-{arm}'] = c['policy']
    print(f"[V10 final {time.strftime('%H:%M:%S')}] chosen on dev seeds: {json.dumps(ch)}", flush=True)
    pool = VE.pool(a.workers)
    uniq = sorted(set(pols.values()))
    rows = []
    for g in VE.GRIPS:
        rows += VE.evaluate(uniq, g, VE.seeds('V10_FINAL', n), pool)
        print(f"[V10 final {time.strftime('%H:%M:%S')}] grip {g} done ({len(rows)} episodes)", flush=True)
    pool.close()
    pool.join()
    named = [{**r, 'policy': name} for name, p in pols.items() for r in rows if r['policy'] == p]
    res = {'chosen': ch, 'n_seeds': n, 'episodes_per_policy': sum(1 for r in named if r['policy'] == 'V9D'), 'grips': {}, 'pooled_low_normal': {}, 'pairs': {}}
    for g in VE.GRIPS:
        res['grips'][g] = {p: VE.summarize([r for r in named if r['grip'] == g], p) for p in pols}
    LN = [r for r in named if r['grip'] in ('low', 'normal')]
    res['pooled_low_normal'] = {p: VE.summarize(LN, p) for p in pols}
    for x, y, what in PAIRS:
        if x in pols and y in pols:
            res['pairs'][f'{x} - {y}'] = {'what': what, **{g: {k: VE.paired([r for r in named if r['grip'] == g], x, y, k) for k in SHOW} for g in VE.GRIPS},
                                          'low+normal': {k: VE.paired(LN, x, y, k) for k in SHOW}}
    res['ranking'] = rank(named, pols, rule)
    res['video_selection'] = pick_videos(named, res['ranking']['first'])
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    with open(out / 'episodes.csv', 'w', newline='') as fh:
        keys = ['policy', 'grip', 'placement', 'seed', 'mu', 'mu_eff'] + VE.KEYS + ['stop', 'ret_reason']
        w = csv.writer(fh)
        w.writerow(keys)
        for r in named:
            w.writerow([r.get(k, '') for k in keys])
    L = ['# BlueBot Walk V10: held-out comparison (SIMULATION ONLY; physical trials are reviewed separately)', '',
         f"Fresh V10_FINAL seeds: {n} x 2 mass placements per grip; {res['episodes_per_policy']} episodes per policy; every attempted episode counted. "
         'Pi profile: 10 s from rest, 0 -> 0.025 m/s at 0.010 m/s^2 (219 mm commanded), no push. Common scorecard (score10), independent of the training rewards.', '',
         '## Chosen checkpoints (dev seeds, low + normal grip)', '']
    for arm, c in ch.items():
        L.append(f"- V10-{arm}: {c['checkpoint'] if c else 'not trained'}" + (f" (dev score10 {c['dev_score']:.3f})" if c else ''))
    for g in ('low+normal',) + VE.GRIPS:
        S = res['pooled_low_normal'] if g == 'low+normal' else res['grips'][g]
        L += ['', f'## {g}', '', '| metric | ' + ' | '.join(pols) + ' |', '|---' * (len(pols) + 1) + '|']
        for k in SHOW:
            L.append(f'| {k} | ' + ' | '.join(fmt(S[p][k], k) for p in pols) + ' |')
        L.append('| completed / attempted | ' + ' | '.join(f"{S[p]['n_completed']} / {S[p]['n']}" for p in pols) + ' |')
        L.append('| exposure (total s) | ' + ' | '.join(f"{S[p]['exposure_s_total']:.0f}" for p in pols) + ' |')
        L.append('')
        L.append('walking stops: ' + '; '.join(f"{p} {S[p]['stop_reasons']}" for p in pols))
        L.append('return to crouch failures (separate): ' + '; '.join(f"{p} {S[p]['ret_reasons']}" for p in pols))
    L += ['', '## Matched comparisons (paired mean [95 % interval], low + normal grip)', '']
    for nm, d in res['pairs'].items():
        dd = d['low+normal']
        L.append(f"- **{nm}** ({d['what']}): " + ', '.join(f"{k} {fmt(dd[k]['mean'], k)} [{fmt(dd[k]['ci'][0], k)}, {fmt(dd[k]['ci'][1], k)}]"
                                                         for k in ('score10', 'travel_m', 'xt_peak_m', 'xt_final_abs_m', 'slip_rate', 'bilateral', 'gap_med_mm_L', 'gap_med_mm_R',
                                                                   'hip_med_mm_L', 'hip_med_mm_R', 'first_two', 'stopped')))
    rk = res['ranking']
    L += ['', '## Parquet-trial ranking (frozen rule, shared low + normal episodes)', '', f"- rule: {json.dumps(rk['rule'])}", f"- **first: {rk['first']}**; order: {rk['order']}"]
    for c in rk['candidates']:
        L.append(f"- {c['policy']}: passes {c['passes']} {c['gates']}; score10 gain {c['score10_gain_vs_V9D']['mean']:+.3f} "
                 f"[{c['score10_gain_vs_V9D']['ci'][0]:+.3f}, {c['score10_gain_vs_V9D']['ci'][1]:+.3f}]; travel {1000 * c['travel_m']:.0f} mm (V9-D {1000 * c['travel_V9D_m']:.0f}); "
                 f"weaker-foot step-through {c['weaker_foot_through_rate']:.2f}")
    L += ['', f"Videos (fixed selection rule): {json.dumps(res['video_selection'])}", '', 'Simulation only. Parquet and mat friction are unmeasured; physical trials decide.']
    (out / 'final.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:12]), flush=True)
    print(f"[V10 final {time.strftime('%H:%M:%S')}] ranking first: {rk['first']}", flush=True)
    if a.no_video:
        return
    walkers = ['V9D', 'V8C'] + [f"{arm}:{c['policy'][4:]}" for arm, c in ch.items() if c and c['policy'] != 'V9D']
    procs = []
    for tag in ('representative', 'failure'):
        s = res['video_selection'][tag]
        vd = out / f'video_{tag}'
        if (vd / 'meta.json').exists():
            continue
        procs.append(subprocess.Popen([sys.executable, str(Path(__file__).parent / 'v10_video.py'), '--walkers', *walkers, '--grip', s['grip'], '--seed', str(s['seed']),
                                       '--placement', s['placement'], '--tag', tag, '--out', str(vd)]))
    for p in procs:
        p.wait()
    print(f"[V10 final {time.strftime('%H:%M:%S')}] videos done -> {out}/video_representative, {out}/video_failure", flush=True)


if __name__ == '__main__':
    main()
