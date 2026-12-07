#!/usr/bin/env python3
"""V9 held-out comparison (EVALUATION ONLY) + matched videos.

    .venv/bin/python experiments/walk_v9/v9/v9_final.py --runs experiments/walk_v9/runs --out experiments/walk_v9/runs/final [--seeds 48]

Each branch's checkpoint was chosen on V9_DEV seeds during training (best.json; checkpoint_0k = V8-C itself). Here every chosen
checkpoint and frozen V8-C run FRESH matched V9_FINAL seeds x {v7_shell, v7_cad} x grips low / medium / normal (every attempted episode
counts). Reported per grip and pooled, with paired 95 % intervals vs V8-C, plus B vs A and C vs B. The return to crouch is reported
separately and is not part of any walking criterion.
Draft recommendation (to be reviewed): the candidate with the largest pooled walk_score9 gain over V8-C whose interval is above 0, whose
walking-stop rate is not higher than V8-C's + 0.03 in any grip, and whose actual travel and planted-foot slide are not worse on low grip.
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
import common9 as C9  # noqa: E402
import v9_eval as VE  # noqa: E402

SHOW = ['walk_score9', 'travel_m', 'clean_A', 'clean_B', 'productive_m', 'slide_rate', 'drag_share', 'loop_frac', 'rev_per_swing', 'fwd_med_mm',
        'first_two', 'head_max_deg', 'lat_max_m', 'stopped', 'ret_success']


def chosen(runs):
    out = {}
    for b in C9.BRANCHES:
        d = runs / f'v9_{b}'
        best = None
        for f in ('best.json', 'DONE.json'):
            if (d / f).exists():
                j = json.loads((d / f).read_text())
                best = j.get('best', j) if f == 'DONE.json' else j
                if best:
                    break
        if best is None:
            out[b] = None
        elif best['checkpoint'] == 'checkpoint_0k':
            out[b] = {'policy': 'V8C', 'checkpoint': 'checkpoint_0k (= V8-C)', 'dev_score': best['score']}
        else:
            out[b] = {'policy': f"V9:{d / 'checkpoints' / best['checkpoint']}.zip", 'checkpoint': best['checkpoint'], 'dev_score': best['score']}
    return out


def fmt(x, k):
    if k in ('travel_m', 'productive_m', 'lat_max_m'):
        return f'{1000 * x:.0f} mm'
    if k in ('slide_rate',):
        return f'{x:.1f} mm/s'
    if k in ('head_max_deg',):
        return f'{x:.1f} deg'
    if k in ('fwd_med_mm',):
        return f'{x:.1f} mm'
    if k in ('clean_A', 'clean_B'):
        return f'{x:.1f}'
    return f'{x:.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(C9.RUNS))
    ap.add_argument('--out', default=None)
    ap.add_argument('--seeds', type=int, default=None)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out or runs / 'final')
    out.mkdir(parents=True, exist_ok=True)
    cfg_p = runs / 'config_used.json'
    cfg = C9.load_config(cfg_p if cfg_p.exists() else None)
    n = a.seeds or cfg['final']['seeds']
    ch = chosen(runs)
    pols = {'V8C': 'V8C'}
    for b, c in ch.items():
        if c:
            pols[f'V9-{b}'] = c['policy']
    print(f"[V9 final {time.strftime('%H:%M:%S')}] chosen on dev seeds: {json.dumps(ch)}", flush=True)
    pool = VE.pool(a.workers)
    uniq = sorted(set(pols.values()))
    rows = []
    for g in VE.GRIPS:
        rows += VE.evaluate(uniq, g, VE.seeds('V9_FINAL', n), pool)
        print(f"[V9 final {time.strftime('%H:%M:%S')}] grip {g} done ({len(rows)} episodes)", flush=True)
    pool.close()
    pool.join()
    # expand rows to names (two branches may share a policy, e.g. both fell back to V8-C)
    named = []
    for name, p in pols.items():
        for r in rows:
            if r['policy'] == p:
                named.append({**r, 'policy': name})
    res = {'chosen': ch, 'n_seeds': n, 'episodes_per_policy': len([r for r in named if r['policy'] == 'V8C']), 'grips': {}, 'pooled': {}, 'paired_vs_V8C': {}, 'pairs': {}}
    for g in VE.GRIPS + ('all',):
        R = [r for r in named if g == 'all' or r['grip'] == g]
        res['grips' if g != 'all' else 'pooled'][g] = {p: VE.summarize(R, p) for p in pols}
        res['paired_vs_V8C'][g] = {p: {k: VE.paired(R, p, 'V8C', k) for k in SHOW} for p in pols if p != 'V8C'}
    for x, y in (('V9-B', 'V9-A'), ('V9-C', 'V9-B'), ('V9-D', 'V9-B'), ('V9-E', 'V9-B')):
        if x in pols and y in pols:
            res['pairs'][f'{x} - {y}'] = {g: {k: VE.paired([r for r in named if g == 'all' or r['grip'] == g], x, y, k) for k in SHOW} for g in ('low', 'all')}
    # draft recommendation
    cands = []
    for p in pols:
        if p == 'V8C':
            continue
        pr = res['paired_vs_V8C']['all'][p]['walk_score9']
        stops_ok = all(res['grips'][g][p]['stopped'] <= res['grips'][g]['V8C']['stopped'] + 0.03 for g in VE.GRIPS)
        low = res['paired_vs_V8C']['low'][p]
        ok = pr['ci'][0] > 0 and stops_ok and low['travel_m']['mean'] >= 0 and low['slide_rate']['mean'] <= 0
        cands.append((ok, pr['mean'], p, {'gain': pr, 'stops_ok': stops_ok, 'low_travel_change_m': low['travel_m']['mean'], 'low_slide_change': low['slide_rate']['mean']}))
    good = sorted([c for c in cands if c[0]], key=lambda c: -c[1])
    res['draft_recommendation'] = {'test_first': good[0][2] if good else None, 'rule': __doc__.split('Draft recommendation (to be reviewed): ')[1].strip(),
                                   'candidates': {c[2]: {'eligible': c[0], **c[3]} for c in cands},
                                   'note': 'simulation only; every improvement needs physical verification on parquet'}
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    with open(out / 'episodes.csv', 'w', newline='') as fh:
        keys = ['policy', 'grip', 'placement', 'seed', 'mu'] + VE.KEYS + ['stop', 'ret_reason']
        w = csv.writer(fh)
        w.writerow(keys)
        for r in named:
            w.writerow([r.get(k, '') for k in keys])
    L = ['# BlueBot Walk V9: held-out comparison (SIMULATION ONLY)', '',
         f"Fresh V9_FINAL seeds: {n} x 2 mass placements per grip, {res['episodes_per_policy']} episodes per policy, every attempted episode counted. "
         'Pi profile: 10 s from rest, 0 -> 0.025 m/s at 0.010 m/s^2 (219 mm commanded), no push. Return to crouch reported separately.', '',
         '## Chosen checkpoints (dev seeds)', '']
    for b, c in ch.items():
        L.append(f"- V9-{b}: {c['checkpoint'] if c else 'not trained'}" + (f" (dev walk_score9 {c['dev_score']:.3f})" if c else ''))
    for g in VE.GRIPS + ('all',):
        S = res['grips'][g] if g != 'all' else res['pooled']['all']
        L += ['', f"## {'Pooled (all grips)' if g == 'all' else 'Grip ' + g}", '', '| metric | ' + ' | '.join(pols) + ' |', '|---' * (len(pols) + 1) + '|']
        for k in SHOW:
            cells = []
            for p in pols:
                s = fmt(S[p][k], k)
                if p != 'V8C':
                    pr = res['paired_vs_V8C'][g][p][k]
                    if np.isfinite(pr['mean']):
                        s += f" ({'+' if pr['mean'] >= 0 else ''}{fmt(pr['mean'], k)} [{fmt(pr['ci'][0], k)}, {fmt(pr['ci'][1], k)}])"
                cells.append(s)
            L.append(f'| {k} | ' + ' | '.join(cells) + ' |')
        L.append('')
        L.append('walking stops: ' + '; '.join(f"{p} {S[p]['stop_reasons']}" for p in pols))
        L.append('return failures: ' + '; '.join(f"{p} {S[p]['ret_reasons']}" for p in pols))
    L += ['', '## Pairs (paired mean, 95 % interval)', '']
    for nm, d in res['pairs'].items():
        for g, dd in d.items():
            L.append(f"- {nm}, {g}: " + ', '.join(f"{k} {fmt(dd[k]['mean'], k)} [{fmt(dd[k]['ci'][0], k)}, {fmt(dd[k]['ci'][1], k)}]"
                                                   for k in ('travel_m', 'slide_rate', 'clean_B', 'loop_frac', 'fwd_med_mm', 'productive_m', 'first_two', 'stopped')))
    dr = res['draft_recommendation']
    L += ['', '## Draft recommendation (rule fixed before training; review before any physical test)', '', f"- rule: {dr['rule']}",
          f"- test first: **{dr['test_first'] or 'none eligible - keep V8-C'}**"]
    for p, c in dr['candidates'].items():
        L.append(f"- {p}: eligible {c['eligible']}, walk_score9 gain {c['gain']['mean']:+.3f} [{c['gain']['ci'][0]:+.3f}, {c['gain']['ci'][1]:+.3f}], stops ok {c['stops_ok']}, "
                 f"low-grip travel {1000 * c['low_travel_change_m']:+.0f} mm, low-grip slide {c['low_slide_change']:+.1f} mm/s")
    (out / 'final.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)
    if a.no_video:
        return
    walkers = ['V8C'] + [f"{b}:{c['policy'][3:]}" for b, c in ch.items() if c and c['policy'] != 'V8C']
    procs = []
    for g in ('low', 'normal'):
        vd = out / f'video_{g}'
        if (vd / 'meta.json').exists():
            continue
        procs.append(subprocess.Popen([sys.executable, str(Path(__file__).parent / 'v9_video.py'), '--walkers', *walkers, '--grip', g, '--out', str(vd)]))
    for p in procs:
        p.wait()
    print(f"[V9 final {time.strftime('%H:%M:%S')}] videos done -> {out}/video_low, {out}/video_normal", flush=True)


if __name__ == '__main__':
    main()
