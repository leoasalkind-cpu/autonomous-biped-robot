#!/usr/bin/env python3
"""Friction study analysis + top-3 video (SIMULATION ONLY). Reads results/friction.jsonl (friction_study.py).
High-friction ranking (user: "which model is able to best walk on high friction"): mean over levels 6-10 and the ramp of
  GOOD WALKS % = no safety stop in 30 s AND >= 1.0 m forward (a model that stands still never counts), then distance; reported with
  completed %, drift, slip, lift and stop reasons. Plot: good walks % vs friction level.
Video: the top 3 side by side on the friction RAMP (level 0 parquet -> level 10 extreme in 11 steps during the 30 s walk), replaying an
evaluated ramp start (where all three complete the ramp, the one with typical (median) drift; else the most total distance).
    friction_report.py [video]"""
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVELS = [f'fric{i}' for i in range(11)]
GOOD_M = 1.0                      # a 'good walk': completed AND at least this far in 30 s (3.3 cm/s; the slowest parquet walker does ~7)


def good(r):
    return bool(r['completed']) and r['dist_m'] >= GOOD_M


def load():
    R, seen = [], set()
    for ln in (HERE / 'results' / 'friction.jsonl').read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = (r['model'], r['surface'], r['seed'])
        if r['walk_s'] == 30.0 and 30100000 <= r['seed'] < 30100032 and k not in seen:     # the study's 32 starts only, once each
            seen.add(k)
            R.append(r)
    return R


def table(R):
    g = defaultdict(list)
    for r in R:
        g[(r['model'], r['surface'])].append(r)
    models = sorted({r['model'] for r in R})
    out = {}
    for m in models:
        d = {}
        for s in LEVELS + ['ramp']:
            X = g.get((m, s), [])
            if not X:
                continue
            comp = [r for r in X if r['completed']]
            d[s] = {'n': len(X), 'good walks %': 100 * sum(good(r) for r in X) / len(X), 'completed %': 100 * len(comp) / len(X), 'dist_m': float(np.mean([r['dist_m'] for r in X])),
                    'drift_cm_per_m': float(np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp])) if comp else None,
                    'slip_mmps': float(np.nanmean([np.nanmean([v for v in r['slip_mmps'] if v is not None]) for r in X if any(v is not None for v in r['slip_mmps'])] or [np.nan])),
                    'lift_mm': float(np.nanmean([np.nanmean([v for v in r['lift_mm'] if v is not None]) for r in X if any(v is not None for v in r['lift_mm'])] or [np.nan])),
                    'above13_s': float(np.mean([r['above13_s'] for r in X])), 'stops': dict(Counter(r['stop'] for r in X if r['stop'])),
                    'ramp_stop_level': [min(10, int((r['stop_t'] or 30) / (30 / 11))) for r in X if not r['completed']] if s == 'ramp' else None}
        hi = [d[s] for s in LEVELS[6:] + ['ramp'] if s in d]
        d['_high'] = {'good walks %': float(np.mean([x['good walks %'] for x in hi])), 'completed %': float(np.mean([x['completed %'] for x in hi])), 'dist_m': float(np.mean([x['dist_m'] for x in hi])),
                      'drift_cm_per_m': float(np.nanmedian([x['drift_cm_per_m'] for x in hi if x['drift_cm_per_m'] is not None] or [np.nan]))}
        out[m] = d
    rank = sorted(out, key=lambda m: (-out[m]['_high']['good walks %'], -out[m]['_high']['dist_m']))
    return out, rank


def plot(out, rank):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (HERE / 'plots').mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(11)
    top_col = ['#08519c', '#e6550d', '#31a354']
    for m in rank[::-1]:
        y = [out[m].get(s, {}).get('good walks %', np.nan) for s in LEVELS]
        if m in rank[:3]:
            i = rank.index(m)
            ax.plot(x, y, '-o', color=top_col[i], lw=2.2, ms=4, label=f'#{i + 1} {m}', zorder=3)
            ax.annotate(m.split(' ')[0], (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', color=top_col[i], fontsize=8, va='center')
        else:
            ax.plot(x, y, '-', color='#c8c8c8', lw=1, zorder=1)
            if y[-1] < 30:                                  # a model that stops walking at extreme friction
                ax.annotate(f"{m.split(' ')[0]} (barely moves)", (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', color='#666666', fontsize=8, va='center')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i}\nmu {0.45 + 0.205 * i:.2f}' for i in range(11)], fontsize=8)
    ax.set_xlabel('friction level (0 = parquet ... 10 = extreme)')
    ax.set_ylabel('good walks % (no stop and >= 1 m in 30 s)')
    ax.set_ylim(0, 100)
    ax.grid(color='#eeeeee')
    ax.spines[['top', 'right']].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: l[i])
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8, loc='lower left', title='top 3 on levels 6-10 + ramp (grey = the other models)')
    ax.set_title('Walking vs floor friction (all 21 models, 32 starts per level, current hardware bus model)', fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / 'plots' / 'friction_levels.png', dpi=130)
    plt.close(fig)


def pick_seed(R, top):
    by = {(r['model'], r['seed']): r for r in R if r['surface'] == 'ramp'}
    seeds = sorted({s for (m, s) in by})
    full = [s for s in seeds if all(by.get((m, s), {}).get('completed') for m in top)]
    if full:                                           # a TYPICAL start: mean drift per metre of the three closest to its median
        dr = {s: np.mean([abs(by[(m, s)]['lat_end_cm']) / max(by[(m, s)]['dist_m'], 0.1) for m in top]) for s in full}
        med = float(np.median(list(dr.values())))
        return min(full, key=lambda s: abs(dr[s] - med))
    return max(seeds, key=lambda s: sum(by.get((m, s), {}).get('dist_m', 0) for m in top))


def video(rank, seed):
    sys.path.insert(0, str(HERE.parent / 'videos_20261209'))
    sys.path.insert(0, str(HERE))
    import straight_line_videos as S
    import friction_study as FS
    cols = [(f'#{i + 1} {m.split(" ")[0]}', 'ramp 0 -> 10, +1 level every 2.7 s', FS.FM[m][1], 0.0, 'A') for i, m in enumerate(rank[:3])]
    fams = {FS.FM[m][0] for m in rank[:3]}
    names = []
    for fam in sorted(fams):                       # one video per harness family (the V13 / V19 harnesses cannot share a frame)
        cc = [c for c, m in zip(cols, rank[:3]) if FS.FM[m][0] == fam]
        nm = f'friction_ramp_top3_{fam}_{seed}' if len(fams) > 1 else f'friction_ramp_top3_{seed}'
        S.VIDEOS.append({'name': nm, 'title': 'Friction ramp 0 -> 10 in one walk: top 3 on high friction',
                         'family': fam, 'seed': int(seed), 'placement': 'v7_cad', 'surface': 'parquet', 'models': cc, 'walk_s': 30.0,
                         'surf': FS.surf_spec('ramp'), 'ramp': FS.RAMP, 'bus': 'A'})
        names.append(nm)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '6']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)
    return [str(S.OUT / f'{n}.mp4') for n in names]


def main():
    R = load()
    out, rank = table(R)
    (HERE / 'friction_results.json').write_text(json.dumps({'table': out, 'rank': rank}, indent=1, default=float))
    plot(out, rank)
    for i, m in enumerate(rank):
        h = out[m]['_high']
        rp = out[m].get('ramp', {})
        print(f"{i + 1:2d} {m:45s} levels 6-10+ramp good {h['good walks %']:5.1f} % (completed {h['completed %']:5.1f})  dist {h['dist_m']:.2f} m  drift {h['drift_cm_per_m']:.1f} cm/m | "
              f"good: parquet {out[m].get('fric0', {}).get('good walks %', 0):5.1f}  extreme {out[m].get('fric10', {}).get('good walks %', 0):5.1f}  ramp {rp.get('good walks %', 0):5.1f}")
    seed = pick_seed(R, rank[:3])
    by = {(r['model'], r['seed']): r for r in R if r['surface'] == 'ramp'}
    print('ramp video start', seed, {m: (by[(m, seed)]['completed'], by[(m, seed)]['stop'], round(by[(m, seed)]['dist_m'], 3)) for m in rank[:3] if (m, seed) in by})
    if len(sys.argv) > 1 and sys.argv[1] == 'video':
        print(json.dumps(video(rank, seed)))


if __name__ == '__main__':
    main()
