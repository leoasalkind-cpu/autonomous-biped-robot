#!/usr/bin/env python3
"""Friction study analysis + top-3 video (SIMULATION ONLY). Reads results/friction.jsonl (friction_study.py).
High-friction ranking (user: "which model is able to best walk on high friction"): mean over levels 6-10 and the ramp of
  completed % (primary), then distance; reported with drift, slip, lift and stop reasons. Plot: completed % vs friction level.
Video: the top 3 side by side on the friction RAMP (level 0 parquet -> level 10 extreme in 11 steps during the 30 s walk), start 30200022.
    friction_report.py [video]"""
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVELS = [f'fric{i}' for i in range(11)]


def load():
    return [json.loads(l) for l in (HERE / 'results' / 'friction.jsonl').read_text().splitlines() if l.strip()]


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
            d[s] = {'n': len(X), 'completed %': 100 * len(comp) / len(X), 'dist_m': float(np.mean([r['dist_m'] for r in X])),
                    'drift_cm_per_m': float(np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp])) if comp else None,
                    'slip_mmps': float(np.nanmean([np.nanmean([v for v in r['slip_mmps'] if v is not None]) for r in X if any(v is not None for v in r['slip_mmps'])] or [np.nan])),
                    'lift_mm': float(np.nanmean([np.nanmean([v for v in r['lift_mm'] if v is not None]) for r in X if any(v is not None for v in r['lift_mm'])] or [np.nan])),
                    'above13_s': float(np.mean([r['above13_s'] for r in X])), 'stops': dict(Counter(r['stop'] for r in X if r['stop'])),
                    'ramp_stop_level': [min(10, int((r['stop_t'] or 30) / (30 / 11))) for r in X if not r['completed']] if s == 'ramp' else None}
        hi = [d[s] for s in LEVELS[6:] + ['ramp'] if s in d]
        d['_high'] = {'completed %': float(np.mean([x['completed %'] for x in hi])), 'dist_m': float(np.mean([x['dist_m'] for x in hi])),
                      'drift_cm_per_m': float(np.nanmedian([x['drift_cm_per_m'] for x in hi if x['drift_cm_per_m'] is not None] or [np.nan]))}
        out[m] = d
    rank = sorted(out, key=lambda m: (-out[m]['_high']['completed %'], -out[m]['_high']['dist_m']))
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
        y = [out[m].get(s, {}).get('completed %', np.nan) for s in LEVELS]
        if m in rank[:3]:
            i = rank.index(m)
            ax.plot(x, y, '-o', color=top_col[i], lw=2.2, ms=4, label=f'#{i + 1} {m}', zorder=3)
            ax.annotate(m.split(' ')[0], (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', color=top_col[i], fontsize=8, va='center')
        else:
            ax.plot(x, y, '-', color='#c8c8c8', lw=1, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i}\nmu {0.45 + 0.205 * i:.2f}' for i in range(11)], fontsize=8)
    ax.set_xlabel('friction level (0 = parquet ... 10 = extreme)')
    ax.set_ylabel('30 s walks completed %')
    ax.set_ylim(0, 100)
    ax.grid(color='#eeeeee')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower left', title='top 3 on levels 6-10 + ramp (grey = the other models)')
    ax.set_title('Walking vs floor friction (all 21 models, 32 starts per level, current hardware bus model)', fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / 'plots' / 'friction_levels.png', dpi=130)
    plt.close(fig)


def video(rank):
    sys.path.insert(0, str(HERE.parent / 'videos_20261209'))
    sys.path.insert(0, str(HERE))
    import straight_line_videos as S
    import friction_study as FS
    cols = [(f'#{i + 1} {m.split(" ")[0]}', 'friction ramp: level 0 -> 10, a step every 2.7 s', FS.FM[m][1], 0.0, 'A') for i, m in enumerate(rank[:3])]
    fams = {FS.FM[m][0] for m in rank[:3]}
    names = []
    for fam in sorted(fams):                       # one video per harness family (the V13 / V19 harnesses cannot share a frame)
        cc = [c for c, m in zip(cols, rank[:3]) if FS.FM[m][0] == fam]
        nm = f'friction_ramp_top3_{fam}' if len(fams) > 1 else 'friction_ramp_top3'
        S.VIDEOS.append({'name': nm, 'title': 'Friction ramp: parquet (level 0) to extreme (level 10) during one 30 s walk - top models on high friction',
                         'family': fam, 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': cc, 'walk_s': 30.0,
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
        print(f"{i + 1:2d} {m:45s} high-friction completed {h['completed %']:5.1f} %  dist {h['dist_m']:.2f} m  drift {h['drift_cm_per_m']:.1f}  | "
              f"parquet {out[m].get('fric0', {}).get('completed %', 0):5.1f} %  extreme {out[m].get('fric10', {}).get('completed %', 0):5.1f} %  ramp {rp.get('completed %', 0):5.1f} %")
    if len(sys.argv) > 1 and sys.argv[1] == 'video':
        print(json.dumps(video(rank)))


if __name__ == '__main__':
    main()
