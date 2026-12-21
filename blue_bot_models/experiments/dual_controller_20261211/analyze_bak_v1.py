#!/usr/bin/env python3
"""Dual-controller study, PHASE 4/6 analysis (SIMULATION ONLY): paired statistics over identical seeds, tables and plots.
Reads results/*.jsonl, writes analysis.json, REPORT_TABLES.md and plots/*.png."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
PLOTS = HERE / 'plots'
CFG = ['A', 'B', 'C', 'D']
RNG = np.random.default_rng(12345)
BOOT = 2000


def load(name):
    f = RES / f'{name}.jsonl'
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def ci_mean(v):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return None, None, None
    b = RNG.choice(v, (BOOT, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(rows_a, rows_b, f, both_completed=False):
    """mean of f(b) - f(a) over seeds present in both (optionally only where both completed) with a bootstrap 95 % CI."""
    a = {r['seed']: r for r in rows_a}
    d = []
    for r in rows_b:
        ra = a.get(r['seed'])
        if ra is None or (both_completed and not (ra['completed'] and r['completed'])):
            continue
        x, y = f(ra), f(r)
        if x is None or y is None:
            continue
        d.append(y - x)
    return ci_mean(d) + (len(d),)


M = {   # metric name: (function, only completed walks?, unit, lower is better?)
    'success %': (lambda r: 100.0 * r['completed'], False, '%', False),
    'tilt stops %': (lambda r: 100.0 * (r['stop'] == 'tilt (Pi rule)'), False, '%', True),
    'safety stops %': (lambda r: 100.0 * (r['stop'] is not None and r['stop'] != 'ended'), False, '%', True),
    'startup stops %': (lambda r: 100.0 * bool(r['startup_stop']), False, '%', True),
    'distance m': (lambda r: r['dist_m'], False, 'm', False),
    'speed cm/s': (lambda r: 100 * r['v_ss'] if r['v_ss'] is not None else None, True, 'cm/s', False),
    'lateral mean cm': (lambda r: r['lat_mean_abs_cm'], True, 'cm', True),
    'lateral max cm': (lambda r: r['lat_max_cm'], True, 'cm', True),
    'heading end |deg|': (lambda r: abs(r['head_end_deg']) if r['head_end_deg'] is not None else None, True, 'deg', True),
    'pitch RMS deg': (lambda r: r['pitch_rms'], True, 'deg', True),
    'pitch max deg': (lambda r: r['pitch_max'], True, 'deg', True),
    'roll RMS deg': (lambda r: r['roll_rms'], True, 'deg', True),
    'roll max deg': (lambda r: r['roll_max'], True, 'deg', True),
    'time >13 deg s': (lambda r: r['above13_s'], False, 's', True),
    'foot lift mm': (lambda r: np.mean([x for x in r['lift_mm'] if x is not None]) if any(x is not None for x in r['lift_mm']) else None, True, 'mm', False),
    'foot slip mm/s': (lambda r: np.mean([x for x in r['slip_mmps'] if x is not None]) if any(x is not None for x in r['slip_mmps']) else None, True, 'mm/s', True),
    'step length mm': (lambda r: np.mean([x for x in r['step_mm'] if x is not None]) if any(x is not None for x in r['step_mm']) else None, True, 'mm', False),
    'step asymmetry %': (lambda r: 100 * r['step_asym'] if r['step_asym'] is not None else None, True, '%', True),
    'joint tracking RMS deg': (lambda r: r['track_rms_deg'], True, 'deg', True),
    'feedback Hz': (lambda r: (r.get('busstats') or {}).get('hz_mean'), False, 'Hz', False),
    'feedback age p50 ms': (lambda r: (r.get('busstats') or {}).get('age_p50_ms'), False, 'ms', True),
    'feedback age p95 ms': (lambda r: (r.get('busstats') or {}).get('age_p95_ms'), False, 'ms', True),
    'write wait p50 ms': (lambda r: (r.get('busstats') or {}).get('write_wait_p50_ms'), False, 'ms', True),
}


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def summarize_core(rows):
    out = {}
    g = group(rows, ('model', 'surface', 'robot', 'bus'))
    for (m, s, rb, b), R in g.items():
        d = {}
        for name, (f, comp, unit, low) in M.items():
            vals = [f(r) for r in R if (r['completed'] or not comp)]
            d[name] = ci_mean(vals)
        d['n'] = len(R)
        out[f'{m}|{s}|{rb}|{b}'] = d
    pairs = {}
    for (m, s, rb), _ in group(rows, ('model', 'surface', 'robot')).items():
        A = g.get((m, s, rb, 'A'), [])
        for b in ('B', 'C', 'D', 'legacy'):
            X = g.get((m, s, rb, b), [])
            if not A or not X:
                continue
            pairs[f'{m}|{s}|{rb}|{b}-A'] = {name: paired(A, X, f, comp) for name, (f, comp, unit, low) in M.items()}
    return out, pairs


def stop_times(rows, T):
    """fraction still walking at each time (failed walks included; a walk that completed counts to its full length)."""
    out = []
    for t in T:
        out.append(100.0 * np.mean([(r['completed'] or (r['stop_t'] or 0) > t) for r in rows]))
    return out


def plots(core, speed, endu, push):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    PLOTS.mkdir(exist_ok=True)
    col = {'A': '#8c8c8c', 'B': '#9ecae1', 'C': '#4292c6', 'D': '#08519c', 'legacy': '#d9d9d9'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#eeeeee'})
    g = group(core, ('model', 'surface', 'robot', 'bus'))
    models = sorted({r['model'] for r in core})
    surfaces = ['parquet', 'rug', 'high']
    for metric, fname in (('success %', 'success'), ('lateral mean cm', 'lateral_mean'), ('pitch RMS deg', 'pitch_rms'),
                          ('joint tracking RMS deg', 'tracking'), ('speed cm/s', 'speed')):
        f, comp, unit, low = M[metric]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
        for ax, s in zip(axes, surfaces):
            x = np.arange(len(models))
            w = 0.2
            for i, b in enumerate(CFG):
                ys, lo, hi = [], [], []
                for m in models:
                    R = g.get((m, s, 'nominal', b), [])
                    mu, l, h = ci_mean([f(r) for r in R if (r['completed'] or not comp)])
                    ys.append(mu if mu is not None else np.nan)
                    lo.append((mu - l) if mu is not None else 0)
                    hi.append((h - mu) if mu is not None else 0)
                ax.bar(x + (i - 1.5) * w, ys, w * 0.9, yerr=[lo, hi], color=col[b], label=f'{b}', capsize=1.5, error_kw={'lw': 0.8})
            ax.set_title(s)
            ax.set_xticks(x)
            ax.set_xticklabels([m.split(' ')[0].replace('_strait_improved', '').replace('_robust', '') for m in models], rotation=35, ha='right', fontsize=8)
        axes[0].set_ylabel(f'{metric}')
        axes[-1].legend(title='bus config', frameon=False, fontsize=8)
        fig.suptitle(f'{metric} by controller configuration (normal robot, 100 paired seeds; bars = 95 % CI)', fontsize=11)
        fig.tight_layout()
        fig.savefig(PLOTS / f'{fname}.png', dpi=130)
        plt.close(fig)
    if speed:
        gs = group(speed + [r for r in core if r['surface'] == 'parquet' and r['robot'] == 'nominal'], ('model', 'bus', 'cmd'))
        ms = sorted({r['model'] for r in speed})
        fig, axes = plt.subplots(1, len(ms), figsize=(5 * len(ms), 4), sharey=True)
        for ax, m in zip(np.atleast_1d(axes), ms):
            for b in ('A', 'C', 'D'):
                cmds = sorted({k[2] for k in gs if k[0] == m and k[1] == b})
                ys = [100 * np.mean([r['completed'] for r in gs[(m, b, c)]]) for c in cmds]
                vs = [np.nanmedian([100 * r['v_ss'] if r['v_ss'] else np.nan for r in gs[(m, b, c)]]) for c in cmds]
                ax.plot(vs, ys, '-o', color=col[b], lw=2, ms=4, label=b)
            ax.set_title(m.split(' ')[0])
            ax.set_xlabel('actual steady speed, cm/s (median)')
        np.atleast_1d(axes)[0].set_ylabel('walks completed %')
        np.atleast_1d(axes)[-1].legend(title='bus config', frameon=False)
        fig.suptitle('Speed sweep (commands 0.025-0.065 m/s): success vs actual speed', fontsize=11)
        fig.tight_layout()
        fig.savefig(PLOTS / 'speed_sweep.png', dpi=130)
        plt.close(fig)
    if endu:
        ge = group(endu, ('model', 'robot', 'bus'))
        T = np.arange(0, 60.5, 1.0)
        ms = sorted({r['model'] for r in endu})
        fig, axes = plt.subplots(2, len(ms), figsize=(5 * len(ms), 7), sharey=True, sharex=True)
        for j, m in enumerate(ms):
            for i, rb in enumerate(('nominal', 'weakR')):
                ax = axes[i, j]
                for b in ('A', 'C'):
                    R = ge.get((m, rb, b), [])
                    if R:
                        ax.plot(T, stop_times(R, T), color=col[b], lw=2, label=b)
                ax.set_title(f"{m.split(' ')[0]} - {'normal' if rb == 'nominal' else 'weak-right'} robot", fontsize=9)
                ax.set_ylim(0, 100)
        for ax in axes[1]:
            ax.set_xlabel('time, s')
        for ax in axes[:, 0]:
            ax.set_ylabel('still walking %')
        axes[0, -1].legend(title='bus config', frameon=False)
        fig.suptitle('60 s endurance walks: fraction still walking (100 paired seeds)', fontsize=11)
        fig.tight_layout()
        fig.savefig(PLOTS / 'endurance.png', dpi=130)
        plt.close(fig)


def main():
    core = load('core')
    legacy = load('legacy')
    weak = load('weakR')
    speed = load('speed')
    endu = load('endurance')
    push = load('push')
    mass = load('mass_ctrl25_center') + load('mass_ctrl50_back_side')
    s_core, p_core = summarize_core(core + legacy + weak)
    out = {'core': s_core, 'pairs': p_core}
    gs = group(speed + [r for r in core if r['surface'] == 'parquet' and r['robot'] == 'nominal'], ('model', 'bus', 'cmd'))
    maxspeed = {}
    for (m, b, c), R in gs.items():
        succ = np.mean([r['completed'] for r in R])
        v = np.nanmedian([100 * r['v_ss'] if r['v_ss'] else np.nan for r in R])
        maxspeed.setdefault(f'{m}|{b}', []).append((c, float(succ), float(v)))
    out['speed'] = {k: sorted(v) for k, v in maxspeed.items()}
    out['max_reliable_speed_cm_s'] = {k: max([vv for c, s, vv in v if s >= 0.8] or [None], key=lambda z: -1 if z is None else z) for k, v in maxspeed.items()}
    ge = group(endu, ('model', 'robot', 'bus'))
    out['endurance'] = {f'{m}|{rb}|{b}': {f'{t}s': float(np.mean([(r['completed'] or (r['stop_t'] or 0) > t) for r in R])) for t in (10, 20, 30, 60)}
                        for (m, rb, b), R in ge.items()}
    gp = group(push, ('model', 'bus'))
    out['push'] = {f'{m}|{b}': {'recovered %': 100 * float(np.mean([bool(r['push_recovered']) for r in R])), 'completed %': 100 * float(np.mean([r['completed'] for r in R])), 'n': len(R)}
                   for (m, b), R in gp.items()}
    gpp = {f'{m}': paired([r for r in push if r['model'] == m and r['bus'] == 'A'], [r for r in push if r['model'] == m and r['bus'] == 'C'],
                          lambda r: 100.0 * bool(r['push_recovered'])) for m in {r['model'] for r in push}}
    out['push_paired_C-A'] = gpp
    base_c = [r for r in core if r['bus'] == 'C' and r['surface'] == 'parquet' and r['robot'] == 'nominal']
    out['mass'] = {}
    for mv in ('ctrl25_center', 'ctrl50_back_side'):
        for m in {r['model'] for r in mass}:
            X = [r for r in mass if r['mass'] == mv and r['model'] == m]
            B = [r for r in base_c if r['model'] == m]
            if X and B:
                out['mass'][f'{m}|{mv}'] = {name: paired(B, X, M[name][0], M[name][1]) for name in ('success %', 'lateral mean cm', 'pitch RMS deg', 'speed cm/s')}
    (HERE / 'analysis.json').write_text(json.dumps(out, indent=1, default=float))
    plots(core, speed, endu, push)
    print('analysis written:', len(core), 'core', len(legacy), 'legacy', len(weak), 'weakR', len(speed), 'speed', len(endu), 'endurance', len(push), 'push', len(mass), 'mass')


if __name__ == '__main__':
    main()
