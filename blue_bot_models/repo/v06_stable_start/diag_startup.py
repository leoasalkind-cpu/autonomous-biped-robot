#!/usr/bin/env python3
"""V06 startup diagnosis (EVALUATION ONLY - no training, no robot). Seeds: V06_PROBE (5.0M+, never used before).

Parts (each policy x cell x seed on identical physics):
  A  start-condition counterfactuals  (std, robot = settled + phase 0, cmd0, instant, nodelay)
  B  residual gate counterfactual     policy action x 0 until 0.6 s, ramped to x 1 by 1.4 s ('reference-only startup')
  C  perturbation response            +-0.5 rad/s pitch-rate kick at 0.4 s (startup) and at 4.0 s (steady walking)
  D  long check of B                  8 s episodes: does a gated start still walk safely afterwards?

    .venv/bin/python v06_stable_start/diag_startup.py --n 12 --workers 8
Writes v06_stable_start/results/diag_startup.json and diag_startup.md.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402

CELLS = ['nominal', 'm_shell', 'com_fwd15', 'com_fwd22', 'com_back15', 'stiff_slow', 'lean_fwd', 'lean_back', 'backfall']
STARTS = ['std', 'robot', 'robot+cmd0', 'robot+instant', 'robot+nodelay']
POLS = ['goal_v2', 'juan_500k', 'v04a_500k', 'v05a_450k', 'ref_only']
GATE = (0.6, 1.4)


def work(task):
    try:
        os.nice(5)
    except OSError:
        pass
    pol, ref = C.POLICIES[task['pol']]
    env, obs, cfg = C.make(dict(ref=ref, cell=task['cell'], seed=task['seed'], seconds=task['seconds'], start=task['start']))
    rec = C.trace(env, obs, pol, cfg, task['seconds'], zero_action=pol is None, pert=task.get('pert'), gate=task.get('gate'))
    out = dict(task)
    out.update(C.startup_metrics(rec))
    out['stop_any'] = rec['stop'] or ''
    out['stop_t'] = rec.get('stop_t', float('nan'))
    out['phys'] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in env.phys.items()}
    if task.get('keep'):
        step = 1
        out['tr'] = {k: [float(x) for x in rec[k][::step]] for k in ('t', 'pitch', 'roll', 'rate_p', 'load_l', 'load_r', 'com_fwd', 'vx', 'cmd', 'res_sag', 'err_sag')}
        out['tr']['a_sag'] = [float(x) for x in (14.32 * rec['actions'][:, C.SAG]).mean(axis=1)]
        out['tr']['a'] = (14.32 * rec['actions']).round(3).tolist()
    return out


def tasks(n):
    T = []
    sd = C.seeds_for('V06_PROBE', CELLS, n)
    for c in CELLS:
        for s in sd[c]:
            for p in POLS:
                for st in STARTS:
                    T.append(dict(part='A', pol=p, cell=c, seed=s, start=st, seconds=3.0))
                if p != 'ref_only':
                    T.append(dict(part='B', pol=p, cell=c, seed=s, start='robot', seconds=3.0, gate=GATE))
    for c in ('m_shell', 'nominal'):
        for s in sd[c]:
            for p in POLS:
                for t0 in (0.4, 4.0):
                    for sign in (1, -1):
                        T.append(dict(part='C', pol=p, cell=c, seed=s, start='robot', seconds=t0 + 1.2, pert=(t0, 0.5 * sign), keep=True))
    for c in CELLS:
        for s in sd[c][: max(4, n // 2)]:
            for p in ('v05a_450k', 'goal_v2'):
                for g in (None, GATE):
                    T.append(dict(part='D', pol=p, cell=c, seed=s, start='robot', seconds=8.0, gate=g))
    return T


def agg(rows, keys):
    out = {}
    for k in keys:
        m, h = C.ci95([r[k] for r in rows])
        out[k] = (round(m, 3), round(h, 3))
    out['n'] = len(rows)
    return out


KEYS = ['stop2s', 'pitch_max', 'pitch_min', 'pitch_rms', 'roll_absmax', 'roll_rms', 'rate_p_peak', 'rate_r_peak', 'osc_p', 'osc_r',
        'surge_mm_06', 'vx_peak_06', 'back_mm_2s', 'cf_sup_max', 't_first_lift', 'single_frac', 'stance_load_max', 'slip_mm_s',
        'impact_max_bw', 'err_sag_06', 'err_sag_2s', 'init_target_err_deg', 'res_sag_06', 'res_sag_2s', 'res_roll_2s']


def report(rows):
    R = {'A': {}, 'B': {}, 'A_cells': {}, 'B_cells': {}, 'C': {}, 'D': {}}
    A = [r for r in rows if r['part'] == 'A']
    for p in POLS:
        for st in STARTS:
            sel = [r for r in A if r['pol'] == p and r['start'] == st and r['cell'] != 'nominal']
            R['A'][f'{p}|{st}'] = agg(sel, KEYS)
            for c in CELLS:
                R['A_cells'][f'{p}|{st}|{c}'] = agg([r for r in A if r['pol'] == p and r['start'] == st and r['cell'] == c], ['stop2s', 'pitch_max', 'pitch_min', 'surge_mm_06'])
    B = [r for r in rows if r['part'] == 'B']
    for p in POLS[:-1]:
        R['B'][p] = agg([r for r in B if r['pol'] == p and r['cell'] != 'nominal'], KEYS)
        for c in CELLS:
            R['B_cells'][f'{p}|{c}'] = agg([r for r in B if r['pol'] == p and r['cell'] == c], ['stop2s', 'pitch_max', 'pitch_min', 'surge_mm_06'])
    # paired: gated vs ungated (robot start), and policy vs ref_only, on identical seeds
    def pair(a_rows, b_rows, key):
        bm = {(r['cell'], r['seed']): r[key] for r in b_rows}
        d = [r[key] - bm[(r['cell'], r['seed'])] for r in a_rows if (r['cell'], r['seed']) in bm]
        return C.ci95(d)
    R['paired'] = {}
    for p in POLS[:-1]:
        ung = [r for r in A if r['pol'] == p and r['start'] == 'robot' and r['cell'] != 'nominal']
        gat = [r for r in B if r['pol'] == p and r['cell'] != 'nominal']
        ref = [r for r in A if r['pol'] == 'ref_only' and r['start'] == 'robot' and r['cell'] != 'nominal']
        std = [r for r in A if r['pol'] == p and r['start'] == 'std' and r['cell'] != 'nominal']
        for key in ('stop2s', 'pitch_max', 'pitch_min', 'surge_mm_06', 'rate_p_peak', 'roll_absmax'):
            R['paired'][f'{p}|gated-ungated|{key}'] = pair(gat, ung, key)
            R['paired'][f'{p}|policy-ref|{key}'] = pair(ung, ref, key)
            R['paired'][f'{p}|robot-std|{key}'] = pair(ung, std, key)
            for st in ('robot+cmd0', 'robot+instant', 'robot+nodelay'):
                R['paired'][f'{p}|{st}-robot|{key}'] = pair([r for r in A if r['pol'] == p and r['start'] == st and r['cell'] != 'nominal'], ung, key)
    # C: perturbation response
    Cr = [r for r in rows if r['part'] == 'C']
    for p in POLS:
        for t0 in (0.4, 4.0):
            plus = {(r['cell'], r['seed']): r for r in Cr if r['pol'] == p and r['pert'][0] == t0 and r['pert'][1] > 0}
            minus = {(r['cell'], r['seed']): r for r in Cr if r['pol'] == p and r['pert'][0] == t0 and r['pert'][1] < 0}
            dpk, dlate, dact, dact_pre = [], [], [], []
            for key, a in plus.items():
                b = minus.get(key)
                if not b:
                    continue
                ta, tb = np.array(a['tr']['t']), np.array(b['tr']['t'])
                n = min(len(ta), len(tb))
                D = np.array(a['tr']['pitch'][:n]) - np.array(b['tr']['pitch'][:n])
                tt = ta[:n]
                w = (tt > t0) & (tt <= t0 + 0.4)
                late = (tt > t0 + 0.7) & (tt <= t0 + 1.1)
                if w.any():
                    dpk.append(float(np.abs(D[w]).max()))
                if late.any():
                    dlate.append(float(np.abs(D[late]).mean()))
                Aa, Ab = np.array(a['tr']['a'][:n]), np.array(b['tr']['a'][:n])
                ww = (tt > t0) & (tt <= t0 + 0.3)
                pre = (tt > t0 - 0.3) & (tt <= t0)
                if ww.any():
                    dact.append(float(np.abs(Aa[ww][:, C.SAG] - Ab[ww][:, C.SAG]).mean()))
                if pre.any():
                    dact_pre.append(float(np.abs(Aa[pre][:, C.SAG] - Ab[pre][:, C.SAG]).mean()))
            R['C'][f'{p}|t{t0}'] = {'pitch_split_peak_deg': C.ci95(dpk), 'pitch_split_late_deg': C.ci95(dlate),
                                    'residual_cmd_diff_deg': C.ci95(dact), 'pre_kick_diff_deg': C.ci95(dact_pre), 'n': len(dpk)}
    Dr = [r for r in rows if r['part'] == 'D']
    for p in ('v05a_450k', 'goal_v2'):
        for g in ('none', 'gate'):
            sel = [r for r in Dr if r['pol'] == p and ((r.get('gate') is None) == (g == 'none'))]
            R['D'][f'{p}|{g}'] = {'stop_8s': C.ci95([float(bool(r['stop_any'])) for r in sel]),
                                  'stop2s': C.ci95([r['stop2s'] for r in sel]),
                                  'n': len(sel)}
    # example traces (nominal, seed 0 of the probe set) for the figure / evidence
    return R


def md(R, n, secs):
    L = [f'# V06 startup diagnosis (evaluation only)\n\nV06_PROBE seeds, {n} per cell; cells {", ".join(CELLS)} (aggregates exclude `nominal`). '
         f'Runtime {secs / 60:.1f} min. Values: mean (95% half-width). Pitch/roll relative to t = 0; + pitch = nose forward.\n']
    show = ['stop2s', 'pitch_max', 'pitch_min', 'roll_absmax', 'rate_p_peak', 'rate_r_peak', 'osc_p', 'surge_mm_06', 'vx_peak_06',
            'cf_sup_max', 't_first_lift', 'stance_load_max', 'slip_mm_s', 'impact_max_bw', 'err_sag_06', 'init_target_err_deg', 'res_sag_06', 'res_sag_2s']
    L.append('## A. Start conditions\n')
    L.append('| policy / start | ' + ' | '.join(show) + ' |')
    L.append('|' + '---|' * (len(show) + 1))
    for k, v in R['A'].items():
        L.append(f'| {k} | ' + ' | '.join(f'{v[s][0]:.3g} ({v[s][1]:.2g})' for s in show) + ' |')
    L.append('\n## B. Residual gated to 0 until 0.6 s, full by 1.4 s (robot start)\n')
    L.append('| policy | ' + ' | '.join(show) + ' |')
    L.append('|' + '---|' * (len(show) + 1))
    for k, v in R['B'].items():
        L.append(f'| {k} | ' + ' | '.join(f'{v[s][0]:.3g} ({v[s][1]:.2g})' for s in show) + ' |')
    L.append('\n## Per-cell startup stops (2 s) and forward pitch: robot start, ungated vs gated vs reference only\n')
    L.append('| cell | ' + ' | '.join(f'{p} stop / pitch+ / pitch-' for p in POLS) + ' | gated v05a stop / pitch+ / pitch- |')
    L.append('|' + '---|' * (len(POLS) + 2))
    for c in CELLS:
        row = []
        for p in POLS:
            v = R['A_cells'][f'{p}|robot|{c}']
            row.append(f"{v['stop2s'][0]:.2f} / {v['pitch_max'][0]:.1f} / {v['pitch_min'][0]:.1f}")
        g = R['B_cells'][f'v05a_450k|{c}']
        row.append(f"{g['stop2s'][0]:.2f} / {g['pitch_max'][0]:.1f} / {g['pitch_min'][0]:.1f}")
        L.append(f'| {c} | ' + ' | '.join(row) + ' |')
    L.append('\n## Paired differences (identical physics)\n')
    L.append('| comparison | mean (95% half-width) |\n|---|---|')
    for k, (m, h) in R['paired'].items():
        L.append(f'| {k} | {m:+.3f} ({h:.3f}) |')
    L.append('\n## C. Pitch-rate kick +-0.5 rad/s (difference between + and - kick, same seed)\n')
    L.append('| policy / kick time | pitch split, peak in 0.4 s [deg] | pitch split 0.7-1.1 s after [deg] | sagittal residual-command difference [deg] | before the kick [deg] | n |\n|---|---|---|---|---|---|')
    for k, v in R['C'].items():
        L.append(f"| {k} | {v['pitch_split_peak_deg'][0]:.2f} ({v['pitch_split_peak_deg'][1]:.2f}) | {v['pitch_split_late_deg'][0]:.2f} ({v['pitch_split_late_deg'][1]:.2f}) | "
                 f"{v['residual_cmd_diff_deg'][0]:.2f} ({v['residual_cmd_diff_deg'][1]:.2f}) | {v['pre_kick_diff_deg'][0]:.2f} | {v['n']} |")
    L.append('\n## D. 8 s episodes, robot start: ungated vs gated startup\n')
    L.append('| policy / start | unsafe within 8 s | startup stop (2 s) | n |\n|---|---|---|---|')
    for k, v in R['D'].items():
        L.append(f"| {k} | {v['stop_8s'][0]:.3f} ({v['stop_8s'][1]:.3f}) | {v['stop2s'][0]:.3f} ({v['stop2s'][1]:.3f}) | {v['n']} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = tasks(a.n)
    print(f'{len(T)} episodes', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(work, T, chunksize=4)):
            rows.append(r)
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(T)}  {time.time() - t0:.0f}s', flush=True)
    secs = time.time() - t0
    R = report(rows)
    ex = [r for r in rows if r['part'] == 'C' and r['cell'] == 'nominal' and r['pert'][0] == 4.0 and r['pert'][1] > 0]
    ex = sorted(ex, key=lambda r: r['seed'])
    R['example_traces'] = {r['pol']: r['tr'] for r in ex if r['seed'] == ex[0]['seed']}
    slim = [{k: v for k, v in r.items() if k != 'tr'} for r in rows]
    (out / 'diag_startup.json').write_text(json.dumps({'summary': R, 'rows': slim}, default=float))
    (out / 'diag_startup.md').write_text(md(R, a.n, secs))
    print(f'done in {secs / 60:.1f} min -> {out / "diag_startup.md"}')


if __name__ == '__main__':
    main()
