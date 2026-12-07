#!/usr/bin/env python3
"""Goal SS10M review package (SIMULATION ONLY): selection, LOCKED final evaluation, plots, summary, videos.

    .venv/bin/python ss10m_exp/post_ss10m.py runs_v2/ss10m_juan500k [--final-n 20] [--no-video]

1 candidates: the 5 best non-flagged checkpoints by the VAL_QUICK safety score + every checkpoint that passed a gate
  + the last checkpoint (max 8)
2 re-evaluated on VAL_GATE (n per cell, all 11 cells) -> BEST = highest safety score among candidates whose all-cell
  unsafe <= Juan 500K + 0.03 on the same seeds (if none qualifies the best score is reported and FLAGGED)
3 LOCKED FINAL set (seeds never used before, never used during training): Goal V2, Juan zero-shot, Juan 500K, BEST
4 plots (matplotlib via /opt/anaconda3/bin/python post_plots.py), REVIEW.md, videos (Goal V2 vs Juan 500K vs BEST:
  1 m walk + startup at 0.25x). Everything goes to <run>/review/. Nothing else is written.
"""
import argparse
import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss_eval as E  # noqa: E402

ROOT = HERE.parent
KEYS = ['unsafe_all', 'unsafe_stress', 'unsafe_worst_cell', 'su_stop', 'su_back_stop', 'su_fwd_pitch_deg', 'su_back_pitch_deg',
        'su_pitch_rate_dps', 'first_step_success', 'reached_1m', 'time_to_1m_s', 'forward_m', 'avg_speed_mps', 'step_len_mm',
        'slip_mm_s', 'edge_frac', 'unsafe_sequence', 'stand_drift_mm']


def read_csv(p):
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def pol(run, name):
    stem = run / 'checkpoints' / name
    return ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'juan')


def table(S, names, keys=KEYS):
    lines = ['| metric | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for k in keys:
        lines.append(f'| {k} | ' + ' | '.join(f'{S[n][k]:.3f}' if np.isfinite(S[n][k]) else 'n/a' for n in names) + ' |')
    return '\n'.join(lines)


def cell_table(S, names, key):
    cells = list(S[names[0]]['cells'])
    lines = [f'| cell ({key}) | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in cells:
        lines.append(f'| {c} | ' + ' | '.join(f"{S[n]['cells'][c].get(key, float('nan')):.2f}" for n in names) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--gate-n', type=int, default=8)
    ap.add_argument('--final-n', type=int, default=20)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--video-seconds', type=float, default=30.0)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    rev = run / 'review'
    rev.mkdir(exist_ok=True)
    t0 = time.time()
    state = json.loads((run / 'ss_state.json').read_text()) if (run / 'ss_state.json').exists() else {}
    done = json.loads((run / 'DONE.json').read_text()) if (run / 'DONE.json').exists() else {}
    quick = [r for r in read_csv(run / 'metrics.csv') if r['kind'] == 'quick']
    bad = {g['checkpoint'] for g in state.get('guard', []) if g.get('bad')}
    avail = {p.name[:-4] for p in (run / 'checkpoints').glob('checkpoint_*k.zip')}
    ranked = sorted([r for r in quick if r['checkpoint'] not in bad and r['checkpoint'] in avail], key=lambda r: -float(r['score']))
    cands = [r['checkpoint'] for r in ranked[:5]]
    cands += [g['checkpoint'] for g in state.get('gates', []) if g.get('passed') and g['checkpoint'] in avail]
    last = max(avail, key=lambda n: int(n.split('_')[1][:-1])) if avail else None
    if last:
        cands.append(last)
    cands = list(dict.fromkeys(cands))[:8]
    if not cands:
        raise SystemExit('no checkpoints to evaluate')
    print(f'candidates: {cands}', flush=True)
    pool = mp.get_context('spawn').Pool(a.workers)
    try:
        pols = {c: pol(run, c) for c in cands}
        pols['juan_500k'] = E.BASELINES['juan_500k']
        rg = E.evaluate(pols, E.seed_set('VAL_GATE', a.gate_n), pool=pool)
        SG = E.summarize(rg)
        jb = SG['juan_500k']
        ok = [c for c in cands if SG[c]['unsafe_all'] <= jb['unsafe_all'] + 0.03]
        pick_from = ok or cands
        best = max(pick_from, key=lambda c: E.safety_score(SG[c]))
        flag = None if ok else 'no candidate kept all-cell unsafe within Juan 500K + 0.03 on VAL_GATE: best score reported anyway'
        print(f'BEST: {best} (score {E.safety_score(SG[best]):.3f}){"; FLAG: " + flag if flag else ""}', flush=True)
        final_pols = {**E.BASELINES, 'best_new': pol(run, best)}
        rf = E.evaluate(final_pols, E.seed_set('FINAL', a.final_n), pool=pool)
        SF = E.summarize(rf)
    finally:
        pool.close(); pool.join()
    out = {'run': str(run), 'done': done, 'stopped': state.get('stopped'), 'stages': state.get('stages'), 'candidates': cands,
           'val_gate': {c: {k: v for k, v in SG[c].items() if k != 'cells'} for c in SG},
           'val_gate_scores': {c: E.safety_score(SG[c]) for c in SG}, 'best': best, 'best_path': str(run / 'checkpoints' / (best + '.zip')),
           'flag': flag, 'final': SF, 'final_scores': {n: E.safety_score(SF[n]) for n in SF}, 'final_n_per_cell': a.final_n}
    (rev / 'selection_and_final.json').write_text(json.dumps(out, indent=1, default=float))
    (rev / 'final_rows.json').write_text(json.dumps(rf, default=float))
    names = ['goal_v2', 'juan_zero_shot', 'juan_500k', 'best_new']
    stop = state.get('stopped') or done.get('stopped')
    ns = done.get('new_steps', state.get('new_steps', 0))
    md = [f'# Goal SS10M review - {run.name}', '',
          f"**Training:** {'stopped early: ' + str(stop) if stop else 'budget finished'}; {ns:,} new timesteps; "
          f"stage reached {state.get('stage_now')}; stage starts {[(s['stage'], s['start_new_steps']) for s in state.get('stages', [])]}; "
          f"{done.get('hours', float('nan')):.2f} h.", '',
          f"**Best checkpoint:** `{out['best_path']}`" + (f'  \n**FLAG:** {flag}' if flag else ''), '',
          f'## Locked final evaluation ({a.final_n} seeds per cell, {len(E.CELLS)} cells, seeds never used before)', '',
          table(SF, names), '', '### Unsafe rate per cell', '', cell_table(SF, names, 'unsafe'), '',
          '### Startup forward pitch peak per cell [deg]', '', cell_table(SF, names, 'su_fwd_pitch_deg'), '',
          '### Time to 1 m per cell [s]', '', cell_table(SF, names, 'time_to_1m_s'), '',
          f'## Candidate re-evaluation (VAL_GATE, {a.gate_n} seeds per cell)', '', table(SG, cands + ['juan_500k'],
                                                                                      ['unsafe_all', 'unsafe_stress', 'su_stop', 'su_fwd_pitch_deg', 'reached_1m', 'time_to_1m_s', 'avg_speed_mps']), '',
          'Plots: `review/*.png`. Videos: `review/video/`. Simulation only - nothing was deployed.']
    (rev / 'REVIEW.md').write_text('\n'.join(md) + '\n')
    r = subprocess.run(['/opt/anaconda3/bin/python', str(HERE / 'post_plots.py'), str(run)], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    if not a.no_video:
        r = subprocess.run([sys.executable, str(HERE / 'ss_video.py'), str(run), best, '--seconds', str(a.video_seconds)],
                           capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-1500:], flush=True)
    print(f'review package: {rev} ({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
