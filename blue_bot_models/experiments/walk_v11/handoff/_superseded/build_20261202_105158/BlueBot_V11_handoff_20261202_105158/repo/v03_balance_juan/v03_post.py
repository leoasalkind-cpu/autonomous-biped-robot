#!/usr/bin/env python3
"""V03 pilot comparison (EVALUATION ONLY, run by the user after the pilots):

    .venv/bin/python v03_balance_juan/v03_post.py runs_v2/v03_att_j500_pilot runs_v2/v03_att_v2_pilot runs_v2/v03_base_j500_pilot

1 per arm: candidates = top 3 non-flagged checkpoints by the V03_QUICK score + the last checkpoint; re-evaluated on
  V03_GATE (n per cell, 13 cells) next to Juan 500K and Goal V2 -> each arm's BEST (highest score among candidates whose
  all-cell unsafe <= Juan 500K on the same seeds; flagged if none)
2 LOCKED V03_FINAL (never used before or during training): each arm's BEST + Goal V2 + Juan zero-shot + Juan 500K
3 the speed-optimisation ADVANCE gate (v03_eval.advance_decision) per arm on the locked set; questions answered:
  architecture (att_j500 vs base_j500), initialisation (att_v2 vs att_j500)
Writes v03_balance_juan/results/pilot_review_<time>/ (REVIEW.md, JSON, plot). Nothing else is written.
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
import v03_eval as VE  # noqa: E402
from v03_train import v03_score  # noqa: E402

KEYS = ['unsafe_all', 'unsafe_stress', 'unsafe_early', 'unsafe_late', 'broke_rate', 'unsafe_stiff_slow', 'unsafe_stiff_only',
        'unsafe_slow_only', 'early_stiff_slow', 'late_stiff_slow', 'su_stop', 'su_fwd_pitch_deg', 'su_back_pitch_deg', 'su_pitch_rate_dps',
        'first_step_success', 'reached_1m', 'time_to_1m_s', 'forward_m', 'avg_speed_mps', 'step_len_mm', 'slip_mm_s', 'edge_frac',
        'unsafe_sequence', 'stand_drift_mm']


def table(S, names):
    lines = ['| metric | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for k in KEYS:
        lines.append(f'| {k} | ' + ' | '.join(f"{S[n].get(k, float('nan')):.3f}" for n in names) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--gate-n', type=int, default=10)
    ap.add_argument('--final-n', type=int, default=30)
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    out = HERE / 'results' / f"pilot_review_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    arms = {}
    for r in a.runs:
        run = Path(r).resolve()
        info = json.loads(sorted(run.glob('run_info_*.json'))[-1].read_text())
        rows = list(csv.DictReader(open(run / 'metrics.csv'))) if (run / 'metrics.csv').exists() else []
        avail = {p.name[:-4] for p in (run / 'checkpoints').glob('checkpoint_*k.zip')}
        good = sorted([x for x in rows if x['bad'] == 'False' and x['checkpoint'] in avail], key=lambda x: -float(x['score']))
        cands = [x['checkpoint'] for x in good[:3]]
        if avail:
            cands.append(max(avail, key=lambda n: int(n.split('_')[1][:-1])))
        arms[info['arm']] = {'run': run, 'arch': info['arch'], 'init': info['init'], 'cands': list(dict.fromkeys(cands)),
                             'done': json.loads((run / 'DONE.json').read_text()) if (run / 'DONE.json').exists() else {}}
    pol = lambda arm, c: ((str(arms[arm]['run'] / 'checkpoints' / c) + '.zip', str(arms[arm]['run'] / 'checkpoints' / c) + '_vecnormalize.pkl'),
                          'juan', arms[arm]['arch'])
    pool = mp.get_context('spawn').Pool(a.workers)
    try:
        pols = {f'{arm}:{c}': pol(arm, c) for arm in arms for c in arms[arm]['cands']}
        pols.update({'juan_500k': VE.BASELINES['juan_500k'], 'goal_v2': VE.BASELINES['goal_v2']})
        SG = VE.summarize(VE.evaluate(pols, VE.seed_set('V03_GATE', a.gate_n), pool))
        best = {}
        for arm in arms:
            names = [f'{arm}:{c}' for c in arms[arm]['cands']]
            ok = [n for n in names if SG[n]['unsafe_all'] <= SG['juan_500k']['unsafe_all']]
            pick = max(ok or names, key=lambda n: v03_score(SG[n]))
            best[arm] = {'name': pick, 'checkpoint': pick.split(':')[1], 'flag': None if ok else 'no candidate with unsafe <= Juan 500K on V03_GATE'}
            print(f"{arm}: best {pick} (score {v03_score(SG[pick]):.2f}){' FLAG' if not ok else ''}", flush=True)
        fpols = {'goal_v2': VE.BASELINES['goal_v2'], 'juan_zero_shot': VE.BASELINES['juan_zero_shot'], 'juan_500k': VE.BASELINES['juan_500k']}
        fpols.update({arm: pol(arm, best[arm]['checkpoint']) for arm in arms})
        RF = VE.evaluate(fpols, VE.seed_set('V03_FINAL', a.final_n), pool)
        SF = VE.summarize(RF)
    finally:
        pool.close(); pool.join()
    adv = {arm: VE.advance_decision(SF[arm], SF['juan_500k'], SF['goal_v2']) for arm in arms}
    names = ['goal_v2', 'juan_zero_shot', 'juan_500k'] + list(arms)
    md = ['# V03 Balance-Aware Juan - pilot review', '',
          '| arm | arch | init | stopped | new steps | best checkpoint | ADVANCE to speed optimisation |', '|---|---|---|---|---|---|---|']
    for arm, v in arms.items():
        p, c = adv[arm]
        md.append(f"| {arm} | {v['arch']} | {v['init']} | {v['done'].get('stopped')} | {v['done'].get('new_steps')} | "
                  f"`{v['run'] / 'checkpoints' / (best[arm]['checkpoint'] + '.zip')}`{' (FLAG)' if best[arm]['flag'] else ''} | "
                  f"{'YES' if p else 'no: ' + ', '.join(k for k, x in c.items() if not x)} |")
    md += ['', f'## Locked final set ({a.final_n} seeds per cell, 13 cells, V03_FINAL)', '', table(SF, names), '',
           '### Unsafe rate per cell', '', '| cell | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in SF['goal_v2']['cells']:
        md.append(f'| {c} | ' + ' | '.join(f"{SF[n]['cells'][c]['unsafe']:.2f}" for n in names) + ' |')
    md += ['', '## Questions', '']
    if 'att_j500' in arms and 'base_j500' in arms:
        d = {k: SF['att_j500'][k] - SF['base_j500'][k] for k in ('unsafe_all', 'unsafe_stiff_slow', 'unsafe_early', 'su_fwd_pitch_deg')}
        md.append(f"* architecture (attitude inputs) - att_j500 minus base_j500: " + ', '.join(f'{k} {v:+.3f}' for k, v in d.items()))
    if 'att_j500' in arms and 'att_v2' in arms:
        d = {k: SF['att_v2'][k] - SF['att_j500'][k] for k in ('unsafe_all', 'unsafe_stiff_slow', 'time_to_1m_s', 'forward_m')}
        md.append(f"* initialisation - att_v2 minus att_j500: " + ', '.join(f'{k} {v:+.3f}' for k, v in d.items()))
    md += ['', 'Simulation only; nothing was deployed. Gate rules: v03_eval.advance_decision.']
    (out / 'REVIEW.md').write_text('\n'.join(md) + '\n')
    (out / 'review.json').write_text(json.dumps({'arms': {k: {**{x: str(y) for x, y in v.items() if x != 'done'}, 'done': v['done']} for k, v in arms.items()},
                                                 'best': best, 'gate_summary': {k: {x: y for x, y in v.items() if x != 'cells'} for k, v in SG.items()},
                                                 'final': SF, 'advance': {k: {'pass': p, 'conditions': c} for k, (p, c) in adv.items()}}, indent=1, default=float))
    (out / 'final_rows.json').write_text(json.dumps(RF, default=float))
    print('\n'.join(md[:8]))
    print('review ->', out)


if __name__ == '__main__':
    main()
