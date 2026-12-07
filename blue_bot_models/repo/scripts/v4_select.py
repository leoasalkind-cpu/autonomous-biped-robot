#!/usr/bin/env python3
"""Independent Goal V4 evaluation vs Goal V2 (SIMULATION ONLY; never trains or overwrites anything).

Candidates (default: the last 3 quick-gate PASS checkpoints + the final checkpoint + BEST.json's checkpoint) and Goal V2
are evaluated on the SAME large cell set (v4_eval.BIG_CELLS: 100 randomized 1 m trials, 24 backfall, 24 each at 0.25 /
0.5 m, 24 randomized + 8 nominal 0.05 m/s trials). Baseline = Goal V2 with stride x1.15 (also reported: Goal V2 at its
original stride). Verdict IMPROVEMENT only for an eligible candidate with >= 2 meaningful gains and no meaningful loss;
otherwise NO IMPROVEMENT and Goal V2 stays the best overall policy. Longer training is approved only if at least one
candidate PRESERVES Goal V2 (eligible).

    .venv/bin/python scripts/v4_select.py runs_v2/walk_v4_human_gait_30m_pilot
    .venv/bin/python scripts/v4_select.py runs_v2/walk_v4_human_gait_30m --candidates checkpoint_12500k checkpoint_30000k
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import v4_eval as E  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'


def f(x, p=2):
    return f'{x:.{p}f}' if isinstance(x, float) and math.isfinite(x) else 'nan'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=str(V2))
    ap.add_argument('--candidates', nargs='*')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--quick', action='store_true', help='quick cells only (smoke test of this script)')
    a = ap.parse_args()
    run = Path(a.run)
    ck = run / 'checkpoints'
    cands = a.candidates
    if not cands:
        rows = list(csv.DictReader(open(run / 'progress.csv'))) if (run / 'progress.csv').exists() else []
        cands = [r['checkpoint'] for r in rows if r['pass'] == 'True'][-3:]
        if rows and rows[-1]['checkpoint'] not in cands:
            cands.append(rows[-1]['checkpoint'])
        if (run / 'BEST.json').exists():
            b = json.loads((run / 'BEST.json').read_text())['name']
            if b not in cands and (ck / f'{b}.zip').exists():
                cands.append(b)
    cfg = json.loads((run / 'config_v2.json').read_text())
    spec = E.policy_spec(cfg)
    cells = E.QUICK_CELLS if a.quick else E.BIG_CELLS
    pols = {'goal_v2_x1.15': (a.baseline, {'stride': 1.15}), 'goal_v2_x1.00': (a.baseline, {})}
    pols.update({c: ((str(ck / f'{c}.zip'), str(ck / f'{c}_vecnormalize.pkl')), spec) for c in cands})
    print(f'evaluating {list(pols)} on {sum(len(v) for v in cells.values())} episodes each (identical seeds / physics)', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = E.evaluate(pool, pols, cells)
    base = res['goal_v2_x1.15']
    rep = {}
    for c in cands:
        rep[c] = E.assess(res[c], base, quick=a.quick) if not a.quick else dict(zip(('eligible', 'failures'), E.eligibility(res[c]['cells'], base['cells'], True)))
    better = [c for c in cands if rep[c].get('improvement')]
    preserving = [c for c in cands if rep[c]['eligible']]
    best = max(better, key=lambda c: rep[c]['score']) if better else 'baseline (Goal V2)'
    best_new = max(cands, key=lambda c: (rep[c]['eligible'], rep[c].get('score', 0))) if cands else None
    out = run / ('selection_v4_quick' if a.quick else 'selection_v4')
    if out.exists():
        out = out.with_name(out.name + time.strftime('_%Y%m%d_%H%M%S'))
    out.mkdir(parents=True)
    report = {'run': str(run), 'baseline': a.baseline, 'cells': cells, 'verdict': 'IMPROVEMENT' if better else 'NO IMPROVEMENT',
              'best_overall': best, 'best_new': best_new, 'continue_training_approved': bool(preserving),
              'preserving_checkpoints': [str(ck / f'{c}.zip') for c in preserving], 'assessment': rep,
              'cells_results': {k: v['cells'] for k, v in res.items()}, 'wall_s': time.time() - t0}
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float) + '\n')
    K = [('goal_randomized_1.0', 'success'), ('goal_randomized_1.0', 'unsafe'), ('goal_backfall_1.0', 'success'), ('goal_randomized_0.5', 'success'),
         ('goal_randomized_0.25', 'success'), ('speed_randomized', 'roll_rms_deg'), ('speed_randomized', 'roll_rate_rms_dps'),
         ('speed_randomized', 'pitch_mean_deg'), ('speed_randomized', 'pitch_back_peak_deg'), ('speed_randomized', 'com_lat_v_rms_mm_s'),
         ('speed_randomized', 'fwd_lat_ratio'), ('speed_randomized', 'swing_lat_exc_mm'), ('speed_randomized', 'step_len_mm'),
         ('speed_randomized', 'stride_mm'), ('speed_randomized', 'alt_per_s'), ('speed_randomized', 'clear_mm'),
         ('speed_randomized', 'slip_per_forward'), ('speed_randomized', 'stance_width_mm'), ('speed_randomized', 'ang_acc_rms_dps2'),
         ('goal_randomized_1.0', 'lim_episodes'), ('speed_randomized', 'ankle_floor_margin_deg')]
    names = list(pols)
    lines = ['| metric | ' + ' | '.join(names) + ' |', '|' + '---|' * (len(names) + 1)]
    for cell, k in K:
        if cell in cells:
            lines.append(f'| {cell} {k} | ' + ' | '.join(f(res[n]['cells'][cell].get(k, float('nan'))) for n in names) + ' |')
    lines += ['', '| candidate | eligible | score +- SE | meaningful gains | meaningful losses | failures |', '|---|---|---|---|---|---|']
    for c in cands:
        r = rep[c]
        lines.append(f'| {c} | {"yes" if r["eligible"] else "NO"} | {f(r.get("score", float("nan")))} +- {f(r.get("score_se", float("nan")))} | '
                     f'{" ".join(r.get("meaningful_gains", [])) or "-"} | {" ".join(r.get("meaningful_losses", [])) or "-"} | {"; ".join(r["failures"][:5]) or "-"} |')
    md = '\n'.join(lines)
    (out / 'report.md').write_text(md + '\n')
    print(md)
    print(f'\nVERDICT: {report["verdict"]}; BEST OVERALL: {best}; best new checkpoint: {best_new}')
    print('LONGER TRAINING: ' + (f'APPROVED from {", ".join(preserving)} (preserve Goal V2)' if preserving else 'NOT approved'))
    print(f'wrote {out / "report.json"}')


if __name__ == '__main__':
    main()
