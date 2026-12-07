#!/usr/bin/env python3
"""Gated best-policy selection (replaces v3_select_goal.py's ranking). SIMULATION ONLY: never trains, never overwrites.

Every policy - the BASELINE included - is evaluated on identical cells and seeds with the gait gate set by the CELL
(blue_bot_rl/v2/selection.py): core_* = Goal V2's 1 m task with the gate OFF (walking must be preserved), stop_* = the
walk-stop-walk sequence and the 1 m goal with the gate ON. A candidate is disqualified by ANY of: missing / NaN metrics
or episodes, more unsafe stops than the baseline, no real locomotion (forward displacement, alternating steps,
clearance), any joint-limit violation. Stopping only counts for episodes that survived. The baseline stays the best
OVERALL policy unless an eligible candidate measurably improves on it -> otherwise the verdict is NO IMPROVEMENT.
The best NEW checkpoint is reported separately (with its failures). Continued training is approved only if at least
one new checkpoint preserves Goal V2 (is eligible).

    .venv/bin/python scripts/v31_select.py runs_v2/walk_v31_pilot                    # after the pilot
    .venv/bin/python scripts/v31_select.py runs_v2/walk_v2_goal3_25m --out results/v31/goal3_selection_v31
    .venv/bin/python scripts/v31_select.py runs_v2/walk_v31_pilot --dry-run          # candidates only, no evaluation
Writes <out>/report.json, report.md, best_overall.json, best_new.json (+ best_overall_policy/ only on IMPROVEMENT).
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import selection as S  # noqa: E402

V2_BEST = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'


def preselect(run, top):
    """Candidates from progress.csv: earliest + final checkpoint always; then the best `top` by quick metrics."""
    path = run / 'progress.csv'
    if not path.exists():
        return sorted(p.stem for p in (run / 'checkpoints').glob('checkpoint_*k.zip'))
    rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r['new_steps']))
    f = lambda r, k, d=float('nan'): float(r[k]) if r.get(k) not in (None, '') else d
    if rows and 'protected_pass' in rows[0]:                       # Goal V3.1 progress.csv
        key = lambda r: (r['protected_pass'] != 'True', -f(r, 'protected_score', -1e9))
    else:                                                          # Goal V3 progress.csv (legacy quick metrics)
        def key(r):
            fails = sum([not f(r, 'g1m_forward_m') >= 0.5, not f(r, 'g1m_alt_per_s') >= 2.0, not f(r, 'g1m_clear_mm') >= 8.0,
                         not f(r, 'g1m_lim_ticks', 1) == 0])
            unsafe = sum(f(r, k, 1.0) for k in r if k.endswith('_unsafe') and not k.startswith('v2_'))
            return (fails, -f(r, 'goal_randomized_1.0_success', 0.0), unsafe)
    ranked = [r['checkpoint'] for r in sorted(rows, key=key)]
    cands = []
    for c in [rows[0]['checkpoint']] + ranked[:top] + [rows[-1]['checkpoint']]:
        if c not in cands:
            cands.append(c)
    return cands


def fmt(v, w=6, p=2):
    return f'{v:{w}.{p}f}' if isinstance(v, float) and math.isfinite(v) else f'{"nan":>{w}s}'


def table(results, rep):
    lines = ['| policy | cell | n | unsafe | success | forward m | alt/s | clear mm | lim eps | survived | good stops | '
             'stop drift cm (survivors) | vel RMSE mm/s |', '|' + '---|' * 13]
    for name, cells in results.items():
        for c, r in cells.items():
            lines.append(f'| {name} | {c} | {r["n"]}/{r["n_expected"]} | {fmt(r["unsafe"])} | {fmt(r["success"])} | {fmt(r["forward_m"])} | '
                         f'{fmt(r["alt_per_s"])} | {fmt(r["clear_mm"], 5, 1)} | {fmt(r["lim_episodes"])} | {fmt(r["survived"])} | '
                         f'{fmt(r["stop_ok"])} | {fmt(100 * r["stop_drift_survivors_m"], 5, 1)} | {fmt(1000 * r["vel_rmse_moving"], 5, 1)} |')
    lines += ['', '| policy | eligible | score | failures | improvements |', '|---|---|---|---|---|']
    for name, p in rep['policies'].items():
        lines.append(f'| {name} | {"yes" if p["eligible"] else "NO"} | {p["score"]:.2f} | {"; ".join(p["failures"]) or "-"} | '
                     f'{"; ".join(p["improvements"]) or "-"} |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=str(V2_BEST))
    ap.add_argument('--candidates', nargs='*', help='checkpoint names (default: preselected from progress.csv)')
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--quick', action='store_true', help='small seed set (protected-gate size) instead of the full one')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--out', help='output directory (default <run>/selection_v31; never overwritten)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    run, base = Path(a.run), Path(a.baseline)
    cands = a.candidates or preselect(run, a.top)
    ck = run / 'checkpoints'
    pols = {'baseline': (str(base / 'final_model.zip'), str(base / 'vecnormalize.pkl'))}
    pols.update({c: (str(ck / f'{c}.zip'), str(ck / f'{c}_vecnormalize.pkl')) for c in cands})
    missing = [p for v in pols.values() for p in v if not Path(p).exists()]
    seeds = S.QUICK_SEEDS if a.quick else S.FULL_SEEDS
    n_ep = len(pols) * sum(len(v) for v in seeds.values())
    print(f'candidates {cands} + baseline {base}; {n_ep} episodes on identical cells {list(seeds)}')
    if missing or a.dry_run:
        print('missing files: ' + (', '.join(missing) or 'none'))
        sys.exit(1 if missing else 0)
    out = Path(a.out) if a.out else run / 'selection_v31'
    if out.exists():
        out = out.with_name(out.name + time.strftime('_%Y%m%d_%H%M%S'))
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal3 import make_goal3
    cfg = V2Config.load(base)                          # evaluation environment: Goal V3 env + V3 hardware model, the SAME for
    make_goal3(cfg)                                    # every policy (independent of the run being judged)
    cfg_d = cfg.to_dict()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        results = S.evaluate(pool, pols, cfg_d, seeds)
    tol = S.QUICK_TOL if a.quick else S.FULL_TOL
    rep = S.select(results, 'baseline', tol)
    out.mkdir(parents=True)
    report = {'run': str(run), 'baseline': str(base), 'candidates': cands, 'seeds': seeds, 'tolerances': tol,
              'improvement_thresholds': S.IMPROVE, 'results': results, **rep}
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    (out / 'report.md').write_text(f'# Gated selection: {run.name}\n\nVerdict: **{rep["verdict"]}**\n\n'
                                   f'Best overall: **{rep["best_overall"]}**; best new checkpoint: {rep["best_new"]} '
                                   f'({"eligible" if rep["best_new_eligible"] else "NOT eligible"})\n\n' + table(results, rep) + '\n')
    best_path = str(base) if rep['best_overall'] == 'baseline' else str(ck / f'{rep["best_overall"]}.zip')
    (out / 'best_overall.json').write_text(json.dumps({'verdict': rep['verdict'], 'best_overall': rep['best_overall'],
                                                       'path': best_path}, indent=1) + '\n')
    bn = rep['best_new']
    (out / 'best_new.json').write_text(json.dumps({'best_new': bn, 'path': str(ck / f'{bn}.zip') if bn else None,
                                                   'eligible': rep['best_new_eligible'],
                                                   'failures': rep['policies'][bn]['failures'] if bn else None,
                                                   'note': 'best NEW checkpoint only - NOT the best overall policy unless '
                                                           'best_overall.json says so'}, indent=1) + '\n')
    if rep['verdict'] == 'IMPROVEMENT':
        w = rep['best_overall']
        dst = out / 'best_overall_policy'
        dst.mkdir()
        shutil.copy(ck / f'{w}.zip', dst / 'final_model.zip')
        shutil.copy(ck / f'{w}_vecnormalize.pkl', dst / 'vecnormalize.pkl')
        for x, y in (('_config.json', 'config_v2.json'), ('_curriculum.json', 'curriculum.json')):
            if (ck / f'{w}{x}').exists():
                shutil.copy(ck / f'{w}{x}', dst / y)
        (dst / 'selection.json').write_text(json.dumps({'winner': w, 'report': str(out / 'report.json')}, indent=1) + '\n')
    print(table(results, rep))
    print(f'\nVERDICT: {rep["verdict"]}')
    print(f'BEST OVERALL: {rep["best_overall"]}' + (' (the baseline - no new checkpoint is better)' if rep['best_overall'] == 'baseline' else ''))
    if bn:
        print(f'BEST NEW CHECKPOINT: {bn} - ' + ('preserves Goal V2' if rep['best_new_eligible'] else
                                                 'NOT eligible: ' + '; '.join(rep['policies'][bn]['failures'])))
    if rep['baseline_self_check']:
        print('WARNING baseline fails the absolute floors: ' + '; '.join(rep['baseline_self_check']))
    print('CONTINUED TRAINING: ' + (f'may be considered - {", ".join(rep["preserving_candidates"])} preserve(s) Goal V2'
                                    if rep['continue_training_approved'] else 'NOT approved - no new checkpoint preserves Goal V2'))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
