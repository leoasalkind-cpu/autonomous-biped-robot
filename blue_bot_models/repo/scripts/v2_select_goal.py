#!/usr/bin/env python3
"""Pick the best goal-reaching checkpoint of a run (never assumes the last one wins).

1. rank all checkpoints in <run>/progress.csv by goal_eval.selection_key (falls + floor stops, then 1 m success,
   then lateral drift + heading, steps + clearance, slip + joint limits, stopping near the target);
2. re-evaluate the top 3 + the final checkpoint + the baseline policy on a LARGER INDEPENDENT held-out set
   (24 randomized + 12 backward-fall trials per target 0.25 / 0.5 / 1.0 m; seeds disjoint from the quick evaluations);
3. copy the winner to <run>/best_goal_policy/ (final_model.zip, vecnormalize.pkl, curriculum.json, config_v2.json,
   selection.json with its original checkpoint and step counts). Nothing else is modified.

    .venv/bin/python scripts/v2_select_goal.py runs_v2/walk_v2_goal_5m [--baseline runs_v2/walk_v2_robust_5m]
"""
import argparse
import csv
import json
import multiprocessing as mp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import goal_eval  # noqa: E402


def plot(rows, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    x = [int(r['new_steps']) / 1e6 for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for t, c in (('0.25', '#4c9be8'), ('0.5', '#36b37e'), ('1.0', '#e5484d')):
        ax[0].plot(x, [float(r[f'randomized_{t}_success']) for r in rows], '-o', color=c, ms=3, label=f'{t} m randomized')
    ax[0].plot(x, [float(r['backfall_1.0_success']) for r in rows], '--o', color='#e5484d', ms=3, alpha=0.6, label='1.0 m backward-fall physics')
    ax[0].set(xlabel='new training steps (M)', ylabel='goal reached (share)', ylim=(-0.03, 1.03), title='Goal success per target')
    ax[0].legend(fontsize=8)
    for t, c in (('0.25', '#4c9be8'), ('0.5', '#36b37e'), ('1.0', '#e5484d')):
        ax[1].plot(x, [float(r[f'randomized_{t}_unsafe']) for r in rows], '-o', color=c, ms=3, label=f'{t} m')
    ax[1].plot(x, [float(r['backfall_1.0_unsafe']) for r in rows], '--o', color='#e5484d', ms=3, alpha=0.6, label='1.0 m backward-fall')
    ax[1].set(xlabel='new training steps (M)', ylabel='falls + floor safety stops (share)', ylim=(-0.03, 1.03), title='Unsafe episodes')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    return out


def table(rows, win, final, out):
    """Markdown progress table (always written; the PNG needs matplotlib)."""
    lines = ['| checkpoint | new steps | total steps | level | 0.25 m ok / unsafe | 0.5 m ok / unsafe | 1.0 m ok / unsafe | '
             '1.0 m backfall ok / unsafe | 1 m final d | 1 m abs lat | alt/s | clear mm | slip mm/s |', '|' + '---|' * 13]
    for r in rows:
        f = lambda k: float(r.get(k, 'nan'))
        mark = ' **BEST**' if r['checkpoint'] == win else ' (final)' if r['checkpoint'] == final else ''
        lines.append(f"| {r['checkpoint']}{mark} | {int(r['new_steps']):,} | {int(r['total_steps']):,} | {f('curriculum_level_mean'):.2f} | "
                     + ' | '.join(f"{f(k + '_success'):.2f} / {f(k + '_unsafe'):.2f}" for k in
                                  ('randomized_0.25', 'randomized_0.5', 'randomized_1.0', 'backfall_1.0'))
                     + f" | {f('rand1m_final_distance_m'):.3f} | {f('rand1m_abs_lateral_m'):.3f} | {f('rand1m_alt_per_s'):.2f} | "
                       f"{f('rand1m_clear_mm'):.1f} | {f('rand1m_slip_mm_s'):.1f} |")
    Path(out).write_text('\n'.join(lines) + '\n')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=str(ROOT / 'runs_v2' / 'walk_v2_robust_5m'))
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--rand', type=int, default=24)
    ap.add_argument('--back', type=int, default=12)
    ap.add_argument('--seed0', type=int, default=997000)
    ap.add_argument('--dry-run', action='store_true', help='rank, check files and print the plan; evaluate and write nothing')
    args = ap.parse_args()
    run = Path(args.run)
    rows = list(csv.DictReader(open(run / 'progress.csv')))
    if not rows:
        sys.exit('no checkpoints in progress.csv')
    rows.sort(key=lambda r: int(r['new_steps']))
    ranked = sorted(rows, key=lambda r: tuple(json.loads(r['selection_key'])))
    cands = [r['checkpoint'] for r in ranked[:args.top]]
    final = rows[-1]['checkpoint']
    if final not in cands:
        cands.append(final)
    from blue_bot_rl.v2.config_v2 import V2Config
    cfg_d = V2Config.load(run).to_dict()
    base = Path(args.baseline)
    need = [run / 'checkpoints' / f'{c}{x}' for c in cands for x in ('.zip', '_vecnormalize.pkl', '_curriculum.json')]
    need += [base / 'final_model.zip', base / 'vecnormalize.pkl', run / 'config_v2.json']
    missing = [str(p) for p in need if not p.exists()]
    if args.dry_run:
        print('DRY RUN - nothing evaluated or written')
        print(f'{"rank":>4s} {"checkpoint":18s} {"new steps":>10s}  quick-eval key (unsafe bucket, -1 m success bucket, quality)')
        for i, r in enumerate(ranked):
            print(f'{i + 1:4d} {r["checkpoint"]:18s} {int(r["new_steps"]):10,}  {json.loads(r["selection_key"])}'
                  + ('  <- candidate' if r['checkpoint'] in cands else ''))
        n_ep = (len(cands) + 1) * len(goal_eval.TARGETS) * (args.rand + args.back)
        print(f'candidates: {cands} (final checkpoint {final} always included) + baseline {base}')
        print(f'independent test: {args.rand} randomized + {args.back} backward-fall trials per target x 3 targets x '
              f'{len(cands) + 1} policies = {n_ep} episodes; seeds {args.seed0}.. (quick evals used 996000..)')
        print(f'goal env version {cfg_d["robust"]["goal"].get("version")}; output -> {run / "best_goal_policy"}'
              + (' (exists: a new best_goal_policy_<checkpoint> dir would be used)' if (run / 'best_goal_policy').exists() else ''))
        print('missing files: ' + (', '.join(missing) if missing else 'none'))
        sys.exit(1 if missing else 0)
    if missing:
        sys.exit('missing files: ' + ', '.join(missing))
    seeds_r = list(range(args.seed0, args.seed0 + args.rand))
    seeds_b = list(range(args.seed0 + 1000, args.seed0 + 1000 + args.back))
    res = {}
    with mp.get_context('spawn').Pool(10) as pool:
        for c in cands:
            res[c] = goal_eval.evaluate(pool, str(run / 'checkpoints' / f'{c}.zip'), str(run / 'checkpoints' / f'{c}_vecnormalize.pkl'),
                                        cfg_d, seeds_r, seeds_b)
            print(f'evaluated {c}', flush=True)
        res['baseline'] = goal_eval.evaluate(pool, str(base / 'final_model.zip'), str(base / 'vecnormalize.pkl'), cfg_d, seeds_r, seeds_b)
    win = min(cands, key=lambda c: goal_eval.selection_key(res[c]))
    print(f'\nindependent held-out test: {args.rand} randomized + {args.back} backward-fall trials per target')
    print(f'{"policy":18s} {"case":10s} {"target":>6s} {"success":>7s} {"unsafe":>6s} {"tilt":>5s} {"head":>5s} {"final d":>7s} '
          f'{"|lat|":>6s} {"head°":>6s} {"asym°":>6s} {"alt/s":>5s} {"clr":>5s} {"slip":>5s} {"limV":>5s}')
    for c in cands + ['baseline']:
        for case in goal_eval.CASES:
            for t in goal_eval.TARGETS:
                v = res[c][f'{case}_{t}']
                tag = (' <- BEST' if c == win else ' (final)' if c == final else '') if case == 'randomized' and t == 1.0 else ''
                print(f'{c:18s} {case:10s} {t:6.2f} {v["success"]:7.2f} {v["unsafe"]:6.2f} {v["stop_tilt"]:5.2f} {v["stop_heading"]:5.2f} '
                      f'{v["final_distance_m"]:7.3f} {v["abs_lateral_m"]:6.3f} {v["heading_dev_deg"]:6.1f} {v["lr_asym_deg"]:6.1f} '
                      f'{v["alt_per_s"]:5.2f} {v["clear_mm"]:5.1f} {v["slip_mm_s"]:5.1f} {v["lim_ticks"]:5.1f}{tag}')
    best = run / 'best_goal_policy'
    if best.exists():
        best = run / f'best_goal_policy_{win}'
    best.mkdir()
    row = next(r for r in rows if r['checkpoint'] == win)
    shutil.copy(run / 'checkpoints' / f'{win}.zip', best / 'final_model.zip')
    shutil.copy(run / 'checkpoints' / f'{win}_vecnormalize.pkl', best / 'vecnormalize.pkl')
    shutil.copy(run / 'checkpoints' / f'{win}_curriculum.json', best / 'curriculum.json')
    shutil.copy(run / 'config_v2.json', best / 'config_v2.json')
    sel = {'winner': win, 'new_steps': int(row['new_steps']), 'total_steps': int(row['total_steps']),
           'source_checkpoint': row['path'], 'candidates': cands, 'final_checkpoint': final, 'test_seeds_randomized': seeds_r,
           'test_seeds_backfall': seeds_b, 'results': res}
    (best / 'selection.json').write_text(json.dumps(sel, indent=1) + '\n')
    (run / 'selection_report.json').write_text(json.dumps(sel, indent=1) + '\n')
    table(rows, win, final, run / 'progress_table.md')
    p = plot(rows, run / 'progress.png')
    print(f'\nBEST: {win} (new steps {row["new_steps"]}, total {row["total_steps"]}) -> {best}; final checkpoint kept: {final}'
          + (f'; plot {p}' if p else ''))


if __name__ == '__main__':
    main()
