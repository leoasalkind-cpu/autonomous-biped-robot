#!/usr/bin/env python3
"""Goal V3 best-checkpoint selection (runs independently of training; never trains; never overwrites).

1. rank all checkpoints in <run>/progress.csv by goal3_eval.selection_key (safety over ALL cells first, then 1 m goal
   success, then straight-line stability + stopping accuracy + velocity tracking + gait quality, with a hard penalty
   when walking quality collapses);
2. evaluate the top candidates + the final checkpoint + the baseline (Goal V2 by default) on a LARGER INDEPENDENT
   held-out set: --goal-rand randomized + --goal-back backward-fall goal trials per target (0.25 / 0.5 / 1.0 m) and
   --vel velocity-sequence trials per physics case; seeds disjoint from the quick evaluations (996000..);
3. copy the winner to <run>/best_goal_policy/ (or best_goal_policy_<checkpoint> if that exists) with selection.json,
   and write selection_report.json + progress_table.md. All checkpoints and final_model.zip stay untouched.

    .venv/bin/python scripts/v3_select_goal.py runs_v2/walk_v2_goal3_25m --baseline runs_v2/walk_v2_goal2_5m/best_goal_policy
    .venv/bin/python scripts/v3_select_goal.py runs_v2/walk_v2_goal3_25m --dry-run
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

from blue_bot_rl.v2 import goal3_eval  # noqa: E402

CELLS = [f'goal_{c}_{t}' for c in goal3_eval.CASES for t in goal3_eval.TARGETS] + [f'vel_{c}' for c in goal3_eval.CASES]


def table(rows, win, final, out):
    head = ('| checkpoint | new steps | total | mix | phys | 0.25 m ok/unsafe | 0.5 m | 1.0 m | 1.0 m backfall | vel RMSE mm/s | '
            'stop drift cm | after-stop cm | lat mm/s | alt/s | clear mm |')
    lines = [head, '|' + '---|' * 15]
    for r in rows:
        f = lambda k: float(r.get(k) or 'nan')
        tag = ' **BEST**' if r['checkpoint'] == win else ' (final)' if r['checkpoint'] == final else ''
        cell = lambda k: f"{f(k + '_success'):.2f}/{f(k + '_unsafe'):.2f}"
        lines.append(f"| {r['checkpoint']}{tag} | {int(r['new_steps']):,} | {int(r['total_steps']):,} | {f('mix_c_mean'):.2f} | "
                     f"{f('physics_level_mean'):.2f} | {cell('goal_randomized_0.25')} | {cell('goal_randomized_0.5')} | "
                     f"{cell('goal_randomized_1.0')} | {cell('goal_backfall_1.0')} | {1000 * f('vel_randomized_vel_rmse_moving'):.1f} | "
                     f"{100 * f('vel_randomized_stop_drift_m'):.1f} | {100 * f('vel_randomized_travel_after_stop_m'):.1f} | "
                     f"{f('vel_randomized_lat_rate_mm_s'):.1f} | {f('vel_randomized_moving_alt_per_s'):.2f} | {f('vel_randomized_clear_mm'):.1f} |")
    if rows and any(k.startswith('v2_') for k in rows[0]):
        r = rows[0]
        f = lambda k: float(r.get(k) or 'nan')
        lines.append(f"| Goal V2 baseline (same quick seeds) | | | | | {f('v2_goal_randomized_0.25_success'):.2f}/"
                     f"{f('v2_goal_randomized_0.25_unsafe'):.2f} | {f('v2_goal_randomized_0.5_success'):.2f}/{f('v2_goal_randomized_0.5_unsafe'):.2f} | "
                     f"{f('v2_goal_randomized_1.0_success'):.2f}/{f('v2_goal_randomized_1.0_unsafe'):.2f} | {f('v2_goal_backfall_1.0_success'):.2f}/"
                     f"{f('v2_goal_backfall_1.0_unsafe'):.2f} | {1000 * f('v2_vel_randomized_vel_rmse_moving'):.1f} | "
                     f"{100 * f('v2_vel_randomized_stop_drift_m'):.1f} | {100 * f('v2_vel_randomized_travel_after_stop_m'):.1f} | "
                     f"{f('v2_vel_randomized_lat_rate_mm_s'):.1f} | {f('v2_vel_randomized_moving_alt_per_s'):.2f} | {f('v2_vel_randomized_clear_mm'):.1f} |")
    Path(out).write_text('\n'.join(lines) + '\n')


def main():
    if '--legacy' not in sys.argv:
        sys.exit('v3_select_goal.py is RETIRED: it never let the baseline win (it chose Goal V3 checkpoint_1500k although Goal '
                 'V2 was far better), ranked "rarely unsafe" above walking, and counted falls before a stop as perfect stopping.\n'
                 'Use: .venv/bin/python scripts/v31_select.py <run>   (or pass --legacy to reproduce the old report)')
    sys.argv.remove('--legacy')
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'))
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--goal-rand', type=int, default=24)
    ap.add_argument('--goal-back', type=int, default=12)
    ap.add_argument('--vel', type=int, default=12)
    ap.add_argument('--seed0', type=int, default=997000)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    run, base = Path(a.run), Path(a.baseline)
    rows = sorted(csv.DictReader(open(run / 'progress.csv')), key=lambda r: int(r['new_steps']))
    if not rows:
        sys.exit('no checkpoints in progress.csv')
    ranked = sorted(rows, key=lambda r: tuple(json.loads(r['selection_key'])))
    cands = [r['checkpoint'] for r in ranked[:a.top]]
    final = rows[-1]['checkpoint']
    if final not in cands:
        cands.append(final)
    need = [run / 'checkpoints' / f'{c}{x}' for c in cands for x in ('.zip', '_vecnormalize.pkl', '_curriculum.json', '_config.json')]
    need += [base / 'final_model.zip', base / 'vecnormalize.pkl', base / 'config_v2.json', run / 'config_v2.json']
    missing = [str(p) for p in need if not p.exists()]
    seeds = {'goal_rand': list(range(a.seed0, a.seed0 + a.goal_rand)), 'goal_back': list(range(a.seed0 + 1000, a.seed0 + 1000 + a.goal_back)),
             'vel': list(range(a.seed0 + 2000, a.seed0 + 2000 + a.vel))}
    n_ep = (len(cands) + 1) * (3 * (a.goal_rand + a.goal_back) + 2 * a.vel)
    if a.dry_run:
        print('DRY RUN - nothing evaluated or written')
        for i, r in enumerate(ranked):
            print(f'{i + 1:3d} {r["checkpoint"]:20s} {int(r["new_steps"]):>12,}  {json.loads(r["selection_key"])}'
                  + ('  <- candidate' if r['checkpoint'] in cands else ''))
        print(f'candidates {cands} (final {final} always included) + baseline {base} (gait gate '
              f'{"on" if goal3_eval.policy_uses_gate(base) else "off"}); {n_ep} independent episodes')
        print('missing files: ' + (', '.join(missing) or 'none'))
        sys.exit(1 if missing else 0)
    if missing:
        sys.exit('missing files: ' + ', '.join(missing))
    from blue_bot_rl.v2.config_v2 import V2Config
    cfg_d = V2Config.load(run).to_dict()
    res = {}
    with mp.get_context('spawn').Pool(10) as pool:
        for c in cands:
            res[c] = goal3_eval.evaluate(pool, str(run / 'checkpoints' / f'{c}.zip'), str(run / 'checkpoints' / f'{c}_vecnormalize.pkl'),
                                         cfg_d, seeds['goal_rand'], seeds['goal_back'], seeds['vel'], True)
            print(f'evaluated {c}', flush=True)
        res['baseline'] = goal3_eval.evaluate(pool, str(base / 'final_model.zip'), str(base / 'vecnormalize.pkl'), cfg_d,
                                              seeds['goal_rand'], seeds['goal_back'], seeds['vel'], goal3_eval.policy_uses_gate(base))
    win = min(cands, key=lambda c: goal3_eval.selection_key(res[c]))
    print(f'\nindependent test ({a.goal_rand} randomized + {a.goal_back} backward-fall goal trials per target, {a.vel} velocity '
          f'trials per case); baseline = {base}')
    print(f'{"policy":20s} {"cell":22s} {"ok":>5s} {"unsafe":>6s} {"tilt":>5s} {"head":>5s} {"fin d":>6s} {"|lat|":>6s} {"head°":>5s} '
          f'{"vRMSE":>6s} {"stopdr":>6s} {"after":>6s} {"lat/s":>6s} {"alt/s":>5s} {"clr":>5s} {"slip":>5s} {"limV":>5s}')
    for c in cands + ['baseline']:
        for cell in CELLS:
            v = res[c][cell]
            tag = (' <- BEST' if c == win else ' (final)' if c == final else '') if cell == 'goal_randomized_1.0' else ''
            print(f'{c:20s} {cell:22s} {v["success"]:5.2f} {v["unsafe"]:6.2f} {v["stop_tilt"]:5.2f} {v["stop_heading"]:5.2f} '
                  f'{v["final_distance_m"]:6.3f} {v["abs_lateral_m"]:6.3f} {v["heading_dev_deg"]:5.1f} {1000 * v["vel_rmse_moving"]:6.1f} '
                  f'{100 * v["stop_drift_m"]:6.1f} {100 * v["travel_after_stop_m"]:6.1f} {v["lat_rate_mm_s"]:6.1f} {v["alt_per_s"]:5.2f} '
                  f'{v["clear_mm"]:5.1f} {v["slip_mm_s"]:5.1f} {v["lim_ticks"]:5.1f}{tag}')
    best = run / 'best_goal_policy'
    if best.exists():
        best = run / f'best_goal_policy_{win}'
    best.mkdir()
    row = next(r for r in rows if r['checkpoint'] == win)
    ck = run / 'checkpoints'
    shutil.copy(ck / f'{win}.zip', best / 'final_model.zip')
    shutil.copy(ck / f'{win}_vecnormalize.pkl', best / 'vecnormalize.pkl')
    shutil.copy(ck / f'{win}_curriculum.json', best / 'curriculum.json')
    shutil.copy(ck / f'{win}_config.json', best / 'config_v2.json')
    sel = {'winner': win, 'new_steps': int(row['new_steps']), 'total_steps': int(row['total_steps']), 'source_checkpoint': row['path'],
           'candidates': cands, 'final_checkpoint': final, 'baseline': str(base), 'test_seeds': seeds, 'results': res,
           'selection_keys': {c: goal3_eval.selection_key(res[c]) for c in cands + ['baseline']}}
    (best / 'selection.json').write_text(json.dumps(sel, indent=1) + '\n')
    rep = run / 'selection_report.json'
    (rep if not rep.exists() else run / f'selection_report_{win}.json').write_text(json.dumps(sel, indent=1) + '\n')
    table(rows, win, final, run / 'progress_table.md')
    print(f'\nBEST: {win} (new {int(row["new_steps"]):,}, total {int(row["total_steps"]):,}) -> {best}; final checkpoint kept: {final}')


if __name__ == '__main__':
    main()
