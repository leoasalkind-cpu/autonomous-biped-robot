#!/usr/bin/env python3
"""Independent evaluation of a gait fine-tuning pilot vs Goal V2. SIMULATION ONLY; never trains or overwrites.

Every checkpoint is evaluated at the TARGET gait (and at the gait level it was trained to) on the full seed set; Goal V2
at its ORIGINAL gait on the same seeds and physics. Eligibility = gait_ft.check_gait (Goal V3.1's mandatory safety /
locomotion / joint-limit / completeness rules with schedule-normalized step rate, plus true stride not shorter than
Goal V2's and no foot sliding). IMPROVEMENT = eligible at the target gait AND a measured gait gain (true stride
>= +10 % or steps/s <= -10 % at >= Goal V2's stride). Otherwise NO IMPROVEMENT and Goal V2 stays the best policy.

    .venv/bin/python scripts/gait_ft_select.py runs_v2/walk_gait_ft_pilot
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import gait_ft as F  # noqa: E402

V2_BEST = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'


def gain(r, b):
    s, bs = r['speed_randomized'], b['speed_randomized']
    out = []
    if s['stride_mm'] >= 1.10 * bs['stride_mm']:
        out.append(f'true stride {s["stride_mm"]:.1f} mm vs {bs["stride_mm"]:.1f} (+{100 * (s["stride_mm"] / bs["stride_mm"] - 1):.0f} %)')
    if s['alt_per_s_raw'] <= 0.90 * bs['alt_per_s_raw'] and s['stride_mm'] >= bs['stride_mm']:
        out.append(f'slower stepping {s["alt_per_s_raw"]:.2f}/s vs {bs["alt_per_s_raw"]:.2f}/s at a stride >= Goal V2\'s')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=str(V2_BEST))
    ap.add_argument('--candidates', nargs='*')
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    run = Path(a.run)
    rows = list(csv.DictReader(open(run / 'progress.csv'))) if (run / 'progress.csv').exists() else []
    cands = a.candidates or [r['checkpoint'] for r in rows]
    g = json.loads((run / 'config_v2.json').read_text())['robust']['gait_ft']
    ck = run / 'checkpoints'
    out = run / 'gait_selection'
    if out.exists():
        out = out.with_name(out.name + time.strftime('_%Y%m%d_%H%M%S'))
    res, rep = {}, {}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        base = F.evaluate(pool, a.baseline, F.gait_spec(0.0, g), F.FULL_SEEDS)
        for c in cands:
            lv = json.loads((ck / f'{c}_curriculum.json').read_text()).get('gait_level', 1.0)
            pol = (str(ck / f'{c}.zip'), str(ck / f'{c}_vecnormalize.pkl'))
            res[c] = {'target': F.evaluate(pool, pol, F.gait_spec(1.0, g), F.FULL_SEEDS),
                      'own_level': F.evaluate(pool, pol, F.gait_spec(lv, g), F.FULL_SEEDS), 'gait_level': lv}
            ct, co = F.check_gait(res[c]['target'], base), F.check_gait(res[c]['own_level'], base)
            rep[c] = {'gait_level': lv, 'eligible_at_target': ct['eligible'], 'failures_at_target': ct['failures'],
                      'eligible_at_own_level': co['eligible'], 'failures_at_own_level': co['failures'],
                      'gait_gain_at_target': gain(res[c]['target'], base) if ct['eligible'] else []}
            print(f'{c}: target gait {"eligible" if ct["eligible"] else "NOT eligible"}; own level {lv:.3f} '
                  f'{"eligible" if co["eligible"] else "NOT eligible"}', flush=True)
    better = [c for c in cands if rep[c]['eligible_at_target'] and rep[c]['gait_gain_at_target']]
    preserving = [c for c in cands if rep[c]['eligible_at_own_level'] or rep[c]['eligible_at_target']]
    verdict = 'IMPROVEMENT' if better else 'NO IMPROVEMENT'
    best = max(better, key=lambda c: res[c]['target']['core_randomized_1.0']['success']) if better else 'baseline'
    rank = sorted(cands, key=lambda c: (not rep[c]['eligible_at_target'], len(rep[c]['failures_at_target'])))
    report = {'run': str(run), 'baseline': a.baseline, 'gait_ft': g, 'seeds': F.FULL_SEEDS, 'verdict': verdict, 'best_overall': best,
              'best_new': rank[0] if rank else None, 'continue_training_approved': bool(preserving),
              'preserving_checkpoints': [str(ck / f'{c}.zip') for c in preserving], 'candidates': rep, 'baseline_results': base, 'results': res}
    out.mkdir(parents=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float) + '\n')
    b = base['speed_randomized']
    print(f'\nGoal V2 (original gait): 1 m success {base["core_randomized_1.0"]["success"]:.2f}, unsafe {base["core_randomized_1.0"]["unsafe"]:.2f}, '
          f'stride {b["stride_mm"]:.1f} mm, steps/s {b["alt_per_s_raw"]:.2f}')
    for c in cands:
        t = res[c]['target']
        print(f'{c} @ target: 1 m success {t["core_randomized_1.0"]["success"]:.2f}, unsafe {t["core_randomized_1.0"]["unsafe"]:.2f}, stride '
              f'{t["speed_randomized"]["stride_mm"]:.1f} mm, steps/s {t["speed_randomized"]["alt_per_s_raw"]:.2f}, slip/fwd '
              f'{t["speed_randomized"]["slip_per_forward"]:.2f}' + ('' if rep[c]['eligible_at_target'] else ' | ' + '; '.join(rep[c]['failures_at_target'])))
    print(f'\nVERDICT: {verdict}; BEST OVERALL: {best}' + (' (Goal V2)' if best == 'baseline' else ''))
    print('CONTINUED TRAINING: ' + (f'may be considered from {", ".join(preserving)}' if preserving else 'NOT approved'))
    print(f'wrote {out / "report.json"}')


if __name__ == '__main__':
    main()
