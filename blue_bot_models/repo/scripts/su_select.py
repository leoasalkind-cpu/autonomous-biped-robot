#!/usr/bin/env python3
"""Goal SU checkpoint comparison (SIMULATION ONLY, no training). Every checkpoint of the pilot AND Goal V2 run in Goal
V2's own evaluation environment on identical held-out seeds (su_eval.FINAL_CELLS: 8 nominal, 60 randomized, 12 fitted
backward-fall; 16 s, 0.5 m goal). Goal V2 is a candidate too (score 0): it wins unless a checkpoint is an IMPROVEMENT
(su_eval.verdict). Writes <run>/selection_su/report.json. Longer training is approved only on IMPROVEMENT.

    .venv/bin/python scripts/su_select.py runs_v2/walk_su_first_step_pilot
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import su_eval as E  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    run = run if run.is_absolute() else ROOT / run
    cks = sorted((run / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda z: int(z.stem.split('_')[1][:-1]))
    pols = {'goal_v2': str(V2)}
    for z in cks:
        pk = z.with_name(z.stem + '_vecnormalize.pkl')
        if pk.exists() and z.stat().st_size > 0:
            pols[z.stem] = (str(z), str(pk))
    if (run / 'final_model.zip').exists() and (run / 'final_model.zip').stat().st_size > 0 and (run / 'vecnormalize.pkl').exists():
        pols['final'] = (str(run / 'final_model.zip'), str(run / 'vecnormalize.pkl'))
    if len(pols) == 1:
        sys.exit(f'no loadable checkpoint in {run}')
    print(f'evaluating {len(pols)} policies x {sum(len(v) for v in E.FINAL_CELLS.values())} episodes (identical seeds)...', flush=True)
    with mp.get_context('spawn').Pool(10) as pool:
        res = E.evaluate(pool, pols, E.FINAL_CELLS)
    base = res['goal_v2']
    rows = {'goal_v2': {'eligible': True, 'score': 0.0, 'se': 0.0, 'improvement': False, 'failures': [], 'meaningful': [], 'regressions': []}}
    for n in pols:
        if n != 'goal_v2':
            rows[n] = E.verdict(res[n], base)
    summ = {n: {c: E.summary(res[n][c]) for c in res[n]} for n in res}
    best = max((n for n in rows if rows[n]['improvement']), key=lambda n: rows[n]['score'], default='goal_v2')
    rep = {'run': str(run), 'winner': best, 'verdict': 'IMPROVEMENT' if best != 'goal_v2' else 'NO IMPROVEMENT',
           'continue_training_approved': best != 'goal_v2',
           'preserving_checkpoints': [pols[n][0] for n in rows if n != 'goal_v2' and rows[n]['eligible'] and isinstance(pols[n], tuple)],
           'verdicts': rows, 'summary': summ, 'cells': {k: len(v) for k, v in E.FINAL_CELLS.items()}}
    out = run / 'selection_su'
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    keys = ('unsafe', 'su_unsafe', 'reached', 'su_roll_rms_deg', 'su_roll_rate_rms_dps', 'su_lat_com_max_mm', 'su_pitch_dev_max_deg',
            'su_td_stable', 'su_td_ahead_mm', 'su_fwd_mm', 'su_alt_steps', 'su_slip_mm_s', 'alt_per_s', 'clear_mm', 'lim_ticks')
    print(f'\n{"policy":22s} {"elig":>4s} {"score":>13s}  ' + ' '.join(f'{k.replace("su_", "")[:11]:>11s}' for k in keys) + '   (randomized cell)')
    for n in rows:
        s = summ[n]['randomized']
        v = rows[n]
        print(f'{n:22s} {"yes" if v["eligible"] else "NO":>4s} {v["score"]:+6.2f}+-{2 * v["se"]:4.2f}  '
              + ' '.join(f'{s.get(k, float("nan")):11.2f}' for k in keys))
        for f in v.get('failures', [])[:4]:
            print(f'      not eligible: {f}')
        if v.get('meaningful') or v.get('regressions'):
            print(f'      meaningful gains {v["meaningful"]}; regressions {v["regressions"]}')
    print(f'\nWINNER: {best}  ->  {rep["verdict"]}; longer training approved: {rep["continue_training_approved"]}')
    print(f'report: {(out / "report.json").relative_to(ROOT)}')


if __name__ == '__main__':
    main()
