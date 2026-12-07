#!/usr/bin/env python3
"""Goal JI checkpoint selection (SIMULATION ONLY, no training). Candidates run WITH the Juan reference; baselines:
  goal_v2       Goal V2 on its own reference           (the deployed behaviour)
  juan_zero     Goal V2 zero-shot on the Juan reference (what the reference swap gives without training)
Identical independent seeds (ji_eval.FINAL_CELLS: model as built + four 2.05 kg placements, randomized physics).
A checkpoint WINS only if it is eligible and an IMPROVEMENT against Goal V2 AND eligible against the zero-shot baseline
with a positive score beyond 2 SE (training must add something). Otherwise: if the zero-shot swap itself is an
IMPROVEMENT over Goal V2 -> 'ZERO-SHOT ONLY' (no longer training approved), else Goal V2 stays best ('NO IMPROVEMENT').

    .venv/bin/python juan_imitation/ji_select.py runs_v2/walk_ji_juan_ref_pilot          # 2.05 kg cells (v1)
    .venv/bin/python juan_imitation/ji_select.py runs_v2/walk_ji_measured_pilot          # measured 1.711 kg cells (auto)
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import ji_eval as JE  # noqa: E402
from blue_bot_rl.v2 import su_eval as E  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if not args:
        sys.exit(__doc__)
    cellset = next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--cells=')), None)
    run = Path(args[0])
    run = run if run.is_absolute() else ROOT / run
    if cellset is None:                                   # the run's own mass configuration decides the cells
        cfgf = run / 'config_v2.json'
        cellset = 'measured' if cfgf.exists() and 'cad_scaled' in cfgf.read_text() else 'v1'
    CELLS = JE.CELL_SETS[cellset][1]
    print(f'cell set: {cellset}')
    pols = {'goal_v2': (str(V2), 'v2'), 'juan_zero': (str(V2), 'juan')}
    for z in sorted((run / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda z: int(z.stem.split('_')[1][:-1])):
        pk = z.with_name(z.stem + '_vecnormalize.pkl')
        if pk.exists() and z.stat().st_size > 0:
            pols[z.stem] = ((str(z), str(pk)), 'juan')
    fz, fv = run / 'final_model.zip', run / 'vecnormalize.pkl'
    if fz.exists() and fz.stat().st_size > 0 and fv.exists():
        pols['final'] = ((str(fz), str(fv)), 'juan')
    n_ep = sum(len(v[3]) for v in CELLS.values())
    print(f'evaluating {len(pols)} policies x {n_ep} episodes (identical seeds)...', flush=True)
    with mp.get_context('spawn').Pool(10) as pool:
        res = JE.evaluate(pool, pols, CELLS)
    rows = {'goal_v2': {'eligible': True, 'improvement': False, 'score': 0.0, 'se': 0.0}}
    zero = JE.verdict(res['juan_zero'], res['goal_v2'])
    rows['juan_zero'] = zero
    for n in pols:
        if n in rows:
            continue
        v = JE.verdict(res[n], res['goal_v2'])
        vz = JE.verdict(res[n], res['juan_zero'])
        v['vs_zero'] = {k: vz[k] for k in ('eligible', 'failures', 'score', 'se', 'meaningful', 'regressions')}
        v['wins'] = bool(v['improvement'] and vz['eligible'] and vz['score'] - 2 * vz['se'] > 0)
        rows[n] = v
    win = max((n for n in rows if rows[n].get('wins')), key=lambda n: rows[n]['score'], default=None)
    verdict = 'IMPROVEMENT' if win else ('ZERO-SHOT ONLY' if zero['improvement'] else 'NO IMPROVEMENT')
    rep = {'run': str(run), 'winner': win or ('juan_zero' if zero['improvement'] else 'goal_v2'), 'verdict': verdict,
           'continue_training_approved': bool(win),
           'preserving_checkpoints': [pols[n][0][0] for n in rows if rows[n].get('wins')],
           'verdicts': rows, 'summary': {n: {c: E.summary(res[n][c]) for c in res[n]} for n in res},
           'cells': {c: len(v[3]) for c, v in CELLS.items()}, 'cell_set': cellset}
    out = run / 'selection_ji'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    keys = ('unsafe', 'reached', 'forward_m', 'alt_per_s', 'clear_mm', 'slip_per_forward', 'su_roll_rms_deg', 'su_lat_com_max_mm', 'lim_ticks')
    print(f'\n{"policy":22s} {"elig":>4s} {"score":>12s}  ' + ' '.join(f'{k[:10]:>10s}' for k in keys) + '   (pooled over all cells)')
    for n, v in rows.items():
        allr = [r for c in res[n] for r in res[n][c]]
        s = E.summary(allr)
        print(f'{n:22s} {"yes" if v["eligible"] else "NO":>4s} {v["score"]:+6.2f}+-{2 * v["se"]:4.2f}  ' + ' '.join(f'{s.get(k, float("nan")):10.3f}' for k in keys)
              + ('  WINS' if v.get('wins') else ''))
        for f in v.get('failures', [])[:3]:
            print(f'      not eligible vs Goal V2: {f}')
        if 'vs_zero' in v:
            print(f'      vs zero-shot: eligible {v["vs_zero"]["eligible"]}, score {v["vs_zero"]["score"]:+.2f}+-{2 * v["vs_zero"]["se"]:.2f}')
    print(f'\nVERDICT: {verdict}; winner {rep["winner"]}; longer training approved: {rep["continue_training_approved"]}')
    print(f'report: {(out / "report.json").relative_to(ROOT)}')


if __name__ == '__main__':
    main()
