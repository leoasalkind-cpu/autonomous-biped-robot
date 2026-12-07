#!/usr/bin/env python3
"""Select and register a trained arc candidate (B1 / C1, later B2 / C2) on DEVELOPMENT data only (SIMULATION ONLY; evaluation only).
Same rule as A1 (a1_select.py), so the three branches are chosen the same way.

    .venv/bin/python experiments/turn_compare_v1/cmp/select_ckpt.py --name B1 --run experiments/turn_compare_v1/runs/B1
    .venv/bin/python experiments/turn_compare_v1/cmp/select_ckpt.py --name C1 --run experiments/turn_compare_v1/runs/C1
STAGE 1 (shortlist from the run's own CMP_SELECT gate log, 15 deg gates only): score = 100 x stop rate (pooled) + failed gate
  criteria (left + right) + worse-direction endpoint-error p95 / 100 mm; the 6 best, plus every 250K checkpoint from 1.5M on, plus
  the last 15 deg checkpoint, plus any checkpoint copied to mastered/arc_15deg/.
STAGE 2 (decision, fresh CMP_DEV pairs, offset 100, n per cell x 6 cells x left/right at 15 deg, same pairs for every checkpoint and
  the same pairs A1 was chosen on): 1) lowest protective-stop rate, 2) fewest failed arc criteria (left + right), 3) lowest
  worse-direction heading p95. CMP_VALID and CMP_FINAL are never read.
OUTPUT candidates/<name>/ (checkpoint copy + <name>.json, the record cmp_candidates.get() reads) and results/<name>_selection.json.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402


def stage1(run):
    G = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
    out = []
    for g in G:
        if g.get('baseline') or abs(g['angle'] - 15.0) > 1e-6:
            continue
        v, f = g['values'], g['fails']
        nl, nr = g['n_left'], g['n_right']
        unsafe = (v['left']['T5_unsafe_rate'] * nl + v['right']['T5_unsafe_rate'] * nr) / max(nl + nr, 1)
        end = max(v['left']['P2_end_err_p95_mm'], v['right']['P2_end_err_p95_mm'])
        end = end if np.isfinite(end) else 1e3
        out.append({'checkpoint': g['checkpoint'], 'steps': g['steps'], 'unsafe_pooled': unsafe, 'n_fail': len(f['left']) + len(f['right']),
                    'end_p95_mm': end, 'score': 100 * unsafe + len(f['left']) + len(f['right']) + end / 100.0})
    return sorted(out, key=lambda r: r['score'])


def summarize(rows, R):
    import arc_criteria as AC
    res = AC.evaluate(rows, 15.0, R)
    sc = [r for r in rows if r.get('standable') and 'error' not in r]
    fails = {d: [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']] for d in ('left', 'right')}
    return {'unsafe_pooled': sum(r['unsafe'] for r in sc) / max(len(sc), 1), 'n_fail': len(fails['left']) + len(fails['right']),
            'heading_p95_worse': max(res['left']['H1_p95_abs_err']['value'], res['right']['H1_p95_abs_err']['value']),
            'end_p95_worse': max(res['left']['P2_end_err_p95_mm']['value'], res['right']['P2_end_err_p95_mm']['value']),
            'fails': fails, 'n': len(sc), 'errors': res['errors']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--shortlist', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--candidates-root', default=str(CS.EXP / 'candidates'))
    ap.add_argument('--results', default=str(CS.EXP / 'results'))
    a = ap.parse_args()
    run = Path(a.run).resolve()
    cfg = json.loads((run / 'config.json').read_text())
    R = float(cfg['radius_m'])
    s1 = stage1(run)
    if not s1:
        raise SystemExit(f'{run}: no 15 deg gate records yet')
    late = [r['checkpoint'] for r in sorted(s1, key=lambda r: r['steps']) if r['steps'] >= 1_500_000 and (r['steps'] // 1000) % 250 < 1]
    last = max(s1, key=lambda r: r['steps'])['checkpoint']
    mast = [p.name.replace('.actor.npz', '') for p in (run / 'mastered' / 'arc_15deg').glob('*.actor.npz')] if (run / 'mastered' / 'arc_15deg').exists() else []
    names = list(dict.fromkeys([r['checkpoint'] for r in s1[:a.shortlist]] + late + [last] + mast))
    tasks = []
    for nm in names:
        cand = {'name': nm, 'kind': 'arc', 'radius': R, 'policy': str(run / 'checkpoints' / f'{nm}.actor.npz')}
        tasks += SC.matched_tasks(cand, 'CMP_DEV', a.n, 15.0, offset=100, post_hold_s=5.0, sweep=False)
    t0 = time.time()
    rows = SC.run_many(tasks, a.workers, label=f'{a.name} stage 2')
    s2 = {nm: summarize([r for r in rows if r['cand'] == nm], R) for nm in names}
    ranked = sorted(names, key=lambda n: (round(s2[n]['unsafe_pooled'], 4), s2[n]['n_fail'], s2[n]['heading_p95_worse']))
    pick = ranked[0]
    why = (f"{pick}: lowest protective-stop rate on the CMP_DEV selection pairs ({100 * s2[pick]['unsafe_pooled']:.1f} %, last checkpoint {last}: "
           f"{100 * s2[last]['unsafe_pooled']:.1f} %), {s2[pick]['n_fail']} failed arc criteria (left + right), worse-direction heading p95 "
           f"{s2[pick]['heading_p95_worse']:.1f} deg, endpoint p95 {s2[pick]['end_p95_worse']:.0f} mm.")
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / f'{a.name}_selection.json').write_text(json.dumps({'chosen': pick, 'why': why, 'rule': __doc__, 'run': str(run), 'radius_m': R,
                                                                          'stage1': s1, 'stage2': s2, 'ranked': ranked, 'wall_s': time.time() - t0},
                                                                         indent=1, default=float))
    dst = Path(a.candidates_root) / a.name
    if dst.exists():
        raise SystemExit(f'{dst} exists: {a.name} is already registered (candidates are fixed once chosen)')
    dst.mkdir(parents=True)
    for ext in ('.zip', '.actor.npz', '.json'):
        src = run / 'checkpoints' / f'{pick}{ext}'
        if src.exists():
            shutil.copy2(src, dst / src.name)
    (dst / f'{a.name}.json').write_text(json.dumps({'candidate': a.name, 'kind': 'arc', 'radius_m': R, 'source_run': str(run), 'checkpoint': pick,
                                                    'policy': f'{pick}.actor.npz', 'why': why}, indent=1))
    for nm in ranked:
        s = s2[nm]
        print(f"{nm:16s} stops {100 * s['unsafe_pooled']:5.1f} %  fails {s['n_fail']:2d}  heading p95 {s['heading_p95_worse']:5.1f}  endpoint p95 {s['end_p95_worse']:5.0f}  n {s['n']}")
    print(f'{a.name} =', why)


if __name__ == '__main__':
    main()
