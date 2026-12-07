#!/usr/bin/env python3
"""A1 = the best checkpoint of turn_in_place_v1 Pilot A, chosen on DEVELOPMENT data only (SIMULATION ONLY; evaluation only).

    .venv/bin/python experiments/turn_compare_v1/cmp/a1_select.py [--n 6] [--shortlist 6]
STAGE 1 (shortlist, existing records only): Pilot A's own gate log (gates.jsonl: TIP_SELECT pairs, ~17 turns per direction per
  checkpoint, 15 deg). Score = 100 x protective-stop rate (both directions pooled) + number of failed T1-T6 criteria (left + right)
  + max-torso-distance p95 / 100 mm. Lower is better; reliability dominates, then how many requirements fail, then compactness.
STAGE 2 (decision): the shortlist, every 250K checkpoint from 1.5M on (the stage-1 gates are small and noisy, so the late
  part of training is checked directly), the scripted baseline and the last checkpoint re-evaluated on FRESH development seeds
  (CMP_DEV, n per cell x 6 cells x left/right at 15 deg, the same pairs for every checkpoint), scored with turn_in_place_v1's frozen
  criteria. Choice (lexicographic): 1) lowest protective-stop rate (pooled), 2) fewest failed T1-T6 criteria (left + right),
  3) lowest worse-direction heading-error p95. CMP_FINAL is never read.
OUTPUT: results/a1_selection.json (both stages, the choice and why) and candidates/A1/ (a copy of the chosen checkpoint + record).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402

RUN = CS.TIP / 'runs' / 'ppo_turn_A'


def stage1():
    out = []
    for l in (RUN / 'gates.jsonl').read_text().splitlines():
        g = json.loads(l)
        if g.get('baseline'):
            continue
        v, f = g['values'], g['fails']
        unsafe = (v['left']['T5_unsafe_rate'] * g['n_left'] + v['right']['T5_unsafe_rate'] * g['n_right']) / max(g['n_left'] + g['n_right'], 1)
        dist = max(v['left']['T3_max_dist_p95_mm'], v['right']['T3_max_dist_p95_mm'])
        out.append({'checkpoint': g['checkpoint'], 'steps': g['steps'], 'unsafe_pooled': unsafe, 'n_fail': len(f['left']) + len(f['right']),
                    'dist_p95_mm': dist, 'score': 100 * unsafe + len(f['left']) + len(f['right']) + dist / 100.0})
    return sorted(out, key=lambda r: r['score'])


def summarize(rows):
    import tip_criteria as TC
    res = TC.evaluate(rows, 15.0)
    sc = [r for r in rows if r.get('standable') and 'error' not in r]
    unsafe = sum(r['unsafe'] for r in sc) / max(len(sc), 1)
    fails = {d: [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']] for d in ('left', 'right')}
    p95 = max(res['left']['T1_p95_abs_err']['value'], res['right']['T1_p95_abs_err']['value'])
    vals = {d: {k: round(v['value'], 3) for k, v in res[d].items() if not k.startswith('_')} for d in ('left', 'right')}
    return {'unsafe_pooled': unsafe, 'n_fail': len(fails['left']) + len(fails['right']), 'heading_p95_worse': p95, 'fails': fails, 'values': vals,
            'n': len(sc), 'excluded_not_standable': res['excluded_not_standable'], 'errors': res['errors']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--shortlist', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    s1 = stage1()
    short = [r['checkpoint'] for r in s1[:a.shortlist]]
    last = max(s1, key=lambda r: r['steps'])['checkpoint']
    late = [r['checkpoint'] for r in sorted(s1, key=lambda r: r['steps']) if r['steps'] >= 1_500_000 and (r['steps'] // 1000) % 250 < 1]
    cands = [('scripted', None)] + [(c, str(RUN / 'checkpoints' / f'{c}.actor.npz')) for c in dict.fromkeys(short + late + [last])]
    tasks = []
    for name, pol in cands:
        cand = {'name': name, 'kind': 'pivot', 'policy': pol}
        tasks += SC.matched_tasks(cand, 'CMP_DEV', a.n, 15.0, offset=100, post_hold_s=5.0, sweep=False)
    t0 = time.time()
    rows = SC.run_many(tasks, a.workers, label='A1 stage 2')
    s2 = {name: summarize([r for r in rows if r['cand'] == name]) for name, _ in cands}
    ranked = sorted([n for n, _ in cands if n != 'scripted'], key=lambda n: (round(s2[n]['unsafe_pooled'], 4), s2[n]['n_fail'], s2[n]['heading_p95_worse']))
    pick = ranked[0]
    why = (f"{pick}: lowest protective-stop rate on fresh CMP_DEV pairs ({100 * s2[pick]['unsafe_pooled']:.1f} % pooled vs "
           f"{100 * s2['scripted']['unsafe_pooled']:.1f} % scripted, {100 * s2[last]['unsafe_pooled']:.1f} % for the last checkpoint {last}), "
           f"{s2[pick]['n_fail']} failed T1-T6 criteria (left + right), worse-direction heading p95 {s2[pick]['heading_p95_worse']:.1f} deg. "
           f"Ties broken by fewer failed criteria, then heading p95.")
    rec = {'chosen': pick, 'why': why, 'rule': __doc__, 'stage1_top': s1[:a.shortlist], 'stage1_all': s1, 'stage2': s2, 'stage2_ranked': ranked,
           'seeds': f'CMP_DEV offset 100, n={a.n} per cell, 6 cells, left/right, 15 deg', 'wall_s': time.time() - t0,
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (EXP / 'results' / 'a1_selection.json').write_text(json.dumps(rec, indent=1, default=float))
    dst = EXP / 'candidates' / 'A1'
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for ext in ('.zip', '.actor.npz', '.json'):
        shutil.copy2(RUN / 'checkpoints' / f'{pick}{ext}', dst / f'{pick}{ext}')
    (dst / 'A1.json').write_text(json.dumps({'candidate': 'A1', 'kind': 'pivot', 'source_run': str(RUN), 'checkpoint': pick,
                                             'policy': f'{pick}.actor.npz', 'why': why}, indent=1))
    for n in ['scripted'] + ranked:
        s = s2[n]
        print(f"{n:16s} stops {100 * s['unsafe_pooled']:5.1f} %  fails {s['n_fail']:2d}  heading p95 {s['heading_p95_worse']:5.1f}  "
              f"dist p95 L/R {s['values']['left']['T3_max_dist_p95_mm']:.0f}/{s['values']['right']['T3_max_dist_p95_mm']:.0f} mm  n {s['n']}")
    print('A1 =', why)


if __name__ == '__main__':
    main()
