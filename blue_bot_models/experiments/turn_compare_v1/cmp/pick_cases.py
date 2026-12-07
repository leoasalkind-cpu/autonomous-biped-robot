#!/usr/bin/env python3
"""Fix the two motion-video cases used for EVERY turning candidate (SIMULATION ONLY; CMP_DEV seeds only). -> results/motion_cases.json

    .venv/bin/python experiments/turn_compare_v1/cmp/pick_cases.py
NOMINAL   nominal cell, the first standable CMP_DEV seed (offset 500, the same seed as the scripted probe videos), turn_left 15 deg,
          settled HOLD_HOME start (1 s), identical for all candidates.
DIFFICULT the hardest of a fixed pool: CMP_DEV offset 700, the first 4 standable seeds of each randomised cell (rand, grip_low,
          grip_high, stiff_slow, soft) x left / right at 15 deg, run with A1 and the scripted B and C baselines. Score per case =
          10 x (candidates ending in a protective stop) + sum over candidates of the peak body tilt (deg) during the turn;
          the highest score wins (first in pool order on a tie). Chosen once and reused for B1 / C1 / A2 / B2 / C2.
Never overwrites an existing results/motion_cases.json (the cases stay fixed across the six candidates).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_candidates as CC  # noqa: E402

OUT = CS.EXP / 'results' / 'motion_cases.json'
POOL_CELLS = ('rand', 'grip_low', 'grip_high', 'stiff_slow', 'soft')


def peak_worker(task):
    import motion_trace as MT
    row, rows, _ = MT.trace(task['cand'], task['cell'], task['seed'], task['angle_deg'], post_hold_s=0.5)
    A = MT.analyse(row, rows)
    seg = rows[A['i0']:(A['i_hold'] or len(rows) - 1) + 1]
    return {**{k: task[k] for k in ('cell', 'seed', 'angle_deg')}, 'cand': task['cand']['name'], 'unsafe': row['unsafe'],
            'reason': row['unsafe_reason'], 'peak_tilt': max(r['tilt_deg'] for r in seg),
            'first_trouble': A['first_trouble']}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists: the motion-video cases are fixed')
    nom_seed = next(s for s in CS.seed_list('CMP_DEV', 'nominal', 20, offset=500) if CS.TurnPlant('nominal', s).standable)
    pool = []
    for c in POOL_CELLS:
        ss = [s for s in CS.seed_list('CMP_DEV', c, 30, offset=700) if CS.TurnPlant(c, s).standable][:4]
        pool += [(c, s, sg * 15.0) for s in ss for sg in (1, -1)]
    cands = [CC.get('A1'), CC.get('B-scripted'), CC.get('C-scripted')]
    tasks = [dict(cand=cd, cell=c, seed=s, angle_deg=a) for (c, s, a) in pool for cd in cands]
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(7) as p:
        res = p.map(peak_worker, tasks, chunksize=1)
    scored = []
    for (c, s, a) in pool:
        rr = [r for r in res if r['cell'] == c and r['seed'] == s and r['angle_deg'] == a]
        scored.append({'cell': c, 'seed': s, 'angle_deg': a, 'score': 10 * sum(r['unsafe'] for r in rr) + sum(r['peak_tilt'] for r in rr),
                       'per_candidate': rr})
    best = max(scored, key=lambda x: x['score'])        # max() keeps the first on ties = pool order
    rec = {'nominal': {'cell': 'nominal', 'seed': nom_seed, 'angle_deg': 15.0, 'label': f'NOMINAL dev case: nominal cell, seed {nom_seed}, turn_left 15 deg'},
           'difficult': {'cell': best['cell'], 'seed': best['seed'], 'angle_deg': best['angle_deg'],
                         'label': f"DIFFICULT dev case: {best['cell']} cell, seed {best['seed']}, turn_{'left' if best['angle_deg'] > 0 else 'right'} 15 deg",
                         'why': best}, 'rule': __doc__, 'pool': scored}
    OUT.write_text(json.dumps(rec, indent=1, default=float))
    print('nominal  ', rec['nominal']['label'])
    print('difficult', rec['difficult']['label'], 'score', round(best['score'], 1),
          [(r['cand'], r['reason'] or 'ok', round(r['peak_tilt'], 1)) for r in best['per_candidate']])


if __name__ == '__main__':
    main()
