#!/usr/bin/env python3
"""turn_90_v1 synchronized joint-motion videos + CSV traces (SIMULATION ONLY) - turn_compare_v1's standard renderer, unchanged, on the
90 deg cases. Every candidate (A1, B2, C2, P90, C90) runs the SAME two cases (results/motion_cases_90.json).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/t90_video.py --pick-cases          # once, from the baseline rows
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/t90_video.py --cand A1 --case nominal
CASES (fixed once, T90_DEV baseline pairs, offset 0):
  nominal    nominal cell, the first standable seed, turn_left(90)
  difficult  over the randomised cells (rand, grip_low, grip_high, stiff_slow, soft) and both directions of the baseline pairs: score =
             10 x (how many of A1 / B2 / C2 ended in a protective stop) + the sum of their peak body tilt (deg); the highest score wins
             (first in pool order on a tie). Chosen before P90 / C90 exist and reused for them.
OUTPUT results/motion_videos/<cand>_<case>/: <cand>_<case>.mp4 (1920 x 1080, 50 fps real time; robot front + side, top-down path,
eight joints target vs measured, heading / steering / contact lanes), <cand>_<case>_trace.csv, review.json. Never overwrites.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402

CASES = C.RESULTS / 'motion_cases_90.json'
POOL = ('rand', 'grip_low', 'grip_high', 'stiff_slow', 'soft')


def pick():
    if CASES.exists():
        raise SystemExit(f'{CASES} exists: the cases are fixed')
    rows = json.loads((C.RESULTS / 'baseline_90_rows.json').read_text())
    nom = sorted(r['seed'] for r in rows if r['cell'] == 'nominal' and r.get('standable') and r['cand'] == 'A1')[0]
    pool = {}
    for r in rows:
        if r['cell'] in POOL and r.get('standable') and 'error' not in r:
            pool.setdefault((r['cell'], r['seed'], r['angle_deg']), []).append(r)
    order = sorted(pool, key=lambda k: (POOL.index(k[0]), k[1], -k[2]))
    scored = []
    for k in order:
        rr = pool[k]
        if len(rr) != 3:
            continue
        tilt = sum(max([v['tilt_max_deg'] for v in r.get('phase_tracking', {}).values()] or [0.0]) for r in rr)
        scored.append({'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'score': 10 * sum(bool(r['unsafe']) for r in rr) + tilt,
                       'per_candidate': [{'cand': r['cand'], 'outcome': r['outcome'], 'reason': r['unsafe_reason'],
                                          'first_wrong': r.get('first_wrong')} for r in rr]})
    best = max(scored, key=lambda x: x['score'])
    d = 'left' if best['angle_deg'] > 0 else 'right'
    rec = {'nominal': {'cell': 'nominal', 'seed': nom, 'angle_deg': 90.0, 'label': f'NOMINAL 90 deg case: nominal cell, seed {nom}, turn_left 90 deg'},
           'difficult': {'cell': best['cell'], 'seed': best['seed'], 'angle_deg': best['angle_deg'],
                         'label': f"DIFFICULT 90 deg case: {best['cell']} cell, seed {best['seed']}, turn_{d} 90 deg", 'why': best},
           'rule': __doc__.split('CASES')[1].split('OUTPUT')[0].strip(), 'pool_size': len(scored)}
    CASES.write_text(json.dumps(rec, indent=1, default=float))
    print(rec['nominal']['label'])
    print(rec['difficult']['label'], 'score', round(best['score'], 1), [(p['cand'], p['outcome'], p['reason']) for p in best['per_candidate']])


def render(name, case_name, out_root, cand_root=None):
    import motion_trace as MT
    import motion_video as MV
    cases = json.loads(CASES.read_text())
    case = cases[case_name]
    cand = C.cand(name, cand_root)
    out = Path(out_root) / f'{name}_{case_name}'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    row, rows, A, mp4, n = MV.render_video(cand, case, case_name, out)
    MT.write_csv(out / f'{out.name}_trace.csv', row, rows, A)
    keep = ('cand', 'cell', 'seed', 'angle_deg', 'unsafe', 'unsafe_reason', 'completed', 'turn_s', 'heading_err_deg', 'overshoot_deg', 'max_dist_mm',
            'final_disp_mm', 'arc_dev_max_mm', 'end_err_mm', 'hold_drift_mm', 'hold_yaw_drift_deg', 'hold_foot_slide_mm')
    rev = {'candidate': {k: v for k, v in cand.items()}, 'case': case_name, 'case_def': {k: v for k, v in case.items() if k != 'why'},
           'outcome': {k: row.get(k) for k in keep}, 'success_check_note': 'the video episode holds 2.5 s; the 5 s success check is in the evaluations',
           'failed': A['failed'], 'first_trouble': A['first_trouble'],
           ('trouble_order' if A['failed'] else 'watch_items_sustained_0p2s_no_failure'): A['trouble'], 'cascade_start_t': A['cascade_start_t'],
           'events': [e for e in A['events'] if e['kind'] != 'phase'], 'video': mp4.name, 'csv': f'{out.name}_trace.csv', 'frames': n,
           'seconds': n / MV.FPS,
           'conventions': 'times in s after the turn command; joints by PHYSICAL side (deploy order); joint angle in the servo frame = true angle '
                          'minus the per-servo zero offset; heading = true yaw'}
    (out / 'review.json').write_text(json.dumps(rev, indent=1, default=float))
    ft = A['first_trouble']
    print('video ->', mp4, f'({n / MV.FPS:.1f} s)', 'outcome', row['unsafe_reason'] or 'HOLD_HOME',
          'heading err', None if row['heading_err_deg'] != row['heading_err_deg'] else round(row['heading_err_deg'], 2),
          'first trouble', (round(ft['t'], 2), ft['signal'], ft['where']) if ft else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick-cases', action='store_true')
    ap.add_argument('--cand')
    ap.add_argument('--case', choices=['nominal', 'difficult'])
    ap.add_argument('--out-root', default=str(C.RESULTS / 'motion_videos'))
    ap.add_argument('--cand-root', default=None)
    a = ap.parse_args()
    if a.pick_cases:
        return pick()
    render(a.cand, a.case, a.out_root, a.cand_root)


if __name__ == '__main__':
    main()
