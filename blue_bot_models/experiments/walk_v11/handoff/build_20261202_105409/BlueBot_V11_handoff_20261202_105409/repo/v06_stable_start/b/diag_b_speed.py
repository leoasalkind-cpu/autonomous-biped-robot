#!/usr/bin/env python3
"""V06-B speed probe (EVALUATION ONLY): the promoted V06-A2 composite simply COMMANDED faster (0.065 / 0.070 / 0.075 / 0.080 m/s),
robot + legacy protocols, V06B_PROBE seeds (7.0M+, new). This is the baseline V06-B must beat by LEARNING (not by command).
    .venv/bin/python v06_stable_start/b/diag_b_speed.py --n 12
"""
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    sys.path.insert(0, p)
import numpy as np
import a2_eval as AE
import v06_common as C
C.SEEDS['V06B_PROBE'] = 7_000_000
A2 = json.loads((V6 / 'results' / 'V06A_PASSED.json').read_text())
KEYS = ['unsafe_goal', 'unsafe_stiffslow3', 'unsafe_late', 'hard25_per_td', 'peak_p99_bw', 'cruise_mps', 'cruise_ratio', 'avg_speed_mps', 'step_len_mm',
        'cadence_steps_s', 'reached_1m', 'time_to_1m_s', 'speed_ratio_p99', 'tau_ratio_p99', 'sat_frac', 'st_surge_mm_06', 'st_pitch_max', 'first_step_success',
        'ho_rate_p_peak']
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=12); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    pool = mp.get_context('spawn').Pool(a.workers); t0 = time.time()
    seeds = AE.seed_set('V06B_PROBE', a.n, AE.VV.GOAL_CELLS)
    out = {}
    for v in (0.065, 0.070, 0.075, 0.080):
        pols = {'v06a2': (tuple(A2['spec']), 'v2', v)}
        for start in ('robot', 'legacy'):
            res = AE.evaluate(pols, seeds, pool, start=start)
            if start == 'robot':
                res, _ = AE.VV.standable_only(res)
            S = AE.summarize(res, {'v06a2': v})['v06a2']
            out[f'{v:.3f}|{start}'] = {k: S.get(k, float('nan')) for k in KEYS}
            print(f'{v:.3f} {start:6s} ' + ' '.join(f'{k}={S.get(k, float("nan")):.3f}' for k in KEYS), flush=True)
    (V6 / 'results' / 'diag_b_speed.json').write_text(json.dumps(out, indent=1, default=float))
    print(f'done {time.time() - t0:.0f}s')
