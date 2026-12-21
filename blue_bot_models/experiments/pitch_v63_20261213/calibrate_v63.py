#!/usr/bin/env python3
"""V63 harness baseline + pitch calibration (SIMULATION ONLY): the original V60.2 g1_2162k in the evaluation harness BEFORE training,
on calibration seeds 65900000+ (never used for selection or the final): rug x 32, parquet x 16, friction 8 x 16 (30 s).
CAL_EVAL = 10.0 (V60.2's physical rug mean) - V60.2's harness rug mean (sim + 3.2)  -> results/cal_eval_v63.json, plus V60.2's
harness clearance per foot (the matched baseline in the evaluation conditions) -> results/baseline_harness_v63.json"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v63 as EV6  # noqa: E402
import v63 as V  # noqa: E402

if __name__ == '__main__':
    z = str(V.START) + '.zip'
    T = [EV6.task('V60.2', z, 'rug', 65900000 + i, 10.0) for i in range(32)] + [EV6.task('V60.2', z, 'parquet', 65910000 + i, 10.0) for i in range(16)] \
        + [EV6.task('V60.2', z, 'fric8', 65920000 + i, 10.0) for i in range(16)]
    t0 = time.time()
    R = EV6.run_tasks(T, workers=10, out_jsonl=str(HERE / 'results' / 'calibration.jsonl'))
    err = [r for r in R if 'error' in r]
    print(f'{len(R)} walks in {time.time() - t0:.0f} s, errors {len(err)}', err[:2], flush=True)
    rug = [r for r in R if r['surface'] == 'rug' and 'error' not in r]
    import numpy as np
    raw_rug = float(np.mean([r['raw_mean'] for r in rug if r.get('raw_mean') is not None]))
    cal = V.PHYS_REF - raw_rug
    (HERE / 'results' / 'cal_eval_v63.json').write_text(json.dumps({'cal_eval': cal, 'v60_2_harness_rug_mean_sim_plus_3p2': raw_rug, 'phys_ref': V.PHYS_REF,
                                                                    'n_rug': len(rug), 'rule': 'robot-equivalent = harness (sim + 3.2) + cal_eval'}, indent=1))
    S = {'all': EV6.summarize(R), 'by': {k: EV6.summarize([r for r in R if EV6.key(r) == k]) for k in sorted({EV6.key(r) for r in R})}}
    (HERE / 'results' / 'baseline_harness_v63.json').write_text(json.dumps(S, indent=1, default=float))
    s = S['all']
    print(json.dumps({'cal_eval': cal, 'raw_rug': raw_rug, 'good': s['good'], 'speed': s['speed_cm_s'], 'feet': [{k: round(v, 2) for k, v in f.items() if isinstance(v, float)} for f in s['feet']],
                      'step_mm': s['step_mm'], 'steps_per_s': s['steps_per_s'], 'power_w': s['power_w'], 'stops': s['stops']}, indent=1, default=float))
