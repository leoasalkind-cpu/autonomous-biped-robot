#!/usr/bin/env python3
"""V65 baseline (SIMULATION ONLY): the deployed networks (V3 turn ckpt_15418k LATE / 0.015, V17 S_hybrid_res stop) after the V60.2 walker,
L / R / S tests and the FULL target sequence, rug x 12, parquet x 6, friction 8 x 6 each -> results/baseline_v65.json"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v65 as EV  # noqa: E402
import common4 as C4  # noqa: E402

if __name__ == '__main__':
    n = {'rug': 12, 'parquet': 6, 'fric8': 6}
    T = []
    for test, off in (('L', 0), ('R', 10000), ('S', 20000), ('FULL', 30000)):
        T += EV.tasks('deployed', test, C4.V3_ZIP, C4.S_ZIP, 66800000 + off, n)
    t0 = time.time()
    R = EV.pool(T)
    print(f'{len(R)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in R)}', flush=True)
    S = EV.summarize(R)
    (HERE / 'results' / 'baseline_v65.json').write_text(json.dumps({'summary': S, 'rows': R}, indent=1, default=float))
    for test, v in S['deployed'].items():
        print(test, {sf: (round(x['ok'], 2) if x else None, x.get('fails') if x else None) for sf, x in v.items() if sf != 'errors'})
