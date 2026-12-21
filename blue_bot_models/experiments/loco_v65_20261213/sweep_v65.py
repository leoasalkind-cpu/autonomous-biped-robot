#!/usr/bin/env python3
"""V65 frozen sweep (SIMULATION ONLY): the deployed V3 turn network with deployable turn settings (profile, forward speed during the turn),
L and R from rest after V60.2 walk + V17 stop, rug x 12 + friction 8 x 6 -> results/sweep_v65.json"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v65 as EV  # noqa: E402
import common4 as C4  # noqa: E402

VARIANTS = [('LATE', 0.015), ('LATE', 0.025), ('LATE', 0.035), ('LATE_SLOW', 0.015), ('MJ18', 0.015), ('LATE_SLOW', 0.025)]
if __name__ == '__main__':
    T = []
    for prof, v in VARIANTS:
        for test, off in (('L', 0), ('R', 10000)):
            T += EV.tasks(f'{prof}|{v}', test, C4.V3_ZIP, C4.S_ZIP, 66700000 + off, {'rug': 12, 'fric8': 6}, surfaces=('rug', 'fric8'), profile=prof, v_turn=v)
    t0 = time.time()
    R = EV.pool(T)
    print(f'{len(R)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in R)}', [r['error'] for r in R if 'error' in r][:2], flush=True)
    S = EV.summarize(R)
    (HERE / 'results' / 'sweep_v65.json').write_text(json.dumps({'summary': S, 'rows': R}, indent=1, default=float))
    for nm, v in S.items():
        print(nm, {t: (round(x['rug']['ok'], 2), round(x['fric8']['ok'], 2), x['all']['fails']) for t, x in v.items()})
