#!/usr/bin/env python3
"""V65 deploy-time settings probe (SIMULATION ONLY): settings that change on the Pi without retraining, on the final-comparison seeds
(final_eval_v65.SEED, N) so the rows compare with results/final/<cand>__<profile>.json (v_turn 0.025, 2 s standing before the turn).
  v_turn            forward speed during the turn (bundle setting)
  hold_before_turn  standing time between Stop_and_Stand and Turn_* (script timing)
    probe_deploy_v65.py OUT.json cand=zip profile [--workers N]"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VARIANTS = {'v0.035_hold2': (0.035, 2.0), 'v0.025_hold4': (0.025, 4.0), 'v0.035_hold4': (0.035, 4.0)}

if __name__ == '__main__':
    a = sys.argv[1:]
    out = Path(a[0])
    nm, z = a[1].split('=', 1)
    prof = a[2]
    w = int(a[a.index('--workers') + 1]) if '--workers' in a else 4
    import eval_v65 as EV
    import common4 as C4
    import final_eval_v65 as F
    T = []
    for vn, (vt, hold) in VARIANTS.items():
        for test in ('L', 'R'):
            for t in EV.tasks(f'{nm}__{prof}__{vn}', test, z, C4.S_ZIP, F.SEED[test], F.N, profile=prof, v_turn=vt):
                t['hold_before_turn'] = hold
                T.append(t)
    t0 = time.time()
    rows = EV.pool(T, workers=w)
    S = EV.summarize(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
    print(f'{len(rows)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in rows)}')
    base = json.loads((F.OUT / f'{nm}__{prof}.json').read_text())['summary']
    print(f'{nm} {prof} base (v 0.025, hold 2): L {F.score(base["L"]):.3f} R {F.score(base["R"]):.3f}')
    for k in S:
        print(k, ' '.join(f'{te} {F.score(S[k][te]):.3f} (rug {S[k][te]["rug"]["ok"]:.2f})' for te in ('L', 'R')), S[k]['L']['all']['fails'], S[k]['R']['all']['fails'])
