#!/usr/bin/env python3
"""Non-training check of the Goal JI selection pipeline on the QUICK cells (12 episodes per policy, 8 s):
Goal V2 vs ITSELF (eligible, no improvement) and the zero-shot Juan reference vs Goal V2."""
import sys, multiprocessing as mp
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import ji_eval as JE
V2 = str(HERE.parent / 'runs_v2/walk_v2_goal2_5m/best_goal_policy')
if __name__ == '__main__':
    with mp.get_context('spawn').Pool(10) as p:
        r = JE.evaluate(p, {'v2': (V2, 'v2'), 'v2_again': (V2, 'v2'), 'zero': (V2, 'juan')}, JE.QUICK_CELLS, seconds=8.0)
    for n in ('v2_again', 'zero'):
        v = JE.verdict(r[n], r['v2'])
        print(n, 'eligible', v['eligible'], 'score %+.2f +- %.2f' % (v['score'], 2 * v['se']), 'IMPROVEMENT' if v['improvement'] else 'no improvement',
              'meaningful', v['meaningful'], 'regressions', v['regressions'], v['failures'][:3])
