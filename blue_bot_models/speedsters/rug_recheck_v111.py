#!/usr/bin/env python3
"""12-16 21:20: rerun the rug Stop_and_Stand + restart check for the V112 / V113 bundles at their own walk command (SIMULATION ONLY).
prep_v111.py's first pass errored on every non-0.025 walker (run19 source check after a re-exec, fixed in prep_v111._rug_task). Same
seeds / tasks as prep_v111.rug_check. Writes results/launch_check_v111_rug_recheck.json (the first pass file is kept as it is)."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep_v111 as P  # noqa: E402

if __name__ == '__main__':
    t0 = time.time()
    R0 = json.loads((P.ROOT / 'results' / 'prep_v111.json').read_text())
    models = [(b['display'], b['stem'] + '.zip', b['cmd']) for b in R0['bundles'] if b.get('arm') in ('v112', 'v113')]
    print('rechecking', [(m[0], m[2]) for m in models], flush=True)
    S, R = P.rug_check(models, P.N)
    out = P.ROOT / 'results' / 'launch_check_v111_rug_recheck.json'
    out.write_text(json.dumps({'summary': S, 'rows': R, 'why': __doc__, 'minutes': round((time.time() - t0) / 60, 1)}, indent=1, default=float))
    print(json.dumps(S, indent=1), flush=True)
