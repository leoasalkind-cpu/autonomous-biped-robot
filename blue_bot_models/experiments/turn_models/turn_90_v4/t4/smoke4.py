#!/usr/bin/env python3
"""quick smoke test of env4: one eval sequence walk -> STOP -> hold -> turn left from rest -> hold -> walk on the new heading -> STOP -> hold."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common4 as C4  # noqa: E402
import seq4  # noqa: E402

t = time.time()
seq = seq4.presentation_seq(+1, t_stop=5.0, hold=2.0, walk2=5.0, second_turn=False)
row = seq4.run_sequence({'name': 'smoke', 'turn': 'V3', 'profile': sys.argv[1] if len(sys.argv) > 1 else 'P50', 'v_turn': 0.025,
                         'seed': 25100000, 'placement': 'v7_shell', 'grip': 'normal', 'seq': seq, 'trace': True})
print(f'{time.time() - t:.1f} s wall')
for s in row['segs']:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k not in ('stop_checks', 'strict_checks', 'checks')})
print('completed', row['completed'], 'first_fail', row['first_fail'])
print(row['trace'][::20])
