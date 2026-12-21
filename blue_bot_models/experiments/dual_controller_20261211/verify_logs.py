#!/usr/bin/env python3
"""PHASE 1 (MEASURED): bus / feedback / delay statistics from every physical Pi floor log on the Mac (Pi logs copied read-only)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
files = sorted(set(glob.glob(str(EXP / '**' / 'ppo_floor_*.json'), recursive=True)))
rows = []
for f in files:
    try:
        d = json.loads(Path(f).read_text())
    except Exception:                                            # noqa: BLE001
        continue
    if d.get('fake') or not isinstance(d.get('summary'), dict) or 'bus' not in d['summary']:
        continue
    b, s = d['summary']['bus'], d['summary']
    hz = b.get('per_joint_feedback_hz_measured') or {}
    gap, prm, pct = b.get('same_joint_read_gap_ms') or {}, b.get('position_read_ms') or {}, b.get('bus_time_pct') or {}
    sd = s.get('servo_delay_estimate') or {}
    dl = [v.get('delay_ms') if isinstance(v, dict) else None for v in sd.values()]
    dl = [x for x in dl if x is not None]
    rows.append({'file': Path(f).name, 'walker': (d.get('args') or {}).get('walker'), 'bus_s': b.get('bus_seconds'),
                 'reads_per_tick': b.get('reads_per_tick'), 'hz_mean': float(np.mean(list(hz.values()))) if hz else None, 'hz_min': b.get('per_joint_feedback_hz_min'),
                 'gap_p50': gap.get('p50'), 'gap_p95': gap.get('p95'), 'gap_max': gap.get('max'), 'read_ms_p50': prm.get('p50'),
                 'pct': pct, 'age_p50': (s.get('feedback_age_at_tick_ms') or {}).get('p50'), 'age_p95': (s.get('feedback_age_at_tick_ms') or {}).get('p95'),
                 'achieved_hz': s.get('achieved_hz'), 'delay_ms': dl, 'cmd_minus_meas_p50': (s.get('cmd_minus_meas_deg (includes servo delay)') or {}).get('p50')})
print(f'{len(rows)} real (non-fake) floor logs with bus summaries of {len(files)} files')
if rows:
    print('example servo_delay_estimate entry:', json.dumps(list((json.loads(Path([f for f in files if Path(f).name == rows[-1]['file']][0]).read_text())['summary'].get('servo_delay_estimate') or {}).items())[:1]))
    print('example bus_time_pct:', rows[-1]['pct'])
(HERE / 'phase1_log_stats.json').write_text(json.dumps(rows, indent=1, default=float))
