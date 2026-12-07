"""turn_compare_v1 candidate registry (SIMULATION ONLY).

    cand = get('A1')            # candidates/A1/A1.json  (selected checkpoint, copied there by a1_select.py)
    cand = get('B-scripted')    # built in: the scripted arc at 20 cm (the B baseline); also 'C-scripted', 'A-scripted'
B1 / C1 / A2 / B2 / C2 are registered the same way (candidates/<name>/<name>.json, written by select_ckpt.py) once chosen.
"""
import json
from pathlib import Path

import cmp_sim as CS

ROOT = CS.EXP / 'candidates'
BUILTIN = {
    'A-scripted': {'name': 'A-scripted', 'kind': 'pivot', 'policy': None, 'label': 'A scripted baseline (pivot in place)'},
    'B-scripted': {'name': 'B-scripted', 'kind': 'arc', 'radius': CS.RADII['B'], 'policy': None, 'label': 'B scripted baseline (arc R 20 cm)'},
    'C-scripted': {'name': 'C-scripted', 'kind': 'arc', 'radius': CS.RADII['C'], 'policy': None, 'label': 'C scripted baseline (arc R 30 cm)'},
}


def get(name):
    if name in BUILTIN:
        return dict(BUILTIN[name])
    rec = ROOT / name / f'{name}.json'
    if not rec.exists():
        raise SystemExit(f'candidate {name} is not registered yet ({rec} missing)')
    d = json.loads(rec.read_text())
    c = {'name': name, 'kind': d['kind'], 'policy': str(ROOT / name / d['policy'])}
    if d['kind'] == 'arc':
        c['radius'] = float(d['radius_m'])
    if d.get('v2') is not None:                      # Phase 2 candidate (A2 / B2 / C2): its controller settings travel with it
        import sys as _sys
        _p2 = str(Path(__file__).resolve().parent / 'phase2')
        if _p2 not in _sys.path:
            _sys.path.insert(0, _p2)
        import controllers_v2  # noqa: F401  (installs the Phase 2 controller dispatch in cmp_scenarios)
        c['v2'] = d['v2']
    what = 'pivot in place' if d['kind'] == 'pivot' else f"arc R {100 * float(d['radius_m']):.0f} cm"
    c['label'] = f"{name} {d['checkpoint']} ({what})"
    return c
