"""Phase 2 shared helpers (SIMULATION ONLY): output folder, the Phase 2 CMP_DEV seed ledger, candidate lookup, worker pool.

Importing this module also installs the Phase 2 controller dispatch (controllers_v2.install()), so any candidate dict carrying
'v2' builds the Phase 2 controller inside cmp_scenarios.run_episode, in this process and in every spawned worker that imports it.
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMP = HERE.parent
for _p in (str(CMP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cmp_sim as CS  # noqa: E402
import controllers_v2 as V2  # noqa: E402

V2.install()
OUT = CS.EXP / 'results' / 'phase2'
LEDGER = OUT / 'dev_seed_ledger.json'
# Phase 2 uses only these CMP_DEV offsets (inside each cell's 1000-seed block, never used before Phase 2):
#   200-299 trace study | 400-499 single-change probes (15 deg) | 600-699 45 deg probes | 800-899 combined-change confirmation
ALLOWED = [(200, 300), (400, 500), (600, 700), (800, 900)]


def log_dev_use(what, offset, n, cands, angle):
    assert any(lo <= offset and offset + n <= hi for lo, hi in ALLOWED), f'offset {offset}+{n} outside the Phase 2 DEV ranges {ALLOWED}'
    OUT.mkdir(parents=True, exist_ok=True)
    L = json.loads(LEDGER.read_text()) if LEDGER.exists() else {'block': 'CMP_DEV', 'ranges': ALLOWED, 'uses': []}
    L['uses'].append({'what': what, 'offset': offset, 'n_per_cell': n, 'cands': list(cands), 'angle_deg': angle,
                      'seeds_cell0': [CS.SEEDS['CMP_DEV'] + offset, CS.SEEDS['CMP_DEV'] + offset + n - 1], 'time': time.strftime('%Y-%m-%dT%H:%M:%S')})
    LEDGER.write_text(json.dumps(L, indent=1))


def cand(base, **over):
    """a registered / built-in candidate (cmp_candidates.get), optionally with Phase 2 controller settings layered on."""
    import cmp_candidates as CC
    c = CC.get(base)
    if over:
        c = V2.with_settings(c, **over)
    return c


def _safe(args):
    fn, task = args
    try:
        return fn(task)
    except Exception as ex:
        return {'error': repr(ex), 'tb': traceback.format_exc(), 'task': {k: v for k, v in task.items() if k != 'cand'},
                'cand': task.get('cand', {}).get('name')}


def pool_map(fn, tasks, workers=7):
    import multiprocessing as mp
    if workers <= 1:
        return [_safe((fn, t)) for t in tasks]
    with mp.get_context('spawn').Pool(workers) as pool:
        return pool.map(_safe, [(fn, t) for t in tasks], chunksize=1)
