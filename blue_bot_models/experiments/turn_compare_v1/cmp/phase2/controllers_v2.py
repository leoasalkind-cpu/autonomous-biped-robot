"""turn_compare_v1 Phase 2 SIMULATION-SIDE dispatch (never deployed): candidate dicts carrying a 'v2' entry
({'arc': {...}, 'sas': {...}, 'pivot': {...}}, see with_settings) build the Phase 2 controllers of turn_v2.py inside the unchanged
cmp_scenarios.run_episode. Importing this module installs the dispatch (install()): cmp_scenarios.make_controller builds Phase 2
controllers for 'v2' candidates (every other candidate is built by the original function), and cmp_scenarios.run_many uses a pool
worker defined here, so every spawned worker installs the dispatch before it runs an episode. The frozen Phase 1 modules are not edited.
"""
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from turn_v2 import ARC_V2_DEFAULTS, PIVOT_V2_DEFAULTS, VERSION, ArcTurnV2, make_pivot_v2  # noqa: E402,F401

def build(cand, walker=None):
    v = cand['v2']
    pol = cand.get('policy')
    if cand['kind'] == 'pivot':
        tp = None
        if pol:
            import tip_policy as TP
            tp = TP.load_turn_policy(pol)
        return make_pivot_v2(v.get('pivot'), v.get('sas'), turn_policy=tp, walker=walker)
    tp = None
    if pol:
        import arc_policy as AP
        tp = AP.load_arc_policy(pol)
    return ArcTurnV2(cand['radius'], v.get('arc'), v.get('sas'), turn_policy=tp, walker=walker)


_ORIG = {}


def _safe_run_v2(task):
    """pool worker: importing this module (to unpickle this function) installs the Phase 2 dispatch in the worker first."""
    install()
    import cmp_scenarios as SC
    r = _ORIG['_safe_run'](task)
    if task['cand'].get('v2') is not None and 'error' not in r:
        r['controller'] = VERSION
    return r


def run_many_v2(tasks, workers=7, label=''):
    """cmp_scenarios.run_many with a worker that builds Phase 2 controllers (identical rows for every other candidate)."""
    import multiprocessing as mp
    import time as _t
    t0 = _t.time()
    if workers <= 1:
        return [_safe_run_v2(t) for t in tasks]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_safe_run_v2, tasks, chunksize=1)):
            rows.append(r)
            if label and (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)} episodes, {_t.time() - t0:.0f} s', flush=True)
    return rows


def install():
    """simulation side only: makes cmp_scenarios build Phase 2 controllers. On the Pi (no simulator modules) this does nothing."""
    if 'make_controller' in _ORIG:
        return
    try:
        import cmp_scenarios as SC
    except ImportError:
        return
    _ORIG['make_controller'] = SC.make_controller
    _ORIG['_safe_run'] = SC._safe_run
    _ORIG['run_many'] = SC.run_many
    orig = SC.make_controller

    def make_controller(cand, walker=None):
        if cand.get('v2') is not None:
            return build(cand, walker)
        return orig(cand, walker)
    make_controller.phase2 = True
    SC.make_controller = make_controller
    SC.run_many = run_many_v2


def with_settings(c, arc=None, sas=None, pivot=None, name=None):
    c = copy.deepcopy(c)
    v = copy.deepcopy(c.get('v2') or {'arc': {}, 'sas': {}, 'pivot': {}})
    for k, d in (('arc', arc), ('sas', sas), ('pivot', pivot)):
        if d:
            v.setdefault(k, {}).update(d)
    c['v2'] = v
    if name:
        c['name'] = name
    return c


install()          # importing this module is enough: the parent and every worker that unpickles _safe_run_v2 get the dispatch
