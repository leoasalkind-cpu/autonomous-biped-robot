"""turn_90_v1 SIMULATION-SIDE dispatch (never deployed). Candidate dicts carrying a 't90' entry build the turn_90_v1 controllers
(t90_controllers.py, Pi-portable) inside the unchanged cmp_scenarios.run_episode; every other candidate (A1, B2 via the Phase 2
dispatch, C2, scripted baselines) is built exactly as before. Importing this module installs the dispatch, in the parent and in every
spawned worker that unpickles one of its functions. No turn_compare_v1 file is edited.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMP = HERE.parents[1] / 'turn_compare_v1' / 'cmp'
for _p in (str(CMP), str(CMP / 'phase2'), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_ORIG = {}


def build(cand, walker=None):
    import t90_controllers as TC
    s = cand['t90']
    pol = cand.get('policy')
    if cand['kind'] == 'pivot':
        tp = None
        if pol:
            import tip_policy as TP
            tp = TP.load_turn_policy(pol)
        return TC.make_pivot90(s.get('pivot'), s.get('sas'), s.get('t90'), turn_policy=tp, walker=walker)
    tp = None
    if pol:
        import arc_policy as AP
        tp = AP.load_arc_policy(pol)
    return TC.ArcTurn90(cand['radius'], s.get('arc'), s.get('sas'), s.get('t90'), turn_policy=tp, walker=walker)


def _safe_run_t90(task):
    install()
    r = _ORIG['_safe_run'](task)
    if task['cand'].get('t90') is not None and 'error' not in r:
        import t90_controllers as TC
        r['controller'] = TC.VERSION
    return r


def run_many_t90(tasks, workers=7, label=''):
    import multiprocessing as mp
    import time as _t
    t0 = _t.time()
    if workers <= 1:
        return [_safe_run_t90(t) for t in tasks]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_safe_run_t90, tasks, chunksize=1)):
            rows.append(r)
            if label and (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)} episodes, {_t.time() - t0:.0f} s', flush=True)
    return rows


def install():
    if 'make_controller' in _ORIG:
        return
    try:
        import controllers_v2 as V2                  # Phase 2 dispatch first (B2 / C2 carry 'v2'); it patches cmp_scenarios
        import cmp_scenarios as SC
    except ImportError:
        return
    V2.install()
    _ORIG['make_controller'] = SC.make_controller
    _ORIG['_safe_run'] = V2._safe_run_v2              # Phase 2 worker (installs the Phase 2 dispatch, marks v2 rows)
    prev = SC.make_controller

    def make_controller(cand, walker=None):
        if cand.get('t90') is not None:
            return build(cand, walker)
        return prev(cand, walker)
    make_controller.phase2 = True
    make_controller.t90 = True
    SC.make_controller = make_controller
    SC.run_many = run_many_t90


install()
