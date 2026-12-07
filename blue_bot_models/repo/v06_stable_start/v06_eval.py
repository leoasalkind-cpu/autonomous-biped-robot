"""V06 evaluation (SIMULATION ONLY): the V05 evaluator (v05_eval -> v04_eval -> v03_eval -> ss_eval, unchanged) plus
  * START PROTOCOL per episode:
      'legacy'  the start every earlier review used (reset joint noise, servo targets = home, random gait phase)
      'robot'   the real robot's start: the servos hold home for 1.5 s first (as after homing), gait phase 0 (the Pi
                controller's default). If the robot cannot stand still in its home pose (falls / tilts > 8 deg while
                holding), the row is marked standable = 0: physics is identical for every policy up to t = 0, so the SAME
                seeds are marked for every policy; they are reported separately and excluded from the robot-protocol
                comparisons (no policy acts before t = 0).
  * V06 COMPOSITE policies (frozen V05-A 450K + startup correction), spec v06_startup.spec(learner_zip);
  * STARTUP METRICS ('st_' keys, v06_common.startup_metrics) recorded in the same episode: 0-2 s stop, max / min / RMS
    pitch, max / RMS roll, pitch / roll rate peaks and RMS, oscillation count, forward surge 0-0.6 s, first lift-off,
    weight transfer (single-support share, peak stance load), stance slip, startup impact, commanded-vs-achieved joint
    error, residual size.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402,F401  (sets sys.path)
import v06_startup as S  # noqa: E402
import v05_eval as V5  # noqa: E402

W = V5.W
VE = W.VE
E = W.E if hasattr(W, 'E') else None
CELLS = V5.CELLS
GOAL_CELLS = V5.GOAL_CELLS
STIFFSLOW_CELLS = V5.STIFFSLOW_CELLS
OP_V = 0.065                     # V05-A's (and V06-A's) walking target
_CUR = {}

ST_KEYS = ['st_stop2s', 'st_pitch_max', 'st_pitch_min', 'st_pitch_rms', 'st_roll_absmax', 'st_roll_rms', 'st_rate_p_peak', 'st_rate_r_peak',
           'st_rate_p_rms', 'st_rate_r_rms', 'st_osc_p', 'st_osc_r', 'st_surge_mm_06', 'st_vx_peak_06', 'st_back_mm_2s', 'st_t_first_lift',
           'st_single_frac', 'st_stance_load_max', 'st_slip_mm_s', 'st_impact_max_bw', 'st_err_sag_06', 'st_err_sag_2s', 'st_res_sag_06',
           'st_res_sag_2s', 'st_alt_steps_3s']


def seed_set(name, n, cells=None, offset=0):
    """V06 seed sets (C.SEEDS: V06_DEV 5.1M, V06_SELECT 5.3M, V06_FINAL 5.6M; never used before V06), cell index x 1000."""
    if n <= 0 or offset < 0 or n + offset > 1000:          # stay inside the cell's 1000-seed block
        raise ValueError((n, offset))
    names = list(CELLS)
    base = C.SEEDS[name] + offset
    return {c: list(range(base + 1000 * names.index(c), base + 1000 * names.index(c) + n)) for c in (cells or names)}


def _ss():
    import ss_eval
    return ss_eval


def _patched_install(orig_install, task):
    from blue_bot_rl.v2 import gait_lab as G
    E_ = _ss()

    def install(arch):
        orig_install(arch)
        mk, ld = E_._make, G.load_policy

        def make(t):
            env, obs, cfg_d = mk(t)
            env._v06_standable = True
            if task.get('start', 'legacy') == 'robot':
                obs = C.apply_start(env, obs, 'robot')
            _CUR['env'] = env
            _CUR['rec'] = C.attach_recorder(env, 3.0)
            return env, obs, cfg_d

        def load(policy, cfg_d):
            if isinstance(policy, (tuple, list)) and len(policy) == 7 and policy[0] == 'v06b':      # V06-B 3-network composite
                sys.path.insert(0, str(HERE / 'b'))
                import b_common as B
                return B.load_b(policy, ld, cfg_d, lambda: _CUR['env'].episode.t)
            if S.is_spec(policy):
                lz, bz, bp = policy[1:4]
                base_model, vn = ld((bz, bp), cfg_d)
                base = S.FrozenBase.__new__(S.FrozenBase)
                base.model, base.vn = base_model, vn
                module = S.StartupModule(lz) if lz else None
                return S.Composite(base, module, lambda: _CUR['env'].episode.t, S.spec_k(policy)), vn
            return ld(policy, cfg_d)
        E_._make, G.load_policy = make, load
    return install


def run_episode(task):
    orig = VE._install
    VE._install = _patched_install(orig, task)
    _CUR.clear()
    try:
        row = V5.run_episode(task)
    finally:
        VE._install = orig
    row.update(C.st_row(_CUR.get('rec', {})))
    row['standable'] = float(bool(getattr(_CUR.get('env'), '_v06_standable', True)))
    row['start'] = task.get('start', 'legacy')
    row['stall'] = float(row.get('st_alt_steps_3s', 0.0) < 2)
    return row


def evaluate(policies, seeds, pool, start='legacy', cells=None, seconds_goal=32.0, seconds_seq=27.0):
    """policies {name: (policy spec, ref, vmax)} -> {name: {cell: [rows sorted by seed]}} on identical (cell, seed) physics.
    The sequence cell runs only for policies evaluated at 0.05 (it is target-independent)."""
    cells = cells or list(seeds)
    tasks = []
    for n, (pol, ref, v) in policies.items():
        for c in cells:
            case, mass, stress, kind = CELLS[c]
            if kind == 'sequence' and abs(v - V5.BASE_V) > 1e-12:
                continue
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, vmax=float(v), start=start, seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    rows = pool.map(run_episode, tasks, chunksize=1)
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed'])
                for c in cells if any(r['tag'] == n and r['cell'] == c for r in rows)} for n in policies}


def standable_only(res):
    """drop the (cell, seed) starts that cannot stand (identical for every policy; checked)."""
    bad = {(c, r['seed']) for by in res.values() for c, rows in by.items() for r in rows if r.get('standable', 1.0) < 0.5}
    out = {n: {c: [r for r in rows if (c, r['seed']) not in bad] for c, rows in by.items()} for n, by in res.items()}
    out = {n: {c: rows for c, rows in by.items() if rows} for n, by in out.items()}          # a cell can be empty at tiny n
    return out, sorted(bad)


def summarize(res, v_of):
    """res {name: {cell: rows}} -> {name: summary}: V05's summary (unsafe, impacts, walking, actuators) + startup means.
    v_of {name: vmax} (each policy's own target)."""
    out = {}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        for n, by in res.items():
            S_ = V5.summarize({V5.tkey(v_of[n]): {n: by}})[V5.tkey(v_of[n])][n]
            goal = [r for c, rows in by.items() if CELLS[c][3] == 'goal' for r in rows]
            for k in ST_KEYS + ['stall']:
                vals = [r[k] for r in goal if k in r and np.isfinite(r[k])]
                S_[k] = float(np.mean(vals)) if vals else float('nan')
            S_['n_goal'] = len(goal)
            S_['unsafe_stiffslow3'] = float(np.mean([S_.get(f'unsafe_{c}', float('nan')) for c in STIFFSLOW_CELLS]))
            out[n] = S_
    return out


def paired(res, a, b, key, cells=None, res_b=None):
    """CI of (a - b) on identical (cell, seed) episodes; res_b lets b come from another result set (other target)."""
    return V5.paired_cross(res, a, res_b if res_b is not None else res, b, key, cells)


def dev_score(st, lg):
    """RANKING ONLY (guards / gates use explicit thresholds): startup improvement on the robot protocol, minus safety on
    both protocols. st / lg: candidate summaries (robot / legacy)."""
    return (-0.1 * st['st_surge_mm_06'] - 0.5 * st['st_pitch_max'] - 0.3 * max(0.0, -st['st_pitch_min'] - 1.0) - 0.3 * st['st_roll_absmax']
            - 0.02 * st['st_rate_p_peak'] + 1.0 * st['first_step_success'] - 3.0 * st['st_stop2s'] - 4.0 * st['unsafe_goal']
            - 4.0 * lg['unsafe_goal'] - 2.0 * lg['unsafe_late'] - 10.0 * max(st['hard25_per_td'], lg['hard25_per_td']) - 2.0 * st['stall'])
