"""turn_90_v1 shared pieces (SIMULATION ONLY; never talks to the robot).

THE COMMAND: turn_left(90) / turn_right(90) from a settled HOLD_HOME, finish facing the requested heading, then stand still in
HOLD_HOME until a fresh motion command arrives.

PLANT, SCORER, CONTROLLERS: turn_compare_v1's, imported read-only (cmp_sim.TurnPlant = turn_in_place_v1's plant with the six
grip / servo cells and every protective stop rule; cmp_scenarios.run_episode = the one episode runner and scorer; the A1 / B2 / C2
candidates exactly as registered in turn_compare_v1/candidates/). Nothing under turn_compare_v1 is written.

SEED BLOCKS (new; every earlier block ends below 400M - cmp 300-303.1M, ARC_TRAIN 310-400M, older < 104M):
    T90_DEV      baseline diagnostics, video cases, controller probes, step-zero checks          500.0M
    T90_SELECT   training gates and checkpoint selection                                          501.0M
    T90_FINAL    the locked comparison after BOTH new checkpoints are fixed (nothing reads it)    502.0M
    T90_TRAIN    training episodes                                                                510.0M - 600.0M
  seed = block + 1000 x cell index + offset; T90_DEV offsets are booked in results/dev_seed_ledger.json (no reuse across purposes).

SUCCESS (one episode, simulator ground truth): standable start, no protective stop, reached HOLD_HOME, |final heading - target|
<= 3 deg, and the 5 s stillness check on that same episode passes every turn_in_place_v1 T6 limit applied to the episode:
yaw drift <= 0.5 deg, torso drift <= 5 mm, foot slide <= 3 mm, both feet loaded >= 99 % of the hold, no lift-off, mean tilt change
<= 3 deg, stayed in HOLD_HOME and no extra motion start. Protective stops count as failures; non-standable starts are excluded
(and counted). time_to_qualified_s = turn time (command -> HOLD_HOME) + the 5 s hold.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                            # experiments/turn_90_v1
PKG = EXP.parents[1]
CMPX = PKG / 'experiments' / 'turn_compare_v1'
CMP = CMPX / 'cmp'
for _p in (str(CMP), str(CMP / 'phase2'), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cmp_sim as CS  # noqa: E402

RESULTS = EXP / 'results'
SEEDS = {'T90_DEV': 500_000_000, 'T90_SELECT': 501_000_000, 'T90_FINAL': 502_000_000, 'T90_TRAIN': 510_000_000}
TRAIN_SPAN = 90_000_000
BLOCK_SPAN = 6 * 1000                                         # 6 cells x 1000 offsets
OLDER_END = 400_000_000
LEDGER = RESULTS / 'dev_seed_ledger.json'
ANGLE = 90.0
HEAD_TOL_DEG = 3.0
HOLD_S = 5.0
HOLD_LIM = dict(yaw=0.5, drift=5.0, slide=3.0, loaded=0.99, liftoffs=0, tilt=3.0)
PARENTS = {'A1': CMPX / 'candidates' / 'A1', 'B2': CMPX / 'candidates' / 'B2', 'C2': CMPX / 'candidates' / 'C2'}


def seed_list(block, cell, n, offset=0):
    assert 0 <= offset and offset + n <= 1000, (offset, n)
    base = SEEDS[block] + 1000 * CS.CELL_NAMES.index(cell) + offset
    return list(range(base, base + n))


def assert_blocks():
    """every new block is disjoint from the others and from everything used before turn_90_v1."""
    b = {k: (v, v + (TRAIN_SPAN if k == 'T90_TRAIN' else BLOCK_SPAN)) for k, v in SEEDS.items()}
    b['older (all earlier experiments)'] = (0, OLDER_END)
    ks = list(b)
    for i, x in enumerate(ks):
        for y in ks[i + 1:]:
            assert b[x][1] <= b[y][0] or b[y][1] <= b[x][0], f'seed blocks overlap: {x} {b[x]} / {y} {b[y]}'
    return b


def book_dev(what, offset, n, cands, angles):
    """T90_DEV bookkeeping: an offset range is used for ONE purpose (re-running the same purpose is allowed)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = json.loads(LEDGER.read_text()) if LEDGER.exists() else {'block': 'T90_DEV', 'uses': []}
    for u in L['uses']:
        overlap = not (offset + n <= u['offset'] or u['offset'] + u['n_per_cell'] <= offset)
        assert not overlap or u['what'] == what, f"T90_DEV offsets {offset}+{n} already used for {u['what']!r}"
    L['uses'].append({'what': what, 'offset': offset, 'n_per_cell': n, 'cands': list(cands), 'angles_deg': list(angles),
                      'time': time.strftime('%Y-%m-%dT%H:%M:%S')})
    LEDGER.write_text(json.dumps(L, indent=1))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------------- candidates
def cand(name, cand_root=None):
    """A1 / B2 / C2 (turn_compare_v1 registry, read-only), or a turn_90_v1 candidate registered in candidates/<name>/<name>.json."""
    import cmp_candidates as CC
    import controllers_v2  # noqa: F401  (Phase 2 dispatch for B2 / C2)
    import t90_dispatch  # noqa: F401  (turn_90_v1 dispatch for 't90' candidates)
    rec = Path(cand_root or (EXP / 'candidates')) / name / f'{name}.json'
    if rec.exists():
        d = json.loads(rec.read_text())
        c = {'name': name, 'kind': d['kind'], 'policy': str(rec.parent / d['policy']), 't90': d['t90'], 'label': d.get('label', name)}
        if d['kind'] == 'arc':
            c['radius'] = float(d['radius_m'])
        return c
    return CC.get(name)


def with_t90(c, settings, name=None, policy=None):
    """candidate c driven by the turn_90_v1 controller with these settings ({'arc','sas','pivot','t90'} dicts)."""
    import copy
    import t90_dispatch  # noqa: F401
    c = copy.deepcopy(c)
    c['t90'] = copy.deepcopy(settings)
    c.pop('v2', None)
    if name:
        c['name'] = name
    if policy is not None:
        c['policy'] = policy
    return c


# ---------------------------------------------------------------------- success metric
def hold_checks(r):
    L = HOLD_LIM
    return {'yaw': abs(r['hold_yaw_drift_deg']) <= L['yaw'], 'drift': r['hold_drift_mm'] <= L['drift'], 'slide': r['hold_foot_slide_mm'] <= L['slide'],
            'loaded': r['hold_both_loaded'] >= L['loaded'], 'liftoff': r['hold_liftoffs'] <= L['liftoffs'], 'tilt': r['hold_tilt_deg'] <= L['tilt'],
            'stayed': bool(r['stayed_hold']) and r.get('motion_starts', 1) <= 1}


def outcome(r, A=None):
    """-> one of: excluded, error, stop, no_hold, heading_miss, hold_fail, success (+ the failed hold limits)."""
    if 'error' in r:
        return 'error', []
    if not r.get('standable', True):
        return 'excluded', []
    if r['unsafe']:
        return 'stop', []
    if not r['reached_hold']:
        return 'no_hold', []
    if not abs(r['heading_err_deg']) <= HEAD_TOL_DEG:
        return 'heading_miss', []
    hc = hold_checks(r)
    bad = [k for k, v in hc.items() if not v]
    return ('hold_fail', bad) if bad else ('success', [])


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _q(x, q):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.percentile(x, q)) if x else float('nan')


def summarise(rows):
    """per-direction table for one candidate at one angle (rows of one candidate / angle)."""
    out = {}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if 'error' not in r and (d == 'both' or r['direction'] == d)]
        sc = [r for r in rr if r.get('standable', True)]
        oc = [outcome(r) for r in sc]
        n = len(sc)
        k = sum(o == 'success' for o, _ in oc)
        held = [r for r in sc if r['reached_hold'] and not r['unsafe']]
        succ = [r for r, (o, _) in zip(sc, oc) if o == 'success']
        stops = [r for r in sc if r['unsafe']]
        reasons = {}
        for r in stops:
            reasons[r['unsafe_reason']] = reasons.get(r['unsafe_reason'], 0) + 1
        hold_bad = {}
        for o, b in oc:
            for x in b:
                hold_bad[x] = hold_bad.get(x, 0) + 1
        s = {'n': n, 'excluded_not_standable': sum(1 for r in rr if not r.get('standable', True)),
             'errors': sum(1 for r in rows if 'error' in r and (d == 'both' or r.get('direction') == d)),
             'success': k, 'success_rate': k / n if n else float('nan'), 'success_ci95': wilson(k, n),
             'stops': len(stops), 'stop_rate': len(stops) / n if n else float('nan'), 'stop_reasons': reasons,
             'no_hold': sum(o == 'no_hold' for o, _ in oc), 'heading_miss': sum(o == 'heading_miss' for o, _ in oc),
             'hold_fail': sum(o == 'hold_fail' for o, _ in oc), 'hold_fail_limits': hold_bad,
             'reached_hold_within_3deg': sum(1 for r in held if abs(r['heading_err_deg']) <= HEAD_TOL_DEG),
             'heading_err_median_deg': _q([r['heading_err_deg'] for r in held], 50),
             'heading_abs_err_p95_deg': _q([abs(r['heading_err_deg']) for r in held], 95),
             'turn_s_median': _q([r['turn_s'] for r in held], 50), 'turn_s_p95': _q([r['turn_s'] for r in held], 95),
             'time_to_qualified_s_median': _q([r['turn_s'] + HOLD_S for r in succ], 50),
             'time_to_qualified_s_p95': _q([r['turn_s'] + HOLD_S for r in succ], 95),
             'overshoot_p95_deg': _q([r['overshoot_deg'] for r in held], 95),
             'slip_turn_mm_median': _q([r['slip_turn_mm'] for r in held], 50), 'slip_turn_mm_p95': _q([r['slip_turn_mm'] for r in held], 95),
             'footprint_err_p95_mm': _q([r['footprint_err_mm'] for r in held], 95),
             'hold_foot_slide_p95_mm': _q([r['hold_foot_slide_mm'] for r in held], 95),
             'swept_area_cm2_median': _q([r.get('swept_area_cm2') for r in held], 50),
             'swept_area_cm2_p95': _q([r.get('swept_area_cm2') for r in held], 95),
             'clearance_radius_p95_mm': _q([r.get('clearance_radius_mm') for r in held], 95),
             'max_dist_p95_mm': _q([r['max_dist_mm'] for r in held], 95)}
        if rr and rr[0]['kind'] == 'arc':
            s.update(end_err_mm_median=_q([r['end_err_mm'] for r in held], 50), end_err_mm_p95=_q([r['end_err_mm'] for r in held], 95),
                     arc_dev_p95_mm=_q([r['arc_dev_max_mm'] for r in held], 95))
        out[d] = s
    return out


# ---------------------------------------------------------------------- traced episodes (read-only recorder, as motion_trace)
PHASES = ('start', 'sustain', 'brake', 'hold')


def traced_episode(task):
    """run_episode UNCHANGED with a recorder that only reads state after each tick (motion_trace's method) -> (row, rows)."""
    import cmp_scenarios as SC
    import motion_trace as MT
    rec = MT.Recorder()
    base_plant, base_mk = CS.TurnPlant, SC.make_controller
    extra = []

    class RecPlant(base_plant):
        def step(self, out):
            r = super().step(out)
            rec.capture(self, out)
            T = getattr(rec.ctl, 'turn', None)
            extra.append({'n_step': int(T['n']) if (T is not None and 'n' in T) else -1,
                          'stroke': float(T['stroke']) if (T is not None and 'stroke' in T) else float('nan'),
                          'qvel_yaw': float(self.env.data.qvel[5])})
            return r
    CS.TurnPlant = RecPlant
    SC.make_controller = lambda c, walker=None: rec.set_ctl(base_mk(c, walker))
    try:
        row = SC.run_episode(task, trace=False)
    finally:
        CS.TurnPlant, SC.make_controller = base_plant, base_mk
    for r, x in zip(rec.rows, extra):
        r.update(x)
    return row, rec.rows


def _rate(rows, i, half=13):
    """rotation rate (deg/s, true yaw) at tick i averaged over one gait cycle: central difference over +-13 ticks (+-0.26 s; the gait
    period is 0.51 s, so the within-step yaw wobble averages out)."""
    a, b = max(0, i - half), min(len(rows) - 1, i + half)
    if b <= a:
        return float('nan')
    return math.degrees(rows[b]['yaw'] - rows[a]['yaw']) / (rows[b]['t'] - rows[a]['t'])


def phase_marks(row, rows, cand):
    """tick indices of: command, end of the start window, braking start, settle start, HOLD_HOME (None if not reached)."""
    st = [r['status'] for r in rows]
    i0 = next((i for i, s in enumerate(st) if s != 'hold_home'), 0)
    t0 = rows[i0]['t']
    m = {'i0': i0, 't0': t0}
    if cand['kind'] == 'arc':
        m['i_start_end'] = next((i for i in range(i0, len(rows)) if rows[i]['t'] - t0 >= 1.0), None)      # the trained 1 s walking ramp
        m['i_brake'] = next((i for i in range(i0 + 1, len(rows)) if rows[i]['sas_mode'] == 'stopping' and rows[i - 1]['sas_mode'] == 'walking'), None)
        m['i_settle'] = None
    else:
        # start = the first compact step (pivot 1 + its return step); brake = the final approach: the first step whose stroke is below
        # the maximum (the strokes shrink near the target: "slow down near the target"), through the settle
        smax = (cand.get('t90', {}) or {}).get('pivot', {}).get('stroke_max_m') or cand.get('v2', {}).get('pivot', {}).get('stroke_max_m') or 0.022
        m['i_start_end'] = next((i for i in range(i0, len(rows)) if rows[i]['n_step'] >= 2), None)
        m['i_brake'] = next((i for i in range(i0, len(rows)) if rows[i]['sub'] == 'pivot' and rows[i]['n_step'] >= 1 and
                             abs(rows[i]['stroke']) < smax - 1e-6), None)
        m['i_settle'] = next((i for i in range(i0, len(rows)) if rows[i]['sub'] == 'settle'), None)
        if m['i_brake'] is None or (m['i_settle'] is not None and m['i_settle'] < m['i_brake']):
            m['i_brake'] = m['i_settle']
    m['i_hold'] = next((i for i in range(i0 + 1, len(rows)) if rows[i]['status'] == 'hold_home'), None)
    return m


def phase_at(m, i):
    if m['i_hold'] is not None and i >= m['i_hold']:
        return 'hold'
    if m['i_brake'] is not None and i >= m['i_brake']:
        return 'brake'
    if m['i_start_end'] is None or i < m['i_start_end']:
        return 'start'
    return 'sustain'


def diagnose(task):
    """one traced episode -> scored row + where it first went wrong + heading / rotation rate at braking and at HOLD_HOME.
    FIRST WRONG (failures only):
      stop          the phase where the run of warning signals leading into the protective stop begins (motion_trace.analyse)
      no_hold       the phase the turn was in when it timed out
      heading_miss  'sustain' if the heading was already > 3 deg off the target when braking began and braking did not bring it within
                    3 deg (rotation not delivered / not measured while turning); 'brake' if it was within 3 deg (or on the other side
                    of the target) when braking began and braking / settling moved it out
      hold_fail     'hold'"""
    import motion_trace as MT
    cand = task['cand']
    row, rows = traced_episode(task)
    keep = {k: v for k, v in row.items() if k not in ('trace', 'plant', 'sweep_mask', 'start', 'events')}
    if not rows:
        return {**keep, 'outcome': outcome(row)[0]}
    A = MT.analyse(row, rows)
    m = phase_marks(row, rows, cand)
    y0 = rows[m['i0']]['yaw']
    sign = 1.0 if row['angle_deg'] > 0 else -1.0
    tgt = abs(row['angle_deg'])

    def at(i):
        if i is None:
            return None
        return {'t': rows[i]['t'] - m['t0'], 'heading_deg': sign * math.degrees(rows[i]['yaw'] - y0), 'rate_dps': sign * _rate(rows, i),
                'err_deg': sign * math.degrees(rows[i]['yaw'] - y0) - tgt}
    o, bad = outcome(row)
    first = None
    if o == 'stop':
        cs = A.get('cascade_start_t')
        i_c = next((i for i in range(m['i0'], len(rows)) if rows[i]['t'] - m['t0'] >= (cs if cs is not None else 1e9) - 1e-9), len(rows) - 1)
        first = {'phase': phase_at(m, i_c), 't': rows[i_c]['t'] - m['t0'], 'signal': (A['first_trouble'] or {}).get('signal', 'none before the stop'),
                 'where': (A['first_trouble'] or {}).get('where', ''), 'stop_phase': phase_at(m, len(rows) - 1), 'reason': row['unsafe_reason']}
    elif o == 'no_hold':
        first = {'phase': phase_at(m, len(rows) - 1), 'signal': 'timeout'}
    elif o == 'heading_miss':
        b = at(m['i_brake'])
        eh = row['heading_err_deg'] * sign
        if b is not None and abs(b['err_deg']) > HEAD_TOL_DEG and (b['err_deg'] * eh > 0):
            first = {'phase': 'sustain', 'signal': f"heading {b['err_deg']:+.1f} deg off when braking began, {eh:+.1f} at HOLD_HOME"}
        else:
            first = {'phase': 'brake', 'signal': f"heading {b['err_deg'] if b else float('nan'):+.1f} deg when braking began, {eh:+.1f} at HOLD_HOME"}
    elif o == 'hold_fail':
        first = {'phase': 'hold', 'signal': 'hold limits: ' + ', '.join(bad)}
    # tracking error split per phase (dead time = final target - received target; lag = received - servo angle), hip roll / worst joint
    seg = {}
    for ph in PHASES:
        idx = [i for i in range(m['i0'], len(rows)) if phase_at(m, i) == ph]
        if not idx:
            continue
        te = np.array([np.abs(rows[i]['target'] - rows[i]['q_servo']) for i in idx])
        lag = np.array([np.abs(rows[i]['applied'] - rows[i]['q_servo']) for i in idx])
        dead = np.array([np.abs(rows[i]['target'] - rows[i]['applied']) for i in idx])
        seg[ph] = {'s': len(idx) * 0.02, 'track_err_max_deg': float(te.max()), 'lag_max_deg': float(lag.max()), 'dead_max_deg': float(dead.max()),
                   'worst_joint': int(np.unravel_index(np.argmax(te), te.shape)[1]), 'tilt_max_deg': max(rows[i]['tilt_deg'] for i in idx),
                   'rate_max_dps': max(abs(_rate(rows, i)) for i in idx[::5])}
    marks = {'brake': at(m['i_brake']), 'settle': at(m['i_settle']), 'hold': at(m['i_hold'])}
    if cand['kind'] == 'pivot' and m['i_hold'] is not None:
        steps = max((r['n_step'] for r in rows), default=0)
        keep['pivot_steps'] = steps
    # coarse heading-vs-time series for plots (every 0.1 s)
    hs = [(rows[i]['t'] - m['t0'], sign * math.degrees(rows[i]['yaw'] - y0)) for i in range(m['i0'], len(rows), 5)]
    return {**keep, 'outcome': o, 'hold_failed_limits': bad, 'first_wrong': first, 'marks': marks, 'phase_tracking': seg,
            'trouble_watch': A['trouble'][:4], 'heading_series': hs}
