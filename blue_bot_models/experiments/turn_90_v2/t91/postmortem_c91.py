#!/usr/bin/env python3
"""C91 postmortem: c91_200k vs its step 0 c91_0k (SIMULATION ONLY; evaluation and replay only; nothing trains; T90_FINAL unread).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/postmortem_c91.py replay      # all T91_CONFIRM pairs, both controllers
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/postmortem_c91.py analyse
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/postmortem_c91.py videos
SOURCE: results/C91_confirmation.json kept only the summaries (the per-turn rows were not written), so the matched outcomes are
  RECONSTRUCTED by re-running the SAME T91_CONFIRM pairs (offset 0; +-90 n 30, 45 / 15 n 10 per cell, left and right) with the frozen
  checkpoints (runs/C91/checkpoints/c91_0k and c91_200k, hash-checked), the unchanged controller, the baseline hardware profile and the
  original scorer (cmp_scenarios.run_episode via t91_sim). The simulator is deterministic, so the reconstruction must reproduce the
  saved counts exactly (checked: 149 / 152 of 316, 34 gained, 37 lost; 45 / 15 deg per direction). No fresh development seeds are used.
MARKS per controller (t = 0 at the turn command): braking start (stand controller switches walking -> stopping), final touchdown (the
  last unloaded -> loaded transition of either foot before HOLD_HOME), HOLD_HOME entry, end of the scored 5 s hold, or the protective
  stop (time + reason).
OUTPUT results/postmortem_c91/: pairs.json (every matched pair, both controllers), changed.json (the 71 changed outcomes), summary.json,
  regression_45_15.json, REPORT.md, videos/<case>/ (MP4s + CSVs).
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402

OUT = C.RESULTS / 'postmortem_c91'
RUN = C.RUNS / 'C91'
CK = {'s0': 'c91_0k', 'c91': 'c91_200k'}
DT = 0.02
N5 = int(round(C.HOLD_S / DT))
JN = ('hip_roll', 'hip_pitch', 'knee', 'ankle')


def npz(role):
    return str(RUN / 'checkpoints' / f'{CK[role]}.actor.npz')


# ------------------------------------------------------------------------------------------------ tracer
def trace(role, cell, seed, angle_deg, post_hold_s=C.HOLD_S, keep_qpos=False):
    """official scoring (cmp_scenarios.run_episode, t91 controller) + per-tick Pi signals and simulator truth."""
    import cmp_scenarios as SC
    import cmp_sim as CS
    import t91_sim as M
    from sas_controller import I_GRAV, I_GYRO, I_Q
    C.assert_not_final(seed)
    spec = M.spec_for('C90', {})
    spec['policy'], spec['name'] = npz(role), CK[role]
    rows, box = [], {}
    base = CS.TurnPlant

    class P(base):
        def __init__(self, cell, seed):
            super().__init__(cell, seed)
            self._ys = None
            box['home'] = np.asarray(self.env.home_joint, float).copy()
            S0 = self.sim_state()
            box['ref'] = (S0['pitch'], S0['roll'])

        def yaw(self):
            self._ys = super().yaw()
            return self._ys

        def step(self, out):
            r = super().step(out)
            e, d = self.env, self.env.data
            S = self.sim_state()
            ctl = box['ctl']
            T = getattr(ctl, 'turn', None)
            o = np.asarray(self.obs, float)
            rel = out.get('heading_rel')
            q = np.asarray(d.qpos[e.qpos_idx], float)
            rows.append({'t': float(e.episode.t), 'status': ctl.status(), 'sas_mode': ctl.sas.mode,
                         'yaw_true': float(self.yaw_true), 'yaw_sensed': self._ys,
                         'h_cmd': (self.anchor + rel) if (rel is not None and self.anchor is not None) else float('nan'),
                         'h_steer_rel': float(T['h_plan'] + T.get('steer', 0.0)) if (T is not None and 'h_plan' in T) else float('nan'),
                         'gyro_pi': o[I_GYRO].copy(), 'grav_pi': o[I_GRAV].copy(), 'q_pi': o[I_Q] + box['home'],
                         'target': np.asarray(e.episode.target, float).copy(), 'applied': np.asarray(getattr(e, 'applied', e.episode.target), float).copy(),
                         'q_servo': q - np.asarray(e.servo.joint_offset, float), 'feet': S['feet_xy'].copy(), 'xy': S['xy'].copy(),
                         'load_l': S['load_l'], 'load_r': S['load_r'], 'loaded_thr': S['loaded_thr'], 'air_thr': S['air_thr'],
                         'tilt': math.hypot(S['pitch'] - box['ref'][0], S['roll'] - box['ref'][1]), 'body_w': float(np.linalg.norm(d.qvel[3:6])),
                         'new_step': bool(S['new_step']), 'qpos': d.qpos.copy() if keep_qpos else None})
            return r

    def mk(cand, walker=None):
        c = M.build(spec, walker)
        box['ctl'] = c
        return c
    old = CS.TurnPlant, SC.make_controller
    CS.TurnPlant, SC.make_controller = P, mk
    try:
        cand = {'name': spec['name'], 'kind': 'arc', 'radius': spec['radius'], 'policy': spec['policy'], 't90': spec['settings']}
        row = SC.run_episode(dict(cand=cand, cell=cell, seed=seed, angle_deg=angle_deg, post_hold_s=post_hold_s, sweep=abs(angle_deg) == 90.0),
                             trace=keep_qpos)
    finally:
        CS.TurnPlant, SC.make_controller = old
    plant = row.pop('plant', None)
    row.pop('trace', None)
    row['outcome'], row['hold_failed'] = C.outcome(row)
    return row, rows, plant


# ------------------------------------------------------------------------------------------------ per-run marks / metrics
def marks(row, rows, angle):
    sign = 1.0 if angle > 0 else -1.0
    i0 = next((i for i, r in enumerate(rows) if r['status'] != 'hold_home'), 0)
    t_cmd = rows[i0]['t'] - DT
    y0 = rows[i0 - 1]['yaw_true'] if i0 > 0 else rows[0]['yaw_true']
    ys0 = rows[i0 - 1]['yaw_sensed'] if i0 > 0 else rows[0]['yaw_sensed']
    h = np.array([math.degrees(sign * (r['yaw_true'] - y0)) for r in rows])
    hs = np.array([math.degrees(sign * (r['yaw_sensed'] - ys0)) for r in rows])
    i_b = next((i for i in range(i0 + 1, len(rows)) if rows[i]['sas_mode'] == 'stopping' and rows[i - 1]['sas_mode'] == 'walking'), None)
    i_h = next((i for i in range(i0 + 1, len(rows)) if rows[i]['status'] == 'hold_home'), None)
    ld = np.array([[r['load_l'] > r['loaded_thr'], r['load_r'] > r['loaded_thr']] for r in rows])
    td = [(i, k) for i in range(i0 + 1, len(rows)) for k in (0, 1) if ld[i, k] and not ld[i - 1, k]]
    lo = [(i, k) for i in range(i0 + 1, len(rows)) for k in (0, 1) if not ld[i, k] and ld[i - 1, k]]
    lim = i_h if i_h is not None else len(rows) - 1
    tds = [x for x in td if x[0] <= lim]
    i_td = tds[-1][0] if tds else None
    t = lambda i: None if i is None else rows[i]['t'] - t_cmd
    return {'i0': i0, 't_cmd': t_cmd, 'sign': sign, 'h': h, 'hs': hs, 'ld': ld, 'i_b': i_b, 'i_td': i_td, 'i_h': i_h, 'td': td, 'lo': lo,
            't_brake': t(i_b), 't_touchdown': t(i_td), 't_hold': t(i_h), 't_hold_end': None if i_h is None else t(i_h) + C.HOLD_S,
            't_stop': (row['unsafe_t'] - t_cmd) if row['unsafe'] and row.get('unsafe_t') is not None else None,
            'stop_reason': row['unsafe_reason'] if row['unsafe'] else None}


def rate(rows, i, sign, half=13):
    a, b = max(0, i - half), min(len(rows) - 1, i + half)
    return math.degrees(sign * (rows[b]['yaw_true'] - rows[a]['yaw_true'])) / max((b - a) * DT, 1e-9)


def run_metrics(row, rows, m, A):
    h = m['h']
    out = {k: m[k] for k in ('t_brake', 't_touchdown', 't_hold', 't_hold_end', 't_stop', 'stop_reason')}
    out.update(outcome=row['outcome'], hold_failed=row['hold_failed'], heading_err_deg=row['heading_err_deg'] * m['sign'] if row['heading_err_deg'] == row['heading_err_deg'] else None,
               turn_s=row['turn_s'], hold_foot_slide_mm=row['hold_foot_slide_mm'], hold_drift_mm=row['hold_drift_mm'], hold_yaw_drift_deg=row['hold_yaw_drift_deg'],
               hold_both_loaded=row['hold_both_loaded'], hold_tilt_deg=row['hold_tilt_deg'], end_err_mm=row.get('end_err_mm'), overshoot_deg=row['overshoot_deg'],
               clearance_radius_mm=row.get('clearance_radius_mm'))
    ib, it, ih = m['i_b'], m['i_td'], m['i_h']
    if ib is not None:
        out.update(err_at_brake_deg=h[ib] - A, sensed_err_at_brake_deg=m['hs'][ib] - A, rate_at_brake_dps=rate(rows, ib, m['sign']))
        if it is not None and it >= ib:
            out['turned_brake_to_touchdown_deg'] = h[it] - h[ib]
        if ih is not None:
            out['turned_brake_to_hold_deg'] = h[ih] - h[ib]
    if it is not None:
        out['err_at_touchdown_deg'] = h[it] - A
        if ih is not None:
            out['turned_touchdown_to_hold_deg'] = h[ih] - h[it]
        end = (ih + N5) if ih is not None else len(rows) - 1
        end = min(end, len(rows) - 1)
        F0 = rows[it]['feet']
        sl = [0.0, 0.0]
        for k in (0, 1):
            for i in range(it, end + 1):
                if not m['ld'][i, k]:
                    break                                       # this foot lifted: it is no longer the planted foot
                sl[k] = max(sl[k], 1000 * float(np.linalg.norm(rows[i]['feet'][k] - F0[k])))
        out.update(slide_from_touchdown_mm=max(sl), slide_from_touchdown_by_foot_mm=sl,
                   slide_touchdown_to_hold_mm=None if ih is None else max(1000 * float(np.linalg.norm(rows[i]['feet'] - F0, axis=1).max()) for i in range(it, ih + 1)),
                   torso_drift_from_touchdown_mm=max(1000 * float(np.linalg.norm(rows[i]['xy'] - rows[it]['xy'])) for i in range(it, end + 1)),
                   feet_at_touchdown=F0.tolist(), stance_width_mm=1000 * float(np.linalg.norm(F0[0] - F0[1])))
    if ih is not None:
        out['err_at_hold_deg'] = h[ih] - A
        out['hold_yaw_change_deg'] = h[min(ih + N5, len(h) - 1)] - h[ih]
        out['liftoffs_after_hold'] = sum(1 for (i, k) in m['lo'] if i > ih)
    return out


def decide(o):
    """the criterion that decided a failed run."""
    if o['outcome'] == 'stop':
        return f"stop:{o['stop_reason']}"
    if o['outcome'] == 'heading_miss':
        return 'heading_miss:' + ('undershoot' if (o['heading_err_deg'] or 0) < 0 else 'overshoot')
    if o['outcome'] == 'hold_fail':
        return 'hold_fail:' + '+'.join(o['hold_failed'])
    if o['outcome'] == 'no_hold':
        return 'no_hold'
    return o['outcome']


def phase_of(t, ms):
    """phase on the shared clock using the EARLIER of the two controllers' marks."""
    if t is None:
        return 'none'
    tb = min([m['t_brake'] for m in ms if m.get('t_brake') is not None], default=None)
    tt = min([m['t_touchdown'] for m in ms if m.get('t_touchdown') is not None], default=None)
    th = min([m['t_hold'] for m in ms if m.get('t_hold') is not None], default=None)
    if tb is None or t < tb:
        return 'before braking'
    if tt is None or t < tt:
        return 'slowing (braking -> touchdown)'
    if th is None or t < th:
        return 'touchdown -> hold entry'
    return 'hold'


def compare(ra, rb, ma, mb, A):
    """same-clock divergence of the two runs (a = step 0, b = c91)."""
    n = min(len(ra), len(rb))
    ta = lambda i: ra[i]['t'] - ma['t_cmd']
    first = lambda f: next((i for i in range(min(ma['i0'], mb['i0']), n) if f(i)), None)
    i_tgt = first(lambda i: np.degrees(np.abs(ra[i]['target'] - rb[i]['target'])).max() > 1.0)
    i_jnt = first(lambda i: np.degrees(np.abs(ra[i]['q_servo'] - rb[i]['q_servo'])).max() > 1.0)
    i_hd = first(lambda i: abs(ma['h'][i] - mb['h'][i]) > 1.0)
    i_xy = first(lambda i: 1000 * np.linalg.norm(ra[i]['xy'] - rb[i]['xy']) > 5.0)
    i_tl = first(lambda i: abs(ra[i]['tilt'] - rb[i]['tilt']) > 1.0)
    body = [x for x in (i_hd, i_xy, i_tl) if x is not None]
    i_body = min(body) if body else None
    T = lambda i: None if i is None else ta(i)
    jt = None
    if i_tgt is not None:
        dj = np.degrees(np.abs(ra[i_tgt]['target'] - rb[i_tgt]['target']))
        k = int(np.argmax(dj))
        jt = {'index': k, 'name': ('left_' if k < 4 else 'right_') + JN[k % 4], 'target_diff_deg': float(dj[k]),
              'track_err_s0_deg': float(np.degrees(ra[i_tgt]['target'][k] - ra[i_tgt]['q_servo'][k])),
              'track_err_c91_deg': float(np.degrees(rb[i_tgt]['target'][k] - rb[i_tgt]['q_servo'][k]))}
    ms = (ma, mb)
    if i_tgt is None and i_jnt is None and i_body is None:
        order = 'no divergence'
    elif i_body is not None and (i_tgt is None or i_body < i_tgt) and (i_jnt is None or i_body < i_jnt):
        order = 'body motion first'
    elif i_tgt is not None and (i_jnt is None or i_tgt < i_jnt - 1):
        order = 'servo target changed first'
    elif i_jnt is not None and (i_tgt is None or i_jnt < i_tgt - 1):
        order = 'joint moved with a similar target (lag / load)'
    else:
        order = 'target and joint within one tick (cannot separate)'
    return {'t_target_sep_1deg': T(i_tgt), 't_joint_sep_1deg': T(i_jnt), 't_heading_sep_1deg': T(i_hd), 't_torso_sep_5mm': T(i_xy),
            't_tilt_sep_1deg': T(i_tl), 't_body_sep': T(i_body), 'phase_body_sep': phase_of(T(i_body), ms),
            'phase_heading_sep': phase_of(T(i_hd), ms), 'phase_target_sep': phase_of(T(i_tgt), ms), 'joint_order': order, 'first_joint': jt}


def attribute(oa, ob, A):
    """which phase decided a changed heading / hold / stop outcome. a = the FAILED run, b = the successful run."""
    crit = decide(oa)
    if crit.startswith('stop'):
        return crit, phase_of(oa['t_stop'], [oa]), {}
    if crit.startswith('heading_miss') or crit.startswith('hold_fail'):
        parts = {}
        for name, key in (('before braking', 'err_at_brake_deg'), ('slowing (braking -> touchdown)', 'turned_brake_to_touchdown_deg'),
                          ('touchdown -> hold entry', 'turned_touchdown_to_hold_deg'), ('hold', 'hold_yaw_change_deg')):
            va, vb = oa.get(key), ob.get(key)
            if va is not None and vb is not None:
                parts[name] = va - vb
        if crit.startswith('heading_miss'):
            s = math.copysign(1.0, oa['heading_err_deg'] or 1.0)
            contrib = {k: v * s for k, v in parts.items() if k != 'hold'}       # how much each phase pushed the failed run further off
            if not contrib:
                return crit, 'unclear', parts
            ks = sorted(contrib, key=lambda k: -contrib[k])
            top = ks[0]
            if contrib[top] <= 0.5 or (len(ks) > 1 and contrib[ks[1]] >= 0.75 * contrib[top]):
                return crit, 'mixed', contrib
            return crit, top, contrib
        # hold fail: was the failing quantity already moving before HOLD_HOME?
        pre = oa.get('slide_touchdown_to_hold_mm')
        return crit, ('hold' if (pre is None or pre < 1.0) else 'mixed (slide began before hold entry)'), {'slide_touchdown_to_hold_mm': pre,
                                                                                                          'hold_foot_slide_mm': oa['hold_foot_slide_mm']}
    return crit, 'unclear', {}


# ------------------------------------------------------------------------------------------------ replay
def _pair(task):
    try:
        ra_row, ra, _ = trace('s0', task['cell'], task['seed'], task['angle_deg'])
        rb_row, rb, _ = trace('c91', task['cell'], task['seed'], task['angle_deg'])
        A = abs(task['angle_deg'])
        out = {**task, 'standable': ra_row['standable'], 'outcome_s0': ra_row['outcome'], 'outcome_c91': rb_row['outcome']}
        if not ra_row['standable'] or not ra or not rb:
            return out
        ma, mb = marks(ra_row, ra, task['angle_deg']), marks(rb_row, rb, task['angle_deg'])
        oa, ob = run_metrics(ra_row, ra, ma, A), run_metrics(rb_row, rb, mb, A)
        out.update(s0=oa, c91=ob, cmp=compare(ra, rb, ma, mb, A))
        if (oa['outcome'] == 'success') != (ob['outcome'] == 'success'):
            fail, ok = (oa, ob) if ob['outcome'] == 'success' else (ob, oa)
            crit, ph, parts = attribute(fail, ok, A)
            out['change'] = {'kind': 'gain' if ob['outcome'] == 'success' else 'loss', 'deciding_criterion': crit, 'deciding_phase': ph, 'parts': parts}
        return out
    except Exception as ex:
        import traceback
        return {**task, 'error': repr(ex), 'tb': traceback.format_exc()}


def check_hashes():
    for r in CK.values():
        for ext in ('.zip', '.actor.npz'):
            p = RUN / 'checkpoints' / (r + ext)
            assert p.exists(), p
    sel = json.loads((C.RESULTS / 'C91_selection.json').read_text())
    cand = json.loads((C.EXP / 'candidates' / 'C91' / 'C91.json').read_text())
    assert sel['chosen'] == CK['c91'] == cand['checkpoint']
    assert C.sha(RUN / 'checkpoints' / f"{CK['c91']}.actor.npz") == cand['sha256']['.actor.npz'], 'c91_200k changed since selection'
    return {r: {ext: C.sha(RUN / 'checkpoints' / (r + ext)) for ext in ('.zip', '.actor.npz')} for r in CK.values()}


def replay(workers):
    import multiprocessing as mp
    C.assert_blocks()
    C.assert_baseline_hardware()
    hashes = check_hashes()
    X = json.loads((C.RESULTS / 'C91_confirmation.json').read_text())
    assert X['block'] == 'T91_CONFIRM'
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * A) for A, n in ((90.0, 30), (45.0, 10), (15.0, 10)) for cl in C.CS.CELL_NAMES
             for s in C.seed_list('T91_CONFIRM', cl, n, 0) for sg in (+1, -1)]
    t0 = time.time()
    res = []
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_pair, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % 60 == 0:
                print(f'  {i + 1}/{len(tasks)} pairs, {time.time() - t0:.0f} s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'pairs.json').write_text(json.dumps({'source': 'deterministic re-run of the T91_CONFIRM pairs (offset 0) with the frozen checkpoints',
                                                'hashes': hashes, 'wall_s': time.time() - t0, 'pairs': res}, default=float))
    print('replayed', len(res), 'pairs in', round(time.time() - t0), 's; errors', sum('error' in r for r in res))


# ------------------------------------------------------------------------------------------------ analysis
def analyse():
    P = json.loads((OUT / 'pairs.json').read_text())['pairs']
    X = json.loads((C.RESULTS / 'C91_confirmation.json').read_text())
    ok = [p for p in P if 'error' not in p and p['standable']]
    rep = {}
    for A in (90, 45, 15):
        for d, sg in (('left', 1), ('right', -1)):
            rr = [p for p in ok if p['angle_deg'] == sg * A]
            rep[f'{A}_{d}'] = {'n': len(rr), 's0': sum(p['outcome_s0'] == 'success' for p in rr), 'c91': sum(p['outcome_c91'] == 'success' for p in rr),
                               'saved_s0': X['step0'][str(A)][d]['success'], 'saved_c91': X['trained'][str(A)][d]['success'],
                               'saved_n': X['step0'][str(A)][d]['n']}
    p90 = [p for p in ok if abs(p['angle_deg']) == 90]
    gains = [p for p in p90 if p.get('change', {}).get('kind') == 'gain']
    losses = [p for p in p90 if p.get('change', {}).get('kind') == 'loss']
    repro = {'per_angle_direction': rep, 'n90': len(p90), 'gains': len(gains), 'losses': len(losses),
             'saved': X['paired_90'], 'exact': len(p90) == X['paired_90']['n'] and len(gains) == X['paired_90']['step0_fail_trained_success']
             and len(losses) == X['paired_90']['step0_success_trained_fail'] and all(v['s0'] == v['saved_s0'] and v['c91'] == v['saved_c91'] and v['n'] == v['saved_n'] for v in rep.values())}

    def table(items, key):
        t = {}
        for p in items:
            d = 'left' if p['angle_deg'] > 0 else 'right'
            k = key(p)
            t.setdefault(k, {'left': 0, 'right': 0, 'total': 0})
            t[k][d] += 1
            t[k]['total'] += 1
        return dict(sorted(t.items(), key=lambda kv: -kv[1]['total']))
    crit = lambda p: p['change']['deciding_criterion'].split(':')[0] + (':' + p['change']['deciding_criterion'].split(':')[1].split('+')[0] if ':' in p['change']['deciding_criterion'] else '')
    summ = {'reproduction': repro}
    for name, items in (('gains', gains), ('losses', losses)):
        summ[name] = {'n': len(items), 'by_direction': {d: sum((p['angle_deg'] > 0) == (d == 'left') for p in items) for d in ('left', 'right')},
                      'deciding_criterion': table(items, crit), 'deciding_phase': table(items, lambda p: p['change']['deciding_phase']),
                      'criterion_x_phase': table(items, lambda p: f"{crit(p)} | {p['change']['deciding_phase']}"),
                      'first_body_divergence_phase': table(items, lambda p: p['cmp']['phase_body_sep']),
                      'first_heading_divergence_phase': table(items, lambda p: p['cmp']['phase_heading_sep']),
                      'joint_order': table(items, lambda p: p['cmp']['joint_order']),
                      'first_joint': table(items, lambda p: (p['cmp']['first_joint'] or {}).get('name', 'none')),
                      'outcome_transition': table(items, lambda p: f"{p['outcome_s0']} -> {p['outcome_c91']}")}

    def med(items, role, key):
        v = [p[role].get(key) for p in items if p.get(role) and p[role].get(key) is not None]
        return None if not v else {'median': float(np.median(v)), 'p10': float(np.percentile(v, 10)), 'p90': float(np.percentile(v, 90)), 'n': len(v)}
    keys = ('err_at_brake_deg', 'sensed_err_at_brake_deg', 'rate_at_brake_dps', 'turned_brake_to_touchdown_deg', 'turned_touchdown_to_hold_deg',
            'turned_brake_to_hold_deg', 'err_at_hold_deg', 'heading_err_deg', 't_brake', 't_touchdown', 't_hold', 'slide_from_touchdown_mm',
            'slide_touchdown_to_hold_mm', 'hold_foot_slide_mm', 'torso_drift_from_touchdown_mm', 'hold_drift_mm', 'stance_width_mm', 't_stop')
    summ['metrics'] = {grp: {role: {k: med(items, role, k) for k in keys} for role in ('s0', 'c91')}
                       for grp, items in (('gains', gains), ('losses', losses), ('all_90', p90),
                                          ('unchanged_both_success', [p for p in p90 if p['outcome_s0'] == p['outcome_c91'] == 'success']))}
    # heading misses split into undershoot / overshoot for both controllers over all +-90 pairs
    um = {}
    for role in ('s0', 'c91'):
        for d, sg in (('left', 1), ('right', -1)):
            rr = [p[role] for p in p90 if p['angle_deg'] == sg * 90 and p.get(role)]
            um[f'{role}_{d}'] = {'undershoot_miss': sum(o['outcome'] == 'heading_miss' and (o['heading_err_deg'] or 0) < 0 for o in rr),
                                 'overshoot_miss': sum(o['outcome'] == 'heading_miss' and (o['heading_err_deg'] or 0) > 0 for o in rr),
                                 'hold_fail': sum(o['outcome'] == 'hold_fail' for o in rr), 'stop': sum(o['outcome'] == 'stop' for o in rr),
                                 'success': sum(o['outcome'] == 'success' for o in rr), 'n': len(rr)}
    summ['outcomes_by_direction_90'] = um
    # matched differences on changed pairs: how the failing run differs from the successful one
    def dif(items, key):
        v = [(p['c91'].get(key), p['s0'].get(key)) for p in items if p.get('c91') and p.get('s0')]
        v = [a - b for a, b in v if a is not None and b is not None]
        return None if not v else {'median_c91_minus_s0': float(np.median(v)), 'n': len(v)}
    summ['paired_differences_c91_minus_s0'] = {grp: {k: dif(items, k) for k in keys} for grp, items in (('gains', gains), ('losses', losses))}
    changed = [{k: p[k] for k in ('cell', 'seed', 'angle_deg', 'outcome_s0', 'outcome_c91', 'change', 'cmp')} |
               {'s0': {k: v for k, v in p['s0'].items() if k != 'feet_at_touchdown'}, 'c91': {k: v for k, v in p['c91'].items() if k != 'feet_at_touchdown'}}
               for p in gains + losses]
    for c, p in zip(changed, gains + losses):
        if p['s0'].get('feet_at_touchdown') and p['c91'].get('feet_at_touchdown'):
            c['touchdown_placement_diff_mm'] = [1000 * float(np.linalg.norm(np.array(p['c91']['feet_at_touchdown'][k]) - np.array(p['s0']['feet_at_touchdown'][k]))) for k in (0, 1)]
    (OUT / 'changed.json').write_text(json.dumps(changed, indent=1, default=float))
    summ['regression_45_15'] = regression(X)
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    (OUT / 'regression_45_15.json').write_text(json.dumps(summ['regression_45_15'], indent=1, default=float))
    return summ


def regression(X):
    """the implemented confirmation rule: regression_45_15_ok = all(trained[A]['both'].success_rate >= step0[A]['both'].success_rate
    - reg_success_tol for A in (45, 15)); POOLED over left and right; no stop criterion at 45 / 15 in the confirmation."""
    import t91_settings as S
    tol = S.CONFIRM['reg_success_tol']
    rows = []
    for A in ('45', '15'):
        for d in ('left', 'right', 'both'):
            a, b = X['step0'][A][d], X['trained'][A][d]
            thr = a['success_rate'] - tol
            rows.append({'angle': int(A), 'direction': d if d != 'both' else 'pooled L+R (the tested value)', 'metric': 'success rate',
                         'step0': f"{a['success']}/{a['n']} = {a['success_rate']:.3f}", 'c91': f"{b['success']}/{b['n']} = {b['success_rate']:.3f}",
                         'denominator': a['n'], 'threshold': f">= {a['success_rate']:.3f} - {tol} = {thr:.3f}" if d == 'both' else 'not tested separately',
                         'pass': (b['success_rate'] >= thr - 1e-12) if d == 'both' else None,
                         'stops_step0_c91': (a['stops'], b['stops']), 'misses_step0_c91': (a['heading_miss'], b['heading_miss']),
                         'hold_fails_step0_c91': (a['hold_fail'], b['hold_fail'])})
    return {'rule': "regression_45_15_ok = all(trained[A]['both']['success_rate'] >= step0[A]['both']['success_rate'] - 0.05 - 1e-12 for A in ('45','15'))",
            'tol': tol, 'rows': rows, 'failed': [r for r in rows if r['pass'] is False]}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['replay', 'analyse', 'pick', 'videos'])
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    if a.mode == 'replay':
        replay(a.workers)
    elif a.mode == 'analyse':
        s = analyse()
        print(json.dumps({k: s[k] for k in ('reproduction',)}, indent=1, default=float))
        for g in ('gains', 'losses'):
            print(g, json.dumps({k: s[g][k] for k in ('n', 'by_direction', 'deciding_criterion', 'deciding_phase', 'first_body_divergence_phase', 'joint_order')}, default=float))
    elif a.mode == 'pick':
        pick()
    else:
        import postmortem_video as V
        V.main()



# ------------------------------------------------------------------------------------------------ video case choice
def watch_time(case):
    """the decisive divergence: on the shared clock, the first time after the earlier braking start when the heading difference
    (C91 - step 0) has changed by > 0.5 deg from its value at braking; falls back to the first body divergence."""
    ra_row, ra, _ = trace('s0', case['cell'], case['seed'], case['angle_deg'])
    rb_row, rb, _ = trace('c91', case['cell'], case['seed'], case['angle_deg'])
    ma, mb = marks(ra_row, ra, case['angle_deg']), marks(rb_row, rb, case['angle_deg'])
    ib = min(x for x in (ma['i_b'], mb['i_b']) if x is not None)
    n = min(len(ra), len(rb))
    d = mb['h'][:n] - ma['h'][:n]
    i = next((k for k in range(ib, n) if abs(d[k] - d[ib]) > 0.5), None)
    t = (ra[i]['t'] - ma['t_cmd']) if i is not None else case['cmp']['t_body_sep']
    return t, float(d[ib]), (float(d[i]) if i is not None else None), ra[ib]['t'] - ma['t_cmd']


def pick():
    ch = json.loads((OUT / 'changed.json').read_text())
    want = [('gain_left', 'gain', 1, 'heading_miss:undershoot', 'slowing (braking -> touchdown)'),
            ('gain_right', 'gain', -1, 'heading_miss:undershoot', 'slowing (braking -> touchdown)'),
            ('loss_left', 'loss', 1, 'heading_miss:undershoot', 'slowing (braking -> touchdown)'),
            ('loss_right', 'loss', -1, 'heading_miss:overshoot', 'slowing (braking -> touchdown)')]
    cases = []
    for name, kind, sg, crit, ph in want:
        pool = [c for c in ch if c['change']['kind'] == kind and (c['angle_deg'] > 0) == (sg > 0) and c['change']['deciding_criterion'] == crit
                and c['change']['deciding_phase'] == ph]
        if not pool:
            continue
        dv = [c['c91']['heading_err_deg'] - c['s0']['heading_err_deg'] for c in pool]
        medv = float(np.median(dv))
        c = min(pool, key=lambda c: (abs((c['c91']['heading_err_deg'] - c['s0']['heading_err_deg']) - medv), c['seed']))
        tw, d_b, d_w, tb = watch_time(c)
        cases.append({'name': name, 'pattern': f'{kind}: {crit} decided in {ph}', 'pattern_size': len(pool), 'cell': c['cell'], 'seed': c['seed'],
                      'angle_deg': c['angle_deg'], 'outcome_s0': c['outcome_s0'], 'outcome_c91': c['outcome_c91'], 'watch_t': tw, 'first_brake_t': tb,
                      'heading_diff_at_brake_deg': d_b, 'heading_diff_at_watch_deg': d_w, 'first_joint': c['cmp']['first_joint'],
                      't_body_sep': c['cmp']['t_body_sep'], 'joint_order': c['cmp']['joint_order'],
                      's0': {k: c['s0'].get(k) for k in ('heading_err_deg', 'err_at_brake_deg', 'rate_at_brake_dps', 'turned_brake_to_touchdown_deg', 'turned_touchdown_to_hold_deg', 't_brake', 't_touchdown', 't_hold')},
                      'c91': {k: c['c91'].get(k) for k in ('heading_err_deg', 'err_at_brake_deg', 'rate_at_brake_dps', 'turned_brake_to_touchdown_deg', 'turned_touchdown_to_hold_deg', 't_brake', 't_touchdown', 't_hold')}})
    (OUT / 'video_cases.json').write_text(json.dumps(cases, indent=1, default=float))
    for c in cases:
        print(c['name'], c['cell'], c['seed'], c['angle_deg'], c['outcome_s0'], '->', c['outcome_c91'], 'watch', round(c['watch_t'], 2), 'brake', round(c['first_brake_t'], 2),
              'dH at brake', round(c['heading_diff_at_brake_deg'], 2), 'at watch', c['heading_diff_at_watch_deg'], c['s0'], c['c91'])
    return cases


if __name__ == '__main__':
    main()
