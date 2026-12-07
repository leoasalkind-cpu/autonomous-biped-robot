#!/usr/bin/env python3
"""Early turning at +-90 deg on the 30 cm arc: the 8 cm heading lead, an odometry overestimate, or both?
SIMULATION ONLY; evaluation only; nothing trains; T90_FINAL unread. Rule: results/lead_odo_probe/decision_rule.json (frozen first).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/lead_odo_probe.py integrity   # BASE == radius_probe R30; CAL(1,0) == BASE
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/lead_odo_probe.py calibrate   # step 1 + fit, fresh T91_DEV offset 880
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/lead_odo_probe.py run         # step 2-3, fresh T91_DEV offset 900
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/lead_odo_probe.py plot | videos
VERSIONS (all: c91_0k + turn_90_v2 C90 arc controller at 0.30 m + multi-step correction; walking speed, braking, correction, limits fixed)
  BASE  lead_m 0.08, heading plan on the raw odometry (= radius_probe R30)
  LEAD  lead_m 0.03 (the earlier lookahead probe's 30 mm)
  CAL   lead_m 0.08, heading plan on s_cal = max(0, a s + b) (a, b frozen in calibration.json); braking / policy keep raw odometry
  BOTH  lead_m 0.03 + s_cal
The calibration enters through the existing lead_m parameter, re-set each tick to lead0 + s_cal - s, so h_plan = (s_cal + lead0) / R
exactly; no frozen file is edited (an idempotent per-process wrapper on the turn_90_v2 arc class, active only when the spec carries
odo_cal_a / odo_cal_b).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import corr_probe as CP  # noqa: E402
import corr_onestep as O  # noqa: E402,F401  (step-logging composite, idempotent patch)
import radius_probe as RP  # noqa: E402

OUT = C.RESULTS / 'lead_odo_probe'
RULE = OUT / 'decision_rule.json'
CAL = OUT / 'calibration.json'
R = 0.30
LEAD_BASE, LEAD_SHORT = 0.08, 0.03
VERS = {'BASE': (LEAD_BASE, False), 'LEAD': (LEAD_SHORT, False), 'CAL': (LEAD_BASE, True), 'BOTH': (LEAD_SHORT, True)}
CAL_OFFSET, CAL_N = 880, 20
OFFSET, N = 900, 40
SMOOTH, DT = RP.SMOOTH, RP.DT
OVER_DEG = 5.0


# ------------------------------------------------------------------------------------------------------------ controller
def install_cal():
    import t91_sim as M
    cls = M._arc91_cls()
    if cls.__dict__.get('_odo_cal_patched'):
        return
    orig = cls.tick_prepare

    def tick_prepare(self, obs, yaw, dt):
        a = self.p.get('odo_cal_a')
        if a is not None:
            if not hasattr(self, '_lead0'):
                self._lead0 = float(self.p['lead_m'])
            s = float(self.sas.est)                      # the value tick_prepare reads into T['s'] this tick
            self.p['lead_m'] = self._lead0 + max(0.0, a * s + self.p['odo_cal_b']) - s
        return orig(self, obs, yaw, dt)
    cls.tick_prepare = tick_prepare
    cls._odo_cal_patched = True


def load_cal():
    c = json.loads(CAL.read_text())
    return c['a'], c['b']


def spec(ver, cal=None):
    lead, use_cal = VERS[ver]
    s = CP.spec('pivot')
    s['radius'] = R
    arc = dict(s['settings'].get('arc') or {})
    arc['lead_m'] = lead
    if use_cal:
        a, b = cal if cal is not None else load_cal()
        arc['odo_cal_a'], arc['odo_cal_b'] = float(a), float(b)
    s['settings']['arc'] = arc
    s['name'] = f'{ver}+multi'
    return s


# ------------------------------------------------------------------------------------------------------------ measurement
def odo_metrics(rows, m, A, ver, path, cal):
    """odometry vs actual distance walked and commanded vs measured heading, before braking."""
    import cmp_sim as CS
    lead, use_cal = VERS[ver]
    i0 = m['i0']
    sg = m['sign']
    Ar = math.radians(abs(A))
    y0, xy0 = rows[i0 - 1]['yaw_true'], rows[i0 - 1]['xy']
    rr = rows[i0 - 1:]
    P = np.array([CS.to_start_frame(r['xy'], xy0, y0) for r in rr]) * [1, sg]
    k = SMOOTH
    Ps = np.array([P[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(P))])
    s_act = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Ps, axis=0), axis=1))]
    s_arc = R * np.arctan2(Ps[:, 0], R - Ps[:, 1])                       # distance along the intended circle (progress x R)
    t = np.array([r['t'] - m['t_cmd'] for r in rr])
    odo = np.array([r['odo'] for r in rr])
    odo[0] = 0.0
    if use_cal:
        a, b = cal
        s_plan = np.maximum(0.0, a * odo + b)
    else:
        s_plan = odo.copy()
    h_plan = np.zeros(len(rr))
    h_plan[1:] = np.minimum(abs(A), np.degrees((s_plan[:-1] + lead) / R))     # tick j uses the odometry read before its walker step
    h_meas = m['h'][i0 - 1:]
    steer_rel = np.array([sg * math.degrees(r['h_steer_rel']) if np.isfinite(r['h_steer_rel']) else np.nan for r in rr])
    over = np.zeros(len(rr))
    for j in range(1, len(rr)):
        if rr[j - 1]['sas_mode'] == 'walking' and h_plan[j] >= abs(A) - 1e-6:
            over[j] = OVER_DEG
    h_tgt = steer_rel + over
    ideal = np.minimum(abs(A), np.degrees(s_act / R))
    jb = None if m['i_b'] is None else m['i_b'] - (i0 - 1)
    js = None
    if m.get('t_stop') is not None:
        js = int(np.argmin(np.abs(t - m['t_stop'])))
    jw = jb if jb is not None else (js if js is not None else len(rr) - 1)     # end of walking
    on = path.get('onset')
    jo = None if on is None else int(np.argmin(np.abs(t - on['t_s'])))

    def at(j):
        if j is None:
            return None
        capped = bool(h_plan[j] >= abs(A) - 1e-6)
        return {'t_s': float(t[j]), 'odo_mm': 1000 * float(odo[j]), 's_plan_mm': 1000 * float(s_plan[j]), 's_act_mm': 1000 * float(s_act[j]),
                's_arc_mm': 1000 * float(s_arc[j]), 'bias_mm': 1000 * float(odo[j] - s_act[j]),
                'bias_frac': float((odo[j] - s_act[j]) / s_act[j]) if s_act[j] > 0.005 else None,
                'plan_bias_mm': 1000 * float(s_plan[j] - s_act[j]),
                'h_meas_deg': float(h_meas[j]), 'h_plan_deg': float(h_plan[j]), 'h_tgt_deg': float(h_tgt[j]) if np.isfinite(h_tgt[j]) else None,
                'ideal_for_dist_deg': float(ideal[j]), 'pos_angle_deg': float(math.degrees(s_arc[j] / R)), 'plan_capped': capped,
                'plan_excess_deg': float(h_plan[j] - ideal[j]),
                'lead_part_deg': None if capped else float(math.degrees(lead / R)),
                'odo_part_deg': None if capped else float(math.degrees((s_plan[j] - s_act[j]) / R)),
                'meas_minus_ideal_deg': float(h_meas[j] - ideal[j])}
    o = {'onset': at(jo), 'brake': at(jb), 'walk_end': at(jw), 'steer_abs_max_deg': float(np.nanmax(np.abs(steer_rel[1:jw + 1] - h_plan[1:jw + 1])))
         if jw >= 1 else None, 'walk_s': float(t[jw]),
         'odo_over_act_at_walk_end': float(odo[jw] / s_act[jw]) if s_act[jw] > 0.01 else None}
    # time when the plan reaches the target cap, and when the measured heading crosses 50 % / 90 % of the turn
    cap = np.nonzero(h_plan[:jw + 1] >= abs(A) - 1e-6)[0]
    o['t_plan_cap_s'] = float(t[cap[0]]) if len(cap) else None
    o['s_act_at_plan_cap_mm'] = 1000 * float(s_act[cap[0]]) if len(cap) else None
    for q in (0.5, 0.9):
        ii = np.nonzero(h_meas[:jw + 1] >= q * abs(A))[0]
        o[f's_act_at_h{int(q * 100)}_mm'] = 1000 * float(s_act[ii[0]]) if len(ii) else None
        o[f'pos_angle_at_h{int(q * 100)}_deg'] = float(math.degrees(s_arc[ii[0]] / R)) if len(ii) else None
    end = min(len(rr) - 1, (m['i_h'] - (i0 - 1)) if m['i_h'] is not None else len(rr) - 1)
    sl = slice(0, end + 1, 5)
    o['ts'] = {'t': t[sl].round(3).tolist(), 'odo_mm': (1000 * odo[sl]).round(1).tolist(), 's_plan_mm': (1000 * s_plan[sl]).round(1).tolist(),
               's_act_mm': (1000 * s_act[sl]).round(1).tolist(), 's_arc_mm': (1000 * s_arc[sl]).round(1).tolist(),
               'h_meas': np.round(h_meas[sl], 2).tolist(), 'h_plan': np.round(h_plan[sl], 2).tolist(),
               'h_tgt': [None if not np.isfinite(x) else round(float(x), 2) for x in h_tgt[sl]], 'walking': [bool(j <= jw) for j in range(0, end + 1, 5)]}
    o['fit_pairs'] = [[float(odo[j]), float(s_act[j])] for j in range(5, jw + 1, 5)]
    return o


def run(ver, cell, seed, A, keep=False, cal=None):
    import stop_probe as SP
    import postmortem_c91 as PM
    CP.install()
    install_cal()
    CP.LAST.clear()
    if VERS[ver][1] and cal is None:
        cal = load_cal()
    row, rows, plant = SP.trace(spec(ver, cal), cell, seed, A, keep_qpos=keep)
    info = dict(CP.LAST.get('info', {}))
    o = {'version': ver, 'cell': cell, 'seed': seed, 'angle_deg': A, 'direction': 'left' if A > 0 else 'right', 'standable': row['standable'],
         'outcome': row['outcome'], 'hold_failed': row['hold_failed'], 'unsafe_reason': row['unsafe_reason'] if row['unsafe'] else None}
    if not row['standable'] or not rows:
        return o, row, rows, plant, None, info
    m = PM.marks(row, rows, A)
    r = PM.run_metrics(row, rows, m, abs(A))
    o.update({k: r[k] for k in ('t_brake', 't_touchdown', 't_hold', 't_hold_end', 't_stop', 'stop_reason', 'heading_err_deg', 'turn_s', 'slide_from_touchdown_mm') if k in r})
    base = rows[0]['t'] - 0.02 - m['t_cmd']
    for k in ('t_arc_settled', 't_decision', 't_trigger', 't_pivot_done'):
        o[k] = None if info.get(k) is None else base + info[k]
    if not info.get('triggered'):
        o['t_trigger'] = None
    m['t_trigger'] = o['t_trigger']
    o.update(triggered=bool(info.get('triggered')), request_deg=info.get('request_deg'), n_pivots=len({n for _, s, n in info.get('sub_log', []) if s == 'pivot'}))
    o['final_true_err_deg'] = None if m['i_h'] is None else float(m['h'][m['i_h']] - abs(A))
    o['time_to_still_hold_done_s'] = None if o.get('turn_s') is None or o['turn_s'] != o['turn_s'] else o['turn_s'] + C.HOLD_S
    o['path'] = RP.path_metrics(rows, m, A, R)
    o['stop_phase'] = RP.stop_phase(o)
    o['odo'] = odo_metrics(rows, m, A, ver, o['path'], cal if VERS[ver][1] else None)
    return o, row, rows, plant, m, info


def _w(task):
    try:
        return [run(v, task['cell'], task['seed'], task['angle_deg'], cal=task.get('cal'))[0] for v in task['vers']]
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def tasks_for(offset, n, vers, cal=None):
    return [dict(cell=cl, seed=s, angle_deg=sg * 90.0, vers=list(vers), cal=cal) for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, n, offset)
            for sg in (+1, -1)]


# ------------------------------------------------------------------------------------------------------------ summaries
med = RP.med


def odo_summ(rr):
    g = lambda mk, k: [r['odo'][mk][k] for r in rr if r.get('odo') and r['odo'].get(mk) and r['odo'][mk].get(k) is not None]
    out = {}
    for mk in ('onset', 'brake'):
        out[mk] = {k: med(g(mk, k)) for k in ('t_s', 'odo_mm', 's_plan_mm', 's_act_mm', 's_arc_mm', 'bias_mm', 'bias_frac', 'plan_bias_mm', 'h_meas_deg',
                                                'h_plan_deg', 'h_tgt_deg', 'ideal_for_dist_deg', 'pos_angle_deg', 'plan_excess_deg', 'lead_part_deg',
                                                'odo_part_deg', 'meas_minus_ideal_deg')}
        out[mk]['n'] = len(g(mk, 't_s'))
        out[mk]['plan_capped'] = sum(r['odo'][mk]['plan_capped'] for r in rr if r.get('odo') and r['odo'].get(mk))
        out[mk]['bias_frac_p25_p75'] = [med(g(mk, 'bias_frac'), 25), med(g(mk, 'bias_frac'), 75)]
    for k in ('t_plan_cap_s', 's_act_at_plan_cap_mm', 's_act_at_h50_mm', 's_act_at_h90_mm', 'pos_angle_at_h50_deg', 'pos_angle_at_h90_deg', 'walk_s',
              'odo_over_act_at_walk_end', 'steer_abs_max_deg'):
        out[k] = med([r['odo'][k] for r in rr if r.get('odo') and r['odo'].get(k) is not None])
    return out


def summ(rows):
    rr = [r for r in rows if 'error' not in r and r.get('standable')]
    s = RP.summ(rr)
    s['odo'] = odo_summ(rr)
    sv = [r for r in rr if r['outcome'] != 'stop']
    s['survivors'] = {'n': len(sv), 'success': sum(r['outcome'] == 'success' for r in sv),
                      'dev_rms_mm_median': med([r['path']['dev_rms_mm'] for r in sv]),
                      'coverage_at_brake_median': med([r['path']['marks']['brake']['progress'] for r in sv if r['path']['marks'].get('brake')]),
                      'endpoint_err_mm_median': med([r['path']['endpoint_err_mm'] for r in sv if r.get('t_hold') is not None])}
    s['walking_stop_t_median_s'] = med([r['t_stop'] for r in rr if r.get('stop_phase') == 'walking'])
    s['t_brake_median_s'] = med([r['t_brake'] for r in rr if r.get('t_brake') is not None])
    return s


def paired_geom(rows, a, b, direction='both'):
    ra = {RP.key(r): r for r in rows if r.get('version') == a and r.get('standable') and (direction == 'both' or r['direction'] == direction)}
    dr, dc, de, n = [], [], [], 0
    for r in rows:
        if r.get('version') != b or RP.key(r) not in ra:
            continue
        x = ra[RP.key(r)]
        bx, by = x['path']['marks'].get('brake'), r['path']['marks'].get('brake')
        if bx is None or by is None:
            continue
        n += 1
        dr.append(x['path']['dev_rms_mm'] - r['path']['dev_rms_mm'])          # positive = b has less path error
        dc.append(by['progress'] - bx['progress'])                            # positive = b covers more of the arc before braking
        if x.get('t_hold') is not None and r.get('t_hold') is not None:
            de.append(x['path']['endpoint_err_mm'] - r['path']['endpoint_err_mm'])
    return {'n_both_braked': n, 'rms_reduction_mm_median': med(dr), 'coverage_increase_median': med(dc), 'endpoint_reduction_mm_median': med(de),
            'rms_reduction_mm_p25_p75': [med(dr, 25), med(dr, 75)], 'coverage_increase_p25_p75': [med(dc, 25), med(dc, 75)]}


def verdict(res):
    S, P, G = res['by_version'], res['paired'], res['paired_geom']
    base = S['BASE']['both']
    sc = base['scored']
    tol = max(2, 0.02 * sc)
    out = {'changes': {}}
    for x in ('LEAD', 'CAL', 'BOTH'):
        b, pr, g = S[x]['both'], P[f'BASE->{x}']['both'], G[f'BASE->{x}']['both']
        Gx = (g['rms_reduction_mm_median'] is not None and g['rms_reduction_mm_median'] >= 5.0 and g['coverage_increase_median'] >= 0.05
              and b['endpoint_err_mm_median'] <= base['endpoint_err_mm_median'] + 10.0)
        R1 = pr['net'] >= -tol and not pr['p_one_sided_a_better'] <= 0.05
        R2 = b['stops'] <= base['stops'] + tol
        R3 = all(S[x][d]['success'] >= S['BASE'][d]['success'] - 0.05 * S['BASE'][d]['scored'] for d in ('left', 'right'))
        out['changes'][x] = {'G_geometry': bool(Gx), 'R1_success': bool(R1), 'R2_stops': bool(R2), 'R3_direction': bool(R3),
                             'ADOPT': bool(Gx and R1 and R2 and R3), 'success': b['success'], 'stops': b['stops'], 'net_vs_base': pr['net'],
                             'p_base_better': pr['p_one_sided_a_better'], 'rms_reduction_mm': g['rms_reduction_mm_median'],
                             'coverage_increase': g['coverage_increase_median'], 'endpoint_err_mm': b['endpoint_err_mm_median']}
    ok = [x for x, v in out['changes'].items() if v['ADOPT']]
    if ok:
        best = max(S[x]['both']['success'] for x in ok)
        near = [x for x in ok if S[x]['both']['success'] >= best - tol]
        parts = {'LEAD': 1, 'CAL': 1, 'BOTH': 2}
        out['decision'] = min(near, key=lambda x: (parts[x], S[x]['both']['dev_rms_mm_median']))
    else:
        out['decision'] = 'KEEP_BASELINE'
    ob = {d: S['BASE'][d]['odo']['onset'] for d in ('left', 'right')}
    M1 = all(o['bias_frac'] is not None and o['bias_frac'] >= 0.10 and o['bias_mm'] >= 10.0 for o in ob.values())
    I_lead = G['BASE->LEAD']['both']['coverage_increase_median'] >= 0.05
    I_odo = G['BASE->CAL']['both']['coverage_increase_median'] >= 0.05 and M1
    out['explanation'] = {'M1_odometry_overestimates': bool(M1), 'I_lead': bool(I_lead), 'I_odometry': bool(I_odo),
                          'verdict': 'BOTH_CAUSES' if (I_lead and I_odo) else ('LEAD_CAUSE' if I_lead else ('ODOMETRY_CAUSE' if I_odo else 'NEITHER')),
                          'onset_bias': {d: {'bias_mm': o['bias_mm'], 'bias_frac': o['bias_frac']} for d, o in ob.items()}}
    out['video_pair'] = ['BASE', out['decision'] if out['decision'] != 'KEEP_BASELINE' else 'BOTH']
    return out


def full_summary(rows, vers):
    res = {'by_version': {v: {d: summ([r for r in rows if r.get('version') == v and (d == 'both' or r.get('direction') == d)]) for d in ('left', 'right', 'both')}
                          for v in vers},
           'by_version_cell': {v: {cl: {k: summ([r for r in rows if r.get('version') == v and r.get('cell') == cl])[k] for k in ('scored', 'success', 'stops', 'stops_by_phase')}
                                   for cl in C.CS.CELL_NAMES} for v in vers}}
    if len(vers) > 1:
        res['paired'] = {f'BASE->{x}': {d: RP.paired(rows, 'BASE', x, d) for d in ('left', 'right', 'both')} for x in vers if x != 'BASE'}
        res['paired_geom'] = {f'BASE->{x}': {d: paired_geom(rows, 'BASE', x, d) for d in ('left', 'right', 'both')} for x in vers if x != 'BASE'}
    return res


# ------------------------------------------------------------------------------------------------------------ calibration
def fit(rows):
    pr = np.array([p for r in rows if r.get('odo') for p in r['odo']['fit_pairs']])
    X = np.c_[pr[:, 0], np.ones(len(pr))]
    (a, b), *_ = np.linalg.lstsq(X, pr[:, 1], rcond=None)
    res = pr[:, 1] - X @ [a, b]
    return {'a': float(a), 'b': float(b), 'n_pairs': int(len(pr)), 'resid_rms_mm': 1000 * float(np.sqrt(np.mean(res ** 2))),
            'raw_rms_mm': 1000 * float(np.sqrt(np.mean((pr[:, 1] - pr[:, 0]) ** 2))), 'ratio_s_act_over_s_median': float(np.median(pr[pr[:, 0] > 0.02, 1] / pr[pr[:, 0] > 0.02, 0]))}


def main_calibrate(workers):
    assert RULE.exists(), 'decision rule must be frozen first'
    assert not CAL.exists(), 'calibration already frozen'
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('lead/odometry probe: odometry calibration fit (BASE only)', CAL_OFFSET, CAL_N, ['BASE'], [90])
    rows, wall = CP.pool(_w, tasks_for(CAL_OFFSET, CAL_N, ['BASE']), workers, 'calibrate')
    ok = [r for r in rows if 'error' not in r and r.get('standable')]
    f = fit(ok)
    by_dir = {d: fit([r for r in ok if r['direction'] == d]) for d in ('left', 'right')}
    cal = {'a': f['a'], 'b': f['b'], 'model': 's_cal = max(0, a x s + b); s = Pi odometry (m)', 'fit': f, 'fit_by_direction_info_only': by_dir,
           'seeds': f'T91_DEV offset {CAL_OFFSET}, {CAL_N} per cell, +-90', 'errors': sum('error' in r for r in rows), 'wall_s': wall,
           'rule_sha256': C.sha(RULE), 'frozen': 'written once, before the comparison block is run'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'calibration_rows.json').write_text(json.dumps(rows, default=float))
    res = full_summary(ok, ['BASE'])
    (OUT / 'calibration_summary.json').write_text(json.dumps(res, indent=1, default=float))
    CAL.write_text(json.dumps(cal, indent=1, default=float))
    return cal, res


# ------------------------------------------------------------------------------------------------------------ integrity
def main_integrity(workers):
    prev = {(r['cell'], r['seed'], r['angle_deg']): r for r in json.loads((RP.OUT / 'rows.json').read_text()) if r.get('version') == 'R30' and 'error' not in r}
    cells = ('nominal', 'grip_high', 'soft')
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * 90.0, vers=['BASE'], cal=None) for cl in cells for s in C.seed_list('T91_DEV', cl, 3, RP.OFFSET) for sg in (+1, -1)]
    tasks += [dict(cell=cl, seed=C.seed_list('T91_DEV', cl, 1, RP.OFFSET)[0], angle_deg=sg * 90.0, vers=['CAL'], cal=(1.0, 0.0)) for cl in cells for sg in (+1, -1)]
    rows, _ = CP.pool(_w, tasks, workers, 'integrity')
    errs = [r for r in rows if 'error' in r]
    assert not errs, errs[0]['tb']
    bad = []
    base = {}
    for r in rows:
        k = (r['cell'], r['seed'], r['angle_deg'])
        if r['version'] == 'BASE':
            base[k] = r
            p = prev[k]
            same = r['outcome'] == p['outcome'] and r.get('final_true_err_deg') == p.get('final_true_err_deg') and r.get('t_brake') == p.get('t_brake')
            if not same:
                bad.append(('BASE vs R30', k, r['outcome'], p['outcome'], r.get('final_true_err_deg'), p.get('final_true_err_deg')))
    for r in rows:
        k = (r['cell'], r['seed'], r['angle_deg'])
        if r['version'] == 'CAL':
            b = base[k]
            same = r['outcome'] == b['outcome'] and r.get('final_true_err_deg') == b.get('final_true_err_deg') and r.get('t_hold') == b.get('t_hold')
            if not same:
                bad.append(('CAL(1,0) vs BASE', k, r['outcome'], b['outcome'], r.get('final_true_err_deg'), b.get('final_true_err_deg')))
    out = {'base_vs_radius_probe_R30': sum(r['version'] == 'BASE' for r in rows), 'cal_identity_vs_base': sum(r['version'] == 'CAL' for r in rows),
           'mismatches': bad, 'pass': not bad, 'seeds': f'already-booked T91_DEV offset {RP.OFFSET} (radius probe), no new booking',
           'steer_abs_max_deg_check': max(r['odo']['steer_abs_max_deg'] or 0 for r in rows if r.get('odo'))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'integrity.json').write_text(json.dumps(out, indent=1, default=float))
    return out


# ------------------------------------------------------------------------------------------------------------ comparison
def main_run(workers):
    assert RULE.exists() and CAL.exists(), 'rule and calibration must be frozen first'
    cal = json.loads(CAL.read_text())
    assert cal['rule_sha256'] == C.sha(RULE), 'rule changed after calibration'
    assert json.loads((OUT / 'integrity.json').read_text())['pass']
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('lead/odometry probe: BASE / LEAD / CAL / BOTH (+ multi correction)', OFFSET, N, list(VERS), [90])
    rows, wall = CP.pool(_w, tasks_for(OFFSET, N, list(VERS)), workers, 'compare')
    ok = [r for r in rows if 'error' not in r]
    res = {'rule_sha256': C.sha(RULE), 'calibration_sha256': C.sha(CAL), 'calibration': {'a': cal['a'], 'b': cal['b']}, 'offset': OFFSET, 'n_per_cell': N,
           'wall_s': wall, 'errors': len(rows) - len(ok), **full_summary(ok, list(VERS))}
    res['calibration_out_of_sample'] = {}
    base = [r for r in ok if r['version'] == 'BASE' and r.get('standable') and r.get('odo')]
    pr = np.array([p for r in base for p in r['odo']['fit_pairs']])
    pred = np.maximum(0.0, cal['a'] * pr[:, 0] + cal['b'])
    res['calibration_out_of_sample'] = {'n_pairs': int(len(pr)), 'raw_rms_mm': 1000 * float(np.sqrt(np.mean((pr[:, 1] - pr[:, 0]) ** 2))),
                                        'cal_rms_mm': 1000 * float(np.sqrt(np.mean((pr[:, 1] - pred) ** 2))), 'refit_info_only': fit(base)}
    res['rule'] = verdict(res)
    (OUT / 'rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['integrity', 'calibrate', 'run', 'plot', 'videos'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.mode == 'integrity':
        print(json.dumps(main_integrity(a.workers), indent=1, default=float))
    elif a.mode == 'calibrate':
        cal, res = main_calibrate(a.workers)
        print(json.dumps({k: v for k, v in cal.items()}, indent=1, default=float))
        for d in ('left', 'right', 'both'):
            s = res['by_version']['BASE'][d]
            print(d, 'succ', s['success'], '/', s['scored'], 'stops', s['stops'], json.dumps(s['odo'], default=float))
    elif a.mode == 'run':
        r = main_run(a.workers)
        print('errors', r['errors'], 'wall', round(r['wall_s']))
        for v in VERS:
            for d in ('left', 'right', 'both'):
                s = r['by_version'][v][d]
                print(v, d, 'succ', s['success'], '/', s['scored'], 'stops', s['stops'], s['stops_by_phase'], 'miss', s['heading_miss'], 'hf', s['hold_fail'],
                      '|err|', s['final_abs_err_median'], 'endpt', s['endpoint_err_mm_median'], 'rms', s['dev_rms_mm_median'],
                      'cov@brake', s['progress_at_brake_median'], 'onset', s['onset_n'], s['onset_progress_median'], 'surv', s['survivors'])
        for k in r['paired']:
            print(k, {d: (r['paired'][k][d]['gained'], r['paired'][k][d]['lost']) for d in ('left', 'right', 'both')}, r['paired_geom'][k]['both'])
        print(json.dumps(r['rule'], indent=1, default=float))
    elif a.mode == 'plot':
        import lead_odo_plots
        lead_odo_plots.main()
    else:
        import lead_odo_videos
        lead_odo_videos.main()


if __name__ == '__main__':
    main()
