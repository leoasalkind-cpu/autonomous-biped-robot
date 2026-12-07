#!/usr/bin/env python3
"""Confirmation of BOTH (30 mm lead + frozen odometry calibration) and a later distance backstop (SIMULATION ONLY; evaluation only;
nothing trains; T90_FINAL unread). Rule: results/brake_confirm/decision_rule.json (frozen first).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/brake_confirm.py integrity   # BOTH == lead_odo_probe BOTH (offset 900)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/brake_confirm.py screen      # fresh T91_DEV offset 220: choose extra_m
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/brake_confirm.py run         # fresh offset 310: BASE / BOTH / BOTH_X
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/brake_confirm.py plot | videos
The backstop is the existing turn_90_v1 arc setting extra_m (walking goal = commanded distance + extra_m); only it changes.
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
import lead_odo_probe as LP  # noqa: E402
import radius_probe as RP  # noqa: E402

OUT = C.RESULTS / 'brake_confirm'
RULE = OUT / 'decision_rule.json'
SCREEN = OUT / 'screen.json'
SCR_OFFSET, SCR_N = 220, 20
OFFSET, N90, NSMALL = 310, 40, 20
CAL_SHA = 'f2f25e889c2bf9f323fec18f38d12be2c7951edf056b4ec85d9a6202c9de1d82'
EXTRA = {'BASE': 0.15, 'BOTH': 0.15, 'BOTH_E25': 0.25, 'BOTH_E35': 0.35}
for _v in ('BOTH_E25', 'BOTH_E35', 'BOTH_X'):
    LP.VERS[_v] = LP.VERS['BOTH']
LAST = {}


def extra_of(ver):
    if ver == 'BOTH_X':
        return json.loads(SCREEN.read_text())['chosen_extra_m']
    return EXTRA[ver]


_orig_spec = LP.spec


def spec(ver, cal=None):
    base = 'BASE' if ver == 'BASE' else 'BOTH'
    s = _orig_spec(base, cal)
    s['settings']['t90'] = {**s['settings']['t90'], 'extra_m': float(extra_of(ver))}
    s['name'] = f'{ver}+multi'
    return s


LP.spec = spec


def install():
    import t91_sim as M
    cls = M._arc91_cls()
    if cls.__dict__.get('_bc_patched'):
        return
    orig = cls.__init__

    def __init__(self, *a, **k):
        orig(self, *a, **k)
        LAST['arc'] = self
    cls.__init__ = __init__
    cls._bc_patched = True


def brake_reason(arc, o):
    ev = [e.get('kind') for e in getattr(arc, 'events', [])]
    if o.get('t_brake') is None:
        return 'none'
    if 'brake_on_heading' in ev:
        return 'heading'
    if 'turn_timeout' in ev:
        return 'timeout'
    return 'backstop'


def run(ver, cell, seed, A, keep=False):
    import cmp_sim as CS
    LP.install_cal()
    install()
    LAST.clear()
    o, row, rows, plant, m, info = LP.run(ver, cell, seed, A, keep=keep)
    o['version'] = ver
    o['extra_m'] = extra_of(ver)
    if m is None:
        return o, row, rows, plant, m, info
    arc = LAST.get('arc')
    o['brake_reason'] = brake_reason(arc, o)
    o['h_at_brake_deg'] = None if m['i_b'] is None else float(m['h'][m['i_b']])
    o['odo_at_brake_mm'] = None if m['i_b'] is None else 1000 * float(rows[m['i_b']]['odo'])
    o['swept_area_cm2'], o['clearance_radius_mm'] = row.get('swept_area_cm2'), row.get('clearance_radius_mm')
    o['scan_ready_s'] = o['time_to_still_hold_done_s'] if o['outcome'] == 'success' else None
    i0 = m['i0']
    y0, xy0 = rows[i0 - 1]['yaw_true'], rows[i0 - 1]['xy']
    sg = m['sign']
    R = LP.R
    tgt = np.array([R * math.sin(math.radians(abs(A))), R * (1 - math.cos(math.radians(abs(A))))])
    ts = o.get('t_arc_settled')
    if ts is not None:
        j = int(np.argmin([abs(r['t'] - m['t_cmd'] - ts) for r in rows]))
        p = CS.to_start_frame(rows[j]['xy'], xy0, y0) * [1, sg]
        o['endpoint_before_corr_mm'] = 1000 * float(np.linalg.norm(p - tgt))
        o['heading_err_arc_settled_deg'] = float(m['h'][j] - abs(A))
    else:
        o['endpoint_before_corr_mm'] = None
    o['endpoint_after_corr_mm'] = o['path']['endpoint_err_mm'] if o.get('t_hold') is not None else None
    for k in ('ts', 'fit_pairs'):
        o['odo'].pop(k, None)
    return o, row, rows, plant, m, info


def _w(task):
    try:
        return [run(v, task['cell'], task['seed'], task['angle_deg'])[0] for v in task['vers']]
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def tasks(offset, n, angles, vers):
    out = []
    for A, nn in angles:
        out += [dict(cell=cl, seed=s, angle_deg=sg * A, vers=list(vers)) for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, nn, offset)
                for sg in (+1, -1)]
    return out


# ------------------------------------------------------------------------------------------------------------ summaries
med = RP.med


def summ(rows):
    rr = [r for r in rows if 'error' not in r and r.get('standable')]
    s = {k: v for k, v in RP.summ(rr).items() if not k.startswith(('fit', 'R_fit', 'budget'))}
    br = [r.get('brake_reason') for r in rr]
    s['brake_reason'] = {k: br.count(k) for k in ('heading', 'backstop', 'timeout', 'none')}
    for k in ('heading', 'backstop'):
        sel = [r for r in rr if r.get('brake_reason') == k]
        s[f'by_brake_{k}'] = {'n': len(sel), 'success': sum(r['outcome'] == 'success' for r in sel), 'triggered': sum(r['triggered'] for r in sel),
                              'h_at_brake_median': med([r['h_at_brake_deg'] for r in sel])}
    s['h_at_brake_median'] = med([r.get('h_at_brake_deg') for r in rr])
    s['h_at_brake_p10_p90'] = [med([r.get('h_at_brake_deg') for r in rr], 10), med([r.get('h_at_brake_deg') for r in rr], 90)]
    s['endpoint_before_corr_median'] = med([r.get('endpoint_before_corr_mm') for r in rr])
    s['endpoint_after_corr_median'] = med([r.get('endpoint_after_corr_mm') for r in rr])
    s['endpoint_after_corr_p90'] = med([r.get('endpoint_after_corr_mm') for r in rr], 90)
    trig = [r for r in rr if r['triggered']]
    s['endpoint_before_after_triggered_median'] = [med([r.get('endpoint_before_corr_mm') for r in trig]), med([r.get('endpoint_after_corr_mm') for r in trig])]
    s['pivots_total'] = sum(r.get('n_pivots', 0) for r in rr)
    s['pivots_per_attempt'] = s['pivots_total'] / max(1, len(rr))
    s['scan_ready_median_s'] = med([r.get('scan_ready_s') for r in rr])
    s['scan_ready_p90_s'] = med([r.get('scan_ready_s') for r in rr], 90)
    s['swept_area_cm2_median'] = med([r.get('swept_area_cm2') for r in rr if r['outcome'] != 'stop'])
    s['clearance_mm_median'] = med([r.get('clearance_radius_mm') for r in rr])
    s['clearance_mm_p90'] = med([r.get('clearance_radius_mm') for r in rr], 90)
    s['clearance_mm_max'] = max([r['clearance_radius_mm'] for r in rr if r.get('clearance_radius_mm') is not None], default=None)
    s['walking_stop_t_median_s'] = med([r['t_stop'] for r in rr if r.get('stop_phase') == 'walking'])
    return s


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(a, n + 1)) / 2 ** n)


def paired_extra(rows, a, b, direction='both'):
    ra = {RP.key(r): r for r in rows if r.get('version') == a and r.get('standable') and (direction == 'both' or r['direction'] == direction)}
    out = {'pivots_fewer': 0, 'pivots_more': 0, 'stops_removed': 0, 'stops_added': 0, 'scan_faster': 0, 'scan_slower': 0, 'scan_diff': [],
           'cov_diff': [], 'end_diff': []}
    for r in rows:
        if r.get('version') != b or RP.key(r) not in ra:
            continue
        x = ra[RP.key(r)]
        pa, pb = x.get('n_pivots', 0), r.get('n_pivots', 0)
        out['pivots_fewer'] += pb < pa
        out['pivots_more'] += pb > pa
        sa, sb = x['outcome'] == 'stop', r['outcome'] == 'stop'
        out['stops_removed'] += sa and not sb
        out['stops_added'] += sb and not sa
        if x.get('scan_ready_s') is not None and r.get('scan_ready_s') is not None:
            dlt = x['scan_ready_s'] - r['scan_ready_s']                  # positive = b reaches scan-ready sooner
            out['scan_diff'].append(dlt)
            out['scan_faster'] += dlt > 1e-9
            out['scan_slower'] += dlt < -1e-9
        bx, by = x['path']['marks'].get('brake'), r['path']['marks'].get('brake')
        if bx and by:
            out['cov_diff'].append(by['progress'] - bx['progress'])
        if x.get('endpoint_after_corr_mm') is not None and r.get('endpoint_after_corr_mm') is not None:
            out['end_diff'].append(x['endpoint_after_corr_mm'] - r['endpoint_after_corr_mm'])
    res = {k: v for k, v in out.items() if not isinstance(v, list)}
    res['p_pivots_fewer'] = sign_p(out['pivots_fewer'], out['pivots_more'])
    res['p_stops_fewer'] = sign_p(out['stops_removed'], out['stops_added'])
    res['p_scan_faster'] = sign_p(out['scan_faster'], out['scan_slower'])
    res['scan_reduction_median_s'] = med(out['scan_diff'])
    res['n_both_scan_ready'] = len(out['scan_diff'])
    res['coverage_increase_median'] = med(out['cov_diff'])
    res['endpoint_reduction_median_mm'] = med(out['end_diff'])
    return res


def full(rows, vers, angles):
    res = {}
    for A in angles:
        ra = [r for r in rows if 'error' not in r and abs(r.get('angle_deg', 0)) == A]
        res[str(A)] = {'by_version': {v: {d: summ([r for r in ra if r.get('version') == v and (d == 'both' or r.get('direction') == d)]) for d in ('left', 'right', 'both')}
                                      for v in vers},
                       'by_cell': {v: {cl: {k: summ([r for r in ra if r.get('version') == v and r.get('cell') == cl])[k] for k in ('scored', 'success', 'stops')}
                                       for cl in C.CS.CELL_NAMES} for v in vers}}
        pairs = [(a, b) for a, b in (('BASE', 'BOTH'), ('BOTH', 'BOTH_X'), ('BASE', 'BOTH_X'), ('BOTH', 'BOTH_E25'), ('BOTH', 'BOTH_E35')) if a in vers and b in vers]
        res[str(A)]['paired'] = {f'{a}->{b}': {d: {**RP.paired(ra, a, b, d), **paired_extra(ra, a, b, d)} for d in ('left', 'right', 'both')} for a, b in pairs}
    return res


# ------------------------------------------------------------------------------------------------------------ rules
def small_ok(res, a, b, strict_stops=0.03):
    out = {}
    for A in ('45.0', '15.0'):
        S = res[A]['by_version']
        sa, sb = S[a]['both'], S[b]['both']
        out[A] = bool(sb['success'] >= sa['success'] - 0.05 * sa['scored'] and sb['stops'] <= sa['stops'] + max(2, strict_stops * sa['scored']))
    return out


def decide(res):
    R9 = res['90.0']
    S, P = R9['by_version'], R9['paired']
    a, b = S['BASE']['both'], S['BOTH']['both']
    pr = P['BASE->BOTH']['both']
    rep = {'R1_success': pr['net'] >= 1, 'R2_stops': b['stops'] < a['stops'] and pr['p_stops_fewer'] <= 0.05,
           'R3_geometry': (a['endpoint_err_mm_median'] - b['endpoint_err_mm_median'] >= 20.0) and (pr['coverage_increase_median'] or 0) >= 0.10,
           'R4_direction': all(S['BOTH'][d]['success'] >= S['BASE'][d]['success'] - 0.05 * S['BASE'][d]['scored'] for d in ('left', 'right'))}
    sm = small_ok(res, 'BASE', 'BOTH')
    rep['R5_regression_15_45'] = all(sm.values())
    rep['R5_detail'] = sm
    rep['verdict'] = 'REPLICATED' if all(rep[k] for k in ('R1_success', 'R2_stops', 'R3_geometry', 'R4_direction', 'R5_regression_15_45')) else \
        ('PARTIAL' if rep['R2_stops'] and rep['R3_geometry'] else 'NOT_REPLICATED')
    x = S['BOTH_X']['both']
    px = P['BOTH->BOTH_X']['both']
    sc = b['scored']
    imp = {'S1_fewer_pivots': x['pivots_total'] < b['pivots_total'] and px['p_pivots_fewer'] <= 0.05,
           'S2_scan_ready_sooner': (px['scan_reduction_median_s'] or 0) >= 0.5 and px['p_scan_faster'] <= 0.05,
           'G1_success': px['net'] >= -max(2, 0.02 * sc) and not px['p_one_sided_a_better'] <= 0.05,
           'G2_endpoint': x['endpoint_err_mm_median'] <= b['endpoint_err_mm_median'] + 10.0,
           'G3_clearance': x['clearance_mm_median'] <= b['clearance_mm_median'] + 20.0 and x['clearance_mm_p90'] <= b['clearance_mm_p90'] + 30.0,
           'G4_stops': x['stops'] <= b['stops'] + max(2, 0.02 * sc),
           'G5_direction': all(S['BOTH_X'][d]['success'] >= S['BOTH'][d]['success'] - 0.05 * S['BOTH'][d]['scored'] for d in ('left', 'right'))}
    smx = small_ok(res, 'BOTH', 'BOTH_X')
    imp['G6_regression_15_45'] = all(smx.values())
    imp['G6_detail'] = smx
    imp['verdict'] = 'IMPROVES' if all(v for k, v in imp.items() if k[:2] in ('S1', 'S2', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6')) else 'KEEP_BOTH'
    return {'replication': {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in rep.items()},
            'braking_change': {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in imp.items()}}


# ------------------------------------------------------------------------------------------------------------ modes
def main_integrity(workers):
    prev = {(r['cell'], r['seed'], r['angle_deg']): r for r in json.loads((LP.OUT / 'rows.json').read_text()) if r.get('version') == 'BOTH' and 'error' not in r}
    T = [dict(cell=cl, seed=s, angle_deg=sg * 90.0, vers=['BOTH']) for cl in ('nominal', 'grip_low', 'stiff_slow') for s in C.seed_list('T91_DEV', cl, 3, LP.OFFSET)
         for sg in (+1, -1)]
    rows, _ = CP.pool(_w, T, workers, 'integrity')
    assert not [r for r in rows if 'error' in r], [r['tb'] for r in rows if 'error' in r][0]
    bad = []
    for r in rows:
        p = prev[(r['cell'], r['seed'], r['angle_deg'])]
        if not (r['outcome'] == p['outcome'] and r.get('final_true_err_deg') == p.get('final_true_err_deg') and r.get('t_brake') == p.get('t_brake')):
            bad.append((r['cell'], r['seed'], r['angle_deg'], r['outcome'], p['outcome']))
    assert C.sha(LP.CAL) == CAL_SHA, 'calibration changed'
    out = {'n': len(rows), 'mismatches': bad, 'pass': not bad, 'calibration_sha256': CAL_SHA, 'brake_reasons': [r.get('brake_reason') for r in rows],
           'seeds': f'already-booked T91_DEV offset {LP.OFFSET} (lead_odo_probe), no new booking'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'integrity.json').write_text(json.dumps(out, indent=1, default=float))
    return out


def main_screen(workers):
    assert RULE.exists() and not SCREEN.exists()
    assert json.loads((OUT / 'integrity.json').read_text())['pass']
    C.assert_blocks()
    C.assert_baseline_hardware()
    vers = ['BOTH', 'BOTH_E25', 'BOTH_E35']
    C.book_dev('brake confirm: backstop screen (BOTH / extra_m 0.25 / 0.35)', SCR_OFFSET, SCR_N, vers, [90])
    rows, wall = CP.pool(_w, tasks(SCR_OFFSET, SCR_N, [(90.0, SCR_N)], vers), workers, 'screen')
    ok = [r for r in rows if 'error' not in r]
    res = full(ok, vers, [90.0])['90.0']
    S = res['by_version']
    b = S['BOTH']['both']
    sc = b['scored']
    elig = {}
    for v in ('BOTH_E25', 'BOTH_E35'):
        x = S[v]['both']
        elig[v] = {'success': x['success'] >= b['success'] - max(2, 0.03 * sc), 'stops': x['stops'] <= b['stops'] + max(2, 0.03 * sc),
                   'endpoint': x['endpoint_err_mm_median'] <= b['endpoint_err_mm_median'] + 15.0, 'clearance': x['clearance_mm_p90'] <= b['clearance_mm_p90'] + 40.0,
                   'heading_share': x['brake_reason']['heading'] / max(1, sc)}
        elig[v]['eligible'] = all(elig[v][k] for k in ('success', 'stops', 'endpoint', 'clearance'))
    E = [v for v in elig if elig[v]['eligible']]
    if not E:
        chosen, why = 'BOTH_E25', 'no candidate eligible: the smaller change by rule'
    elif len(E) == 1:
        chosen, why = E[0], 'only eligible candidate'
    else:
        h25, h35 = elig['BOTH_E25']['heading_share'], elig['BOTH_E35']['heading_share']
        chosen = 'BOTH_E25' if (h35 - h25) <= 0.05 else 'BOTH_E35'
        why = f'both eligible; heading share 0.25 m {h25:.2f} vs 0.35 m {h35:.2f}'
    out = {'chosen': chosen, 'chosen_extra_m': EXTRA[chosen], 'why': why, 'eligibility': elig, 'rule_sha256': C.sha(RULE), 'errors': len(rows) - len(ok),
           'wall_s': wall, 'summary': {v: {k: S[v]['both'][k] for k in ('scored', 'success', 'stops', 'stops_by_phase', 'brake_reason', 'h_at_brake_median',
                                                                         'endpoint_err_mm_median', 'clearance_mm_p90', 'pivots_total', 'scan_ready_median_s',
                                                                         'triggered')} for v in vers}}
    (OUT / 'screen_rows.json').write_text(json.dumps(rows, default=float))
    SCREEN.write_text(json.dumps(out, indent=1, default=float))
    return out


def main_run(workers):
    assert RULE.exists() and SCREEN.exists()
    scr = json.loads(SCREEN.read_text())
    assert scr['rule_sha256'] == C.sha(RULE) and C.sha(LP.CAL) == CAL_SHA
    C.assert_blocks()
    C.assert_baseline_hardware()
    vers = ['BASE', 'BOTH', 'BOTH_X']
    C.book_dev(f"brake confirm: BASE / BOTH / BOTH_X (extra_m {scr['chosen_extra_m']})", OFFSET, N90, vers, [90, 45, 15])
    rows, wall = CP.pool(_w, tasks(OFFSET, N90, [(90.0, N90), (45.0, NSMALL), (15.0, NSMALL)], vers), workers, 'confirm')
    ok = [r for r in rows if 'error' not in r]
    res = {'rule_sha256': C.sha(RULE), 'screen_sha256': C.sha(SCREEN), 'calibration_sha256': CAL_SHA, 'chosen_extra_m': scr['chosen_extra_m'],
           'offset': OFFSET, 'n90': N90, 'nsmall': NSMALL, 'wall_s': wall, 'errors': len(rows) - len(ok), **full(ok, vers, [90.0, 45.0, 15.0])}
    res['decisions'] = decide(res)
    (OUT / 'rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['integrity', 'screen', 'run', 'plot', 'videos'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.mode == 'integrity':
        print(json.dumps(main_integrity(a.workers), indent=1, default=float))
    elif a.mode == 'screen':
        print(json.dumps(main_screen(a.workers), indent=1, default=float))
    elif a.mode == 'run':
        r = main_run(a.workers)
        print('errors', r['errors'], 'wall', round(r['wall_s']))
        print(json.dumps(r['decisions'], indent=1, default=float))
    elif a.mode == 'plot':
        import brake_confirm_media as BM
        BM.plot()
    else:
        import brake_confirm_media as BM
        BM.videos()


if __name__ == '__main__':
    main()
