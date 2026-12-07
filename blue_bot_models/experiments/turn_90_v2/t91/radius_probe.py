#!/usr/bin/env python3
"""20 cm vs 30 cm arc at +-90 deg (SIMULATION ONLY; evaluation only; nothing trains; T90_FINAL unread).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/radius_probe.py run       # fresh T91_DEV offset 840
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/radius_probe.py videos
VERSIONS (rule: results/radius_probe/comparison_rule.json, frozen before the first run):
  R30    c91_0k (= C2 arc_C2_1500k weights) + turn_90_v2 C90 arc controller at 0.30 m + multi-step correction   (reference)
  R20    identical, radius 0.20 m  (radius isolated; the policy's R/0.3 input then reads 0.667, a value these weights never saw)
  B2_20  SEPARATE, different weights: B2 arc_B2_850k (trained at 0.20 m), same controller + correction at 0.20 m
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import corr_probe as CP  # noqa: E402
import corr_onestep as O  # noqa: E402,F401  (step-logging composite, idempotent patch)

OUT = C.RESULTS / 'radius_probe'
RULE = OUT / 'comparison_rule.json'
VERS = {'R30': (0.30, 'c91'), 'R20': (0.20, 'c91'), 'B2_20': (0.20, 'B2')}
OFFSET, N = 840, 40
SMOOTH = 26
DIV_MM, DIV_HOLD_S = 20.0, 0.5
DT = 0.02


def b2_npz():
    p = Path(__file__).resolve().parents[3] / 'experiments' / 'turn_compare_v1' / 'candidates' / 'B2' / 'arc_B2_850k.actor.npz'
    assert p.exists(), p
    return str(p)


def spec(ver):
    R, w = VERS[ver]
    s = CP.spec('pivot')
    s['radius'] = R
    if w == 'B2':
        s['policy'] = b2_npz()
    s['name'] = f'{ver}+multi'
    return s


def kasa(P):
    x, y = P[:, 0], P[:, 1]
    A = np.c_[x, y, np.ones_like(x)]
    b = -(x ** 2 + y ** 2)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = -D / 2, -E / 2
    r = math.sqrt(max(cx ** 2 + cy ** 2 - F, 0.0))
    res = np.hypot(x - cx, y - cy) - r
    ang = np.unwrap(np.arctan2(y - cy, x - cx))
    return {'R_fit_mm': 1000 * r, 'center_mm': [1000 * cx, 1000 * cy], 'resid_rms_mm': 1000 * float(np.sqrt(np.mean(res ** 2))),
            'swept_deg': float(np.degrees(abs(ang[-1] - ang[0])))}


def path_metrics(rows, m, A, R):
    import cmp_sim as CS
    i0 = m['i0']
    y0, xy0 = rows[i0 - 1]['yaw_true'], rows[i0 - 1]['xy']
    sg = 1.0 if A > 0 else -1.0
    P = np.array([CS.to_start_frame(r['xy'], xy0, y0) for r in rows[i0 - 1:]])
    feet = np.array([[CS.to_start_frame(r['feet'][k], xy0, y0) for k in (0, 1)] for r in rows[i0 - 1:]])
    k = SMOOTH
    Ps = np.array([P[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(P))])
    L, Ls = P * [1, sg], Ps * [1, sg]                                   # mirrored to the left-turn frame
    c = np.array([0.0, R])
    d = 1000 * (np.linalg.norm(Ls - c, axis=1) - R)                      # mm, negative = inside the arc
    prog = np.degrees(np.arctan2(Ls[:, 0], R - Ls[:, 1])) / abs(A)
    J = lambda i: None if i is None else i - (i0 - 1)
    jb = J(m['i_b'])
    t = np.array([r['t'] - m['t_cmd'] for r in rows[i0 - 1:]])
    o = {'R_m': R}
    seg = slice(0, (jb if jb is not None else len(P) - 1) + 1)
    ds, ps = d[seg], prog[seg]
    o.update(dev_rms_mm=float(np.sqrt(np.mean(ds ** 2))), dev_mean_mm=float(ds.mean()), dev_min_mm=float(ds.min()), dev_max_mm=float(ds.max()),
             reached_braking=jb is not None)
    for q in (0.25, 0.5, 0.75):
        ii = np.nonzero(ps >= q)[0]
        o[f'dev_at_{int(q * 100)}pct_mm'] = float(ds[ii[0]]) if len(ii) else None
    # divergence onset from the intended circle
    hold = int(round(DIV_HOLD_S / DT))
    out = np.abs(ds) > DIV_MM
    on = None
    for i in range(len(ds)):
        if out[i] and (np.all(out[i:i + hold]) if i + hold <= len(ds) else np.all(out[i:])):
            on = i
            break
    o['onset'] = None if on is None else {'t_s': float(t[on]), 'progress': float(ps[on]), 'sign': 'inside' if ds[on] < 0 else 'outside',
                                          'heading_deg': float(m['h'][i0 - 1 + on]) if i0 - 1 + on < len(m['h']) else None}
    # circle fit on the walking segment (after 30 mm of smoothed travel)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ls[seg], axis=0), axis=1))]
    i_s = int(np.searchsorted(cum, 0.03))
    W = Ls[seg][i_s:]
    if len(W) >= 50:
        f = kasa(W)
        f['meaningful'] = bool(f['resid_rms_mm'] <= 5.0 and f['swept_deg'] >= 30.0)
        h = len(W) // 2
        f['first_half'], f['second_half'] = kasa(W[:h]), kasa(W[h:])
        o['fit'] = f
    else:
        o['fit'] = None
    # marks along the path and the heading-error budget
    def at(tm):
        if tm is None:
            return None
        i = int(np.argmin(np.abs(t - tm)))
        return {'t_s': float(tm), 'xy_mm': (1000 * Ls[i]).tolist(), 'heading_err_deg': float(m['h'][i0 - 1 + i] - abs(A)),
                'dev_mm': float(d[i]), 'progress': float(prog[i])}
    o['marks'] = {k: at(m.get(k2)) for k, k2 in (('brake', 't_brake'), ('touchdown', 't_touchdown'), ('trigger', 't_trigger'), ('hold', 't_hold'))}
    o['heading_frac_at_brake'] = None if jb is None else float(m['h'][m['i_b']] / abs(A))
    end = J(m['i_h']) if m['i_h'] is not None else len(P) - 1
    tgt = np.array([R * math.sin(math.radians(abs(A))), R * (1 - math.cos(math.radians(abs(A))))])
    o['endpoint_err_mm'] = 1000 * float(np.linalg.norm(L[end] - tgt))
    o['end_mm'] = (1000 * L[end]).tolist()
    pts = np.concatenate([P[:end + 1], feet[:end + 1].reshape(-1, 2)])
    span = pts.max(0) - pts.min(0)
    o['floor_w_mm'], o['floor_d_mm'] = 1000 * float(span[0]), 1000 * float(span[1])
    o['floor_area_cm2'] = 1e4 * float(span[0] * span[1])
    o['path_smoothed_every5_mm'] = (1000 * Ls[:end + 1:5]).round(1).tolist()
    o['dev_every5_mm'] = d[:end + 1:5].round(1).tolist()
    return o


def stop_phase(o):
    if o['outcome'] != 'stop' or o.get('t_stop') is None:
        return None
    ts = o['t_stop']
    if o.get('t_brake') is None or ts < o['t_brake']:
        return 'walking'
    if o.get('t_arc_settled') is None or ts < o['t_arc_settled']:
        return 'stopping'
    if o.get('triggered') and ts >= o['t_trigger']:
        return 'hold' if (o.get('t_hold') is not None and ts >= o['t_hold']) else 'correction'
    if o.get('t_hold') is not None and ts >= o['t_hold']:
        return 'hold'
    return 'wait'


def run(ver, cell, seed, A, keep=False):
    import stop_probe as SP
    import postmortem_c91 as PM
    CP.install()
    CP.LAST.clear()
    row, rows, plant = SP.trace(spec(ver), cell, seed, A, keep_qpos=keep)
    info = dict(CP.LAST.get('info', {}))
    o = {'version': ver, 'cell': cell, 'seed': seed, 'angle_deg': A, 'direction': 'left' if A > 0 else 'right', 'standable': row['standable'],
         'outcome': row['outcome'], 'hold_failed': row['hold_failed'], 'unsafe_reason': row['unsafe_reason'] if row['unsafe'] else None}
    if not row['standable'] or not rows:
        return o, row, rows, plant, None, info
    m = PM.marks(row, rows, A)
    r = PM.run_metrics(row, rows, m, abs(A))
    r.pop('feet_at_touchdown', None)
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
    o['path'] = path_metrics(rows, m, A, VERS[ver][0])
    o['stop_phase'] = stop_phase(o)
    return o, row, rows, plant, m, info


def _w(task):
    try:
        return [run(v, task['cell'], task['seed'], task['angle_deg'])[0] for v in VERS]
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def med(v, p=50):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, p)) if v else None


def summ(rows):
    rr = [r for r in rows if 'error' not in r and r.get('standable')]
    P = [r['path'] for r in rr]
    fit = [p['fit'] for p in P if p.get('fit')]
    mf = [f for f in fit if f['meaningful']]
    ons = [p['onset'] for p in P if p.get('onset')]
    hold = [r for r in rr if r.get('t_hold') is not None]
    bud = lambda a, b: med([(r['path']['marks'][b]['heading_err_deg'] - r['path']['marks'][a]['heading_err_deg']) for r in rr
                            if r['path']['marks'].get(a) and r['path']['marks'].get(b)])
    return {
        'scored': len(rr), 'success': sum(r['outcome'] == 'success' for r in rr), 'heading_miss': sum(r['outcome'] == 'heading_miss' for r in rr),
        'hold_fail': sum(r['outcome'] == 'hold_fail' for r in rr), 'stops': sum(r['outcome'] == 'stop' for r in rr),
        'stops_by_phase': {k: sum(r.get('stop_phase') == k for r in rr) for k in ('walking', 'stopping', 'wait', 'correction', 'hold')},
        'stop_reasons': {k: sum(r.get('unsafe_reason') == k for r in rr if r['outcome'] == 'stop') for k in sorted({r.get('unsafe_reason') for r in rr if r['outcome'] == 'stop'})},
        'triggered': sum(r['triggered'] for r in rr),
        'final_abs_err_median': med([abs(r['final_true_err_deg']) for r in rr if r.get('final_true_err_deg') is not None]),
        'final_abs_err_p95': med([abs(r['final_true_err_deg']) for r in rr if r.get('final_true_err_deg') is not None], 95),
        'endpoint_err_mm_median': med([p['endpoint_err_mm'] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'endpoint_err_mm_p90': med([p['endpoint_err_mm'] for r, p in zip(rr, P) if r.get('t_hold') is not None], 90),
        'end_x_mm_median': med([p['end_mm'][0] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'end_y_mm_median': med([p['end_mm'][1] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'floor_area_cm2_median': med([p['floor_area_cm2'] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'floor_area_cm2_p90': med([p['floor_area_cm2'] for r, p in zip(rr, P) if r.get('t_hold') is not None], 90),
        'floor_w_mm_median': med([p['floor_w_mm'] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'floor_d_mm_median': med([p['floor_d_mm'] for r, p in zip(rr, P) if r.get('t_hold') is not None]),
        'time_median_s': med([r['time_to_still_hold_done_s'] for r in rr if r.get('time_to_still_hold_done_s') is not None]),
        'time_p95_s': med([r['time_to_still_hold_done_s'] for r in rr if r.get('time_to_still_hold_done_s') is not None], 95),
        'dev_rms_mm_median': med([p['dev_rms_mm'] for p in P]), 'dev_rms_mm_p90': med([p['dev_rms_mm'] for p in P], 90),
        'dev_mean_mm_median': med([p['dev_mean_mm'] for p in P]), 'dev_min_mm_median': med([p['dev_min_mm'] for p in P]),
        'dev_max_mm_median': med([p['dev_max_mm'] for p in P]),
        'dev_at_25_50_75_mm_median': [med([p[f'dev_at_{q}pct_mm'] for p in P]) for q in (25, 50, 75)],
        'onset_n': len(ons), 'onset_inside': sum(x['sign'] == 'inside' for x in ons),
        'onset_progress_median': med([x['progress'] for x in ons]), 'onset_t_median_s': med([x['t_s'] for x in ons]),
        'onset_heading_median_deg': med([x['heading_deg'] for x in ons]),
        'progress_at_brake_median': med([p['marks']['brake']['progress'] for p in P if p['marks'].get('brake')]),
        'heading_frac_at_brake_median': med([p['heading_frac_at_brake'] for p in P]),
        'fit_n': len(fit), 'fit_meaningful': len(mf), 'R_fit_mm_median_meaningful': med([f['R_fit_mm'] for f in mf]),
        'R_fit_mm_median_all': med([f['R_fit_mm'] for f in fit]), 'fit_resid_rms_mm_median': med([f['resid_rms_mm'] for f in fit]),
        'fit_swept_deg_median': med([f['swept_deg'] for f in fit]),
        'R_fit_first_half_mm_median': med([f['first_half']['R_fit_mm'] for f in fit]), 'R_fit_second_half_mm_median': med([f['second_half']['R_fit_mm'] for f in fit]),
        'heading_err_at_brake_median': med([p['marks']['brake']['heading_err_deg'] for p in P if p['marks'].get('brake')]),
        'budget_median_deg': {'brake_to_touchdown': bud('brake', 'touchdown'), 'touchdown_to_trigger': bud('touchdown', 'trigger'),
                              'trigger_to_hold': bud('trigger', 'hold'), 'touchdown_to_hold_untriggered': med([
                                  r['path']['marks']['hold']['heading_err_deg'] - r['path']['marks']['touchdown']['heading_err_deg'] for r in hold
                                  if not r['triggered'] and r['path']['marks'].get('touchdown') and r['path']['marks'].get('hold')])},
        'abs_err_at_brake_median': med([abs(p['marks']['brake']['heading_err_deg']) for p in P if p['marks'].get('brake')]),
        'abs_err_at_touchdown_median': med([abs(p['marks']['touchdown']['heading_err_deg']) for p in P if p['marks'].get('touchdown')]),
        'abs_err_at_hold_median': med([abs(p['marks']['hold']['heading_err_deg']) for p in P if p['marks'].get('hold')]),
    }


def key(r):
    return (r['cell'], r['seed'], r['angle_deg'])


def paired(rows, a, b, direction='both'):
    ra = {key(r): r for r in rows if r.get('version') == a and r.get('standable') and (direction == 'both' or r['direction'] == direction)}
    tr = {}
    for r in rows:
        if r.get('version') == b and key(r) in ra:
            k = f"{ra[key(r)]['outcome']}->{r['outcome']}"
            tr[k] = tr.get(k, 0) + 1
    g = sum(v for k, v in tr.items() if not k.startswith('success') and k.endswith('->success'))
    l = sum(v for k, v in tr.items() if k.startswith('success->') and not k.endswith('success'))
    n = g + l
    p = 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(g, n + 1)) / 2 ** n)
    p_rev = 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(l, n + 1)) / 2 ** n)
    return {'gained': g, 'lost': l, 'net': g - l, 'p_one_sided_b_better': p, 'p_one_sided_a_better': p_rev,
            'transitions': dict(sorted(tr.items(), key=lambda kv: -kv[1]))}


def verdict(res):
    S = res['by_version']
    a, b = S['R30'], S['R20']
    pr = res['paired']['R30->R20']
    worse_dir = any(b[d]['success'] < a[d]['success'] - 0.05 * a[d]['scored'] for d in ('left', 'right'))
    P1 = pr['both']['net'] >= 1 and pr['both']['p_one_sided_b_better'] <= 0.05 and not worse_dir
    P2 = b['both']['stops'] <= a['both']['stops'] + max(2, 0.02 * a['both']['scored'])
    P3 = b['both']['dev_rms_mm_median'] <= a['both']['dev_rms_mm_median']
    keep30 = (-pr['both']['net'] >= 1 and pr['both']['p_one_sided_a_better'] <= 0.05) or not P2
    v = 'PURSUE_20cm' if (P1 and P2 and P3) else ('KEEP_30cm' if keep30 else 'NEITHER_RADIUS_EXPLAINS')
    return {'P1_success': P1, 'P2_stops': P2, 'P3_path_fit': P3, 'KEEP_30cm_condition': keep30, 'verdict': v}


def plot_paths(rows, fn):
    """equal-scale top-down: intended arc (dashed), every smoothed torso path, braking / final touchdown / trigger marks."""
    from PIL import Image, ImageDraw
    import postmortem_video as V
    f = V.f
    vers = list(VERS)
    pts = np.concatenate([np.array(r['path']['path_smoothed_every5_mm']) for r in rows if r.get('standable') and r.get('path')])
    lo = np.minimum(pts.min(0), [-20, -20]) - 20
    hi = np.maximum(pts.max(0), [320, 320]) + 20
    pw, ph = 560, 560
    sc = min((pw - 60) / (hi[0] - lo[0]), (ph - 70) / (hi[1] - lo[1]))
    W, H = 60 + 2 * pw + 20, 90 + len(vers) * ph
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((14, 8), 'Torso paths at +-90 deg, gait-cycle smoothed, start frame, EQUAL SCALE (mm); right turns mirrored. Black dashed = requested circle; '
           'blue = median path to braking.', fill=(0, 0, 0), font=f(14, True))
    d.text((14, 32), 'Dots: braking start (purple), final touchdown (teal), correction trigger (magenta), HOLD_HOME (black). Grey = path, red = ended in a protective stop.',
           fill=(60, 60, 60), font=f(14))
    d.text((14, 54), 'R20 uses the same c91_0k weights as R30 (radius isolated). B2_20 = different weights (trained at 20 cm): shown separately.', fill=(60, 60, 60), font=f(14))
    MC = {'brake': (120, 70, 220), 'touchdown': (0, 150, 150), 'trigger': (210, 0, 160), 'hold': (0, 0, 0)}
    for i, v in enumerate(vers):
        R = VERS[v][0] * 1000
        for j, dr in enumerate(('left', 'right')):
            x0, y0 = 40 + j * (pw + 10), 80 + i * ph
            XY = lambda p: (x0 + 30 + (p[0] - lo[0]) * sc, y0 + ph - 40 - (p[1] - lo[1]) * sc)
            d.rectangle([x0, y0, x0 + pw, y0 + ph - 10], outline=(200, 200, 200))
            sel = [r for r in rows if r.get('version') == v and r.get('direction') == dr and r.get('standable') and r.get('path')]
            S = summ(sel)
            d.text((x0 + 8, y0 + 4), f"{v}  turn_{dr}(90)   requested R = {R:.0f} mm   success {S['success']}/{S['scored']}, stops {S['stops']}", fill=(0, 0, 0), font=f(14, True))
            d.text((x0 + 8, y0 + 22), f"RMS dev before braking {S['dev_rms_mm_median']:.0f} mm (median); fit meaningful {S['fit_meaningful']}/{S['fit_n']}"
                   + (f", fitted R {S['R_fit_mm_median_all']:.0f} mm" if S['R_fit_mm_median_all'] else ''), fill=(70, 70, 70), font=f(12))
            for g in range(-100, 600, 100):
                if lo[0] <= g <= hi[0]:
                    d.line([XY((g, lo[1])), XY((g, hi[1]))], fill=(240, 240, 240))
                    d.text((XY((g, lo[1]))[0] - 10, XY((g, lo[1]))[1] + 2), f'{g}', fill=(130, 130, 130), font=f(10))
                if lo[1] <= g <= hi[1]:
                    d.line([XY((lo[0], g)), XY((hi[0], g))], fill=(240, 240, 240))
                    d.text((x0 + 4, XY((lo[0], g))[1] - 6), f'{g}', fill=(130, 130, 130), font=f(10))
            for r in sel:
                p = np.array(r['path']['path_smoothed_every5_mm'])
                if len(p) > 1:
                    d.line([XY(q) for q in p], fill=(220, 60, 60) if r['outcome'] == 'stop' else (175, 175, 175), width=1)
            for r in sel:
                for k, c in MC.items():
                    mk = r['path']['marks'].get(k)
                    if mk:
                        x, y = XY(mk['xy_mm'])
                        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=c)
            walks = []
            for r in sel:
                b = r['path']['marks'].get('brake')
                p = np.array(r['path']['path_smoothed_every5_mm'])
                if b is None or len(p) < 4:
                    continue
                nb = min(len(p), int(round(b['t_s'] / 0.1)) + 1)
                if nb < 4:
                    continue
                u = np.linspace(0, 1, nb)
                walks.append(np.c_[np.interp(np.linspace(0, 1, 40), u, p[:nb, 0]), np.interp(np.linspace(0, 1, 40), u, p[:nb, 1])])
            if walks:
                mw = np.median(np.array(walks), 0)
                d.line([XY(q) for q in mw], fill=(255, 255, 255), width=7)
                d.line([XY(q) for q in mw], fill=(20, 60, 200), width=4)
            arc = [(R * math.sin(a), R * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 60)]
            d.line([XY(p) for p in arc], fill=(255, 255, 255), width=6)
            V.dashed(d, [XY(p) for p in arc], (0, 0, 0), 3)
    img.save(fn)


def main_run(workers):
    assert RULE.exists(), 'comparison rule must be frozen first'
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('radius probe: R30 / R20 / B2_20 (+ multi correction)', OFFSET, N, list(VERS), [90])
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * 90.0) for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, N, OFFSET) for sg in (+1, -1)]
    rows, wall = CP.pool(_w, tasks, workers, 'radius')
    res = {'rule_sha256': C.sha(RULE), 'offset': OFFSET, 'n_per_cell': N, 'wall_s': wall, 'errors': sum('error' in r for r in rows),
           'by_version': {v: {d: summ([r for r in rows if r.get('version') == v and (d == 'both' or r.get('direction') == d)]) for d in ('left', 'right', 'both')} for v in VERS},
           'by_version_cell': {v: {cl: summ([r for r in rows if r.get('version') == v and r.get('cell') == cl]) for cl in C.CS.CELL_NAMES} for v in VERS},
           'paired': {f'{a}->{b}': {d: paired(rows, a, b, d) for d in ('left', 'right', 'both')} for a, b in (('R30', 'R20'), ('R30', 'B2_20'), ('R20', 'B2_20'))}}
    res['rule'] = verdict(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    plot_paths([r for r in rows if 'error' not in r], OUT / 'paths_equal_scale.png')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'videos', 'plot'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.mode == 'run':
        r = main_run(a.workers)
        print('errors', r['errors'], 'wall', round(r['wall_s']))
        for v in VERS:
            for d in ('left', 'right', 'both'):
                s = r['by_version'][v][d]
                print(v, d, 'succ', s['success'], '/', s['scored'], 'stops', s['stops'], s['stops_by_phase'], 'miss', s['heading_miss'], 'hf', s['hold_fail'],
                      '|err|', s['final_abs_err_median'], s['final_abs_err_p95'], 'endpt', s['endpoint_err_mm_median'], 'area', s['floor_area_cm2_median'],
                      'rms', s['dev_rms_mm_median'], 'mean', s['dev_mean_mm_median'], 'onset', s['onset_n'], s['onset_inside'], s['onset_progress_median'],
                      'prog@brake', s['progress_at_brake_median'], 'hfrac', s['heading_frac_at_brake_median'], 'fit', s['fit_meaningful'], '/', s['fit_n'],
                      s['R_fit_mm_median_all'], s['R_fit_first_half_mm_median'], s['R_fit_second_half_mm_median'], 't', s['time_median_s'])
        for k, p in r['paired'].items():
            print(k, {d: (p[d]['gained'], p[d]['lost']) for d in p}, p['both']['p_one_sided_b_better'], p['both']['p_one_sided_a_better'])
        print(r['rule'])
    elif a.mode == 'plot':
        rows = json.loads((OUT / 'rows.json').read_text())
        plot_paths([r for r in rows if 'error' not in r], OUT / 'paths_equal_scale.png')
    else:
        import radius_videos
        radius_videos.main()


if __name__ == '__main__':
    main()
