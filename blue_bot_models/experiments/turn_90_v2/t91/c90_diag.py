#!/usr/bin/env python3
"""C90 diagnostics (EVALUATION ONLY; c90_0k policy frozen; T91_DEV; nothing trains).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/c90_diag.py sensing    # offset 200: sensed vs true heading
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/c90_diag.py brake      # offset 300: rate-aware braking screen
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/c90_diag.py confirm    # offset 400: chosen braking vs current
WHAT BRAKING USES (turn_90_v1 ArcTurn90._brake_check, C90 settings brake_on_heading True, brake_tau_s 0, brake_margin_deg 2):
  heading  = the controller's `yaw` input = the BNO055 fused heading model (TurnPlant.yaw(): true x (1 + scale) + drift + noise);
             progress = yaw - yaw at the command
  rate     = the controller's own difference of that heading over rate_win_s (0.5 s); with brake_tau_s 0 the rate is NOT used
  gate     = odometry from its own commands >= min_frac x the arc length (0.5)
  brake when progress (+ rate x tau) >= target - margin; the stand controller then brakes, steps in place (inplace_s 1.0) and settles.
SENSING: every episode logs, at braking start and at HOLD_HOME entry, true heading, sensed heading, rotation rate (true over one gait
  cycle; the controller's sensed 0.5 s rate; gyro . up) and the final error. The same pairs are rerun with the TRUE yaw given to the
  controller (simulation-only): the difference in heading misses is the share of error that comes from sensing.
BRAKE: rate-aware braking with the policy frozen (brake_tau_s > 0, two rate sources), then the best screen variant is confirmed on
  fresh pairs. Underturns and overshoots are reported for left and right separately.
OUTPUT results/c90_sensing.json, results/c90_brake_screen.json, results/c90_brake_confirm.json (+ _rows.json)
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

DT = 0.02
SCREEN = {'current': {},
          'tau0.2_m1_hdg': {'brake_tau_s': 0.2, 'brake_margin_deg': 1.0},
          'tau0.3_m0.5_hdg': {'brake_tau_s': 0.3, 'brake_margin_deg': 0.5},
          'tau0.2_m1_gyro': {'brake_tau_s': 0.2, 'brake_margin_deg': 1.0, 'rate_source': 'gyro'},
          'tau0.3_m0.5_gyro': {'brake_tau_s': 0.3, 'brake_margin_deg': 0.5, 'rate_source': 'gyro'},
          'tau0.15_m2_gyro': {'brake_tau_s': 0.15, 'brake_margin_deg': 2.0, 'rate_source': 'gyro'}}


def marks(rows, sign, cmd_i):
    def head(i, key):
        return math.degrees(sign * (rows[i][key] - rows[cmd_i - 1][key])) if cmd_i > 0 else math.degrees(sign * (rows[i][key] - rows[0][key]))

    def rate_true(i, half=13):
        a, b = max(0, i - half), min(len(rows) - 1, i + half)
        return math.degrees(sign * (rows[b]['yaw_true'] - rows[a]['yaw_true'])) / max((b - a) * DT, 1e-9)

    def rate_trail(i, key, n=25):
        a = max(0, i - n)
        return math.degrees(sign * (rows[i][key] - rows[a][key])) / max((i - a) * DT, 1e-9)

    def gyro_up(i):
        g = rows[i]['grav']
        return math.degrees(sign * float(rows[i]['gyro'] @ (-g / max(np.linalg.norm(g), 1e-9))))

    def at(i):
        if i is None:
            return None
        ht, hs = head(i, 'yaw_true'), head(i, 'yaw_sensed')
        return {'t': rows[i]['t'] - rows[cmd_i]['t'], 'true_deg': ht, 'sensed_deg': hs, 'sensed_minus_true_deg': hs - ht,
                'rate_true_dps': rate_true(i), 'rate_true_trailing_dps': rate_trail(i, 'yaw_true'),
                'rate_sensed_ctl_dps': rate_trail(i, 'yaw_sensed'), 'rate_gyro_dps': gyro_up(i)}
    i_b = next((i for i in range(cmd_i + 1, len(rows)) if rows[i]['sas_mode'] == 'stopping' and rows[i - 1]['sas_mode'] == 'walking'), None)
    i_h = next((i for i in range(cmd_i + 1, len(rows)) if rows[i]['status'] == 'hold_home'), None)
    return at(i_b), at(i_h)


def _w(task):
    import t91_sim as M
    try:
        spec = M.spec_for('C90', task['variant'])
        row, rows = M.run_traced(spec, task['cell'], task['seed'], task['angle_deg'], truth_heading=task.get('truth', False))
        out = {k: row.get(k) for k in ('cell', 'seed', 'angle_deg', 'direction', 'standable', 'unsafe', 'unsafe_reason', 'outcome',
                                       'hold_failed', 'turn_s', 'heading_err_deg', 'overshoot_deg', 'hold_foot_slide_mm', 'end_err_mm',
                                       'clearance_radius_mm', 'swept_area_cm2', 'arc_dev_max_mm', 'reached_hold', 'truth_heading')}
        out['variant'] = task['vname']
        if rows and row.get('standable', True):
            sign = 1.0 if task['angle_deg'] > 0 else -1.0
            ci = next((i for i, r in enumerate(rows) if r['status'] != 'hold_home'), 0)
            b, h = marks(rows, sign, ci)
            out['at_brake'], out['at_hold'] = b, h
            ev = [e for e in row.get('events', []) if e.get('kind') == 'brake_on_heading']
            out['brake_by'] = 'heading' if ev else ('odometry' if b is not None else None)
            if h is not None:
                out['final_true_err_deg'] = h['true_deg'] - abs(task['angle_deg'])
                out['final_sensed_err_deg'] = h['sensed_deg'] - abs(task['angle_deg'])
                out['added_after_brake_true_deg'] = None if b is None else h['true_deg'] - b['true_deg']
        return out
    except Exception as ex:
        import traceback
        return {'variant': task['vname'], 'cell': task['cell'], 'seed': task['seed'], 'angle_deg': task['angle_deg'], 'error': repr(ex),
                'tb': traceback.format_exc()}


def pool_map(fn, tasks, workers, label):
    import multiprocessing as mp
    out, t0 = [], time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)}, {time.time() - t0:.0f} s', flush=True)
    return out


def make_tasks(variants, offset, n90, nreg, truth=False):
    return [dict(vname=v, variant=dict(spec), truth=truth, cell=cl, seed=s, angle_deg=sg * A)
            for v, spec in variants.items() for A, n in ((90, n90), (45, nreg), (15, nreg)) if n
            for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, n, offset) for sg in (+1, -1)]


def summ(rows):
    out = {}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if 'error' not in r and r.get('outcome') != 'excluded' and (d == 'both' or r.get('direction') == d)]
        o = lambda k: [r['outcome'] for r in rr].count(k)
        fe = [r['final_true_err_deg'] for r in rr if r.get('final_true_err_deg') is not None]
        miss = [r for r in rr if r['outcome'] == 'heading_miss']
        q = lambda v, p: C._q(v, p) if v else None
        out[d] = {'n': len(rr), 'success': o('success'), 'success_rate': o('success') / max(len(rr), 1), 'stops': o('stop'),
                  'stop_reasons': {k: [r['unsafe_reason'] for r in rr if r['outcome'] == 'stop'].count(k) for k in
                                   set(r['unsafe_reason'] for r in rr if r['outcome'] == 'stop')},
                  'heading_miss': len(miss), 'underturn_miss': sum(r['heading_err_deg'] * (1 if r['angle_deg'] > 0 else -1) < 0 for r in miss),
                  'overshoot_miss': sum(r['heading_err_deg'] * (1 if r['angle_deg'] > 0 else -1) > 0 for r in miss),
                  'hold_fail': o('hold_fail'), 'no_hold': o('no_hold'),
                  'final_err_median_deg': q(fe, 50), 'final_err_p05_deg': q(fe, 5), 'final_err_p95_deg': q(fe, 95),
                  'final_abs_err_p95_deg': q([abs(x) for x in fe], 95),
                  'turn_s_median': q([r['turn_s'] for r in rr if r.get('turn_s') == r.get('turn_s') and r.get('turn_s') is not None], 50),
                  'end_err_mm_p95': q([r['end_err_mm'] for r in rr if r.get('end_err_mm') == r.get('end_err_mm') and r.get('end_err_mm') is not None], 95),
                  'clearance_radius_p95_mm': q([r['clearance_radius_mm'] for r in rr if r.get('clearance_radius_mm') is not None], 95),
                  'brake_by_heading': sum(r.get('brake_by') == 'heading' for r in rr)}
        for key in ('at_brake', 'at_hold'):
            xs = [r[key] for r in rr if r.get(key)]
            out[d][key] = {f: q([x[f] for x in xs], 50) for f in ('t', 'true_deg', 'sensed_deg', 'sensed_minus_true_deg', 'rate_true_dps',
                                                                  'rate_true_trailing_dps', 'rate_sensed_ctl_dps', 'rate_gyro_dps')} if xs else None
            if xs:
                out[d][key]['sensed_minus_true_abs_p95_deg'] = q([abs(x['sensed_minus_true_deg']) for x in xs], 95)
    return out


def by_angle(rows):
    return {str(A): summ([r for r in rows if abs(r['angle_deg']) == A]) for A in (90, 45, 15) if any(abs(r['angle_deg']) == A for r in rows)}


def paired(rows_a, rows_b):
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    A = {key(r): r for r in rows_a if 'error' not in r}
    tr = {}
    for r in rows_b:
        if 'error' in r or key(r) not in A or r.get('outcome') == 'excluded':
            continue
        k = f"{A[key(r)]['outcome']}->{r['outcome']}"
        tr[k] = tr.get(k, 0) + 1
    return dict(sorted(tr.items(), key=lambda kv: -kv[1]))


def sensing(workers, n90):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('C90 sensing diagnostic', 200, n90, ['C90 current (IMU)', 'C90 current (true heading, sim-only)'], [90, 45, 15])
    t0 = time.time()
    rows = pool_map(_w, make_tasks({'imu': {}}, 200, n90, 6) + make_tasks({'truth': {}}, 200, n90, 6, truth=True), workers, 'sensing')
    imu = [r for r in rows if r['variant'] == 'imu']
    tru = [r for r in rows if r['variant'] == 'truth']
    # how much of the final error is the sensing error at HOLD_HOME? (IMU episodes: final true error vs sensed - true at hold)
    pts = [(r['final_true_err_deg'], r['at_hold']['sensed_minus_true_deg'], r['final_sensed_err_deg']) for r in imu
           if r.get('final_true_err_deg') is not None and abs(r['angle_deg']) == 90]
    fe, se, fs = (np.array(x) for x in zip(*pts)) if pts else (np.zeros(0),) * 3
    res = {'what_braking_uses': __doc__.split('WHAT BRAKING USES')[1].split('SENSING:')[0].strip(),
           'dev_offset': 200, 'n90_per_cell': n90, 'wall_s': time.time() - t0,
           'imu': by_angle(imu), 'truth_heading': by_angle(tru),
           'paired_imu_to_truth': {str(A): paired([r for r in imu if abs(r['angle_deg']) == A], [r for r in tru if abs(r['angle_deg']) == A])
                                   for A in (90, 45, 15)},
           'error_budget_90': {'n': int(len(fe)), 'final_true_err_sd_deg': float(fe.std()) if len(fe) else None,
                               'sensing_err_at_hold_sd_deg': float(se.std()) if len(se) else None,
                               'final_sensed_err_sd_deg': float(fs.std()) if len(fs) else None,
                               'corr_final_true_err_vs_sensing_err': float(np.corrcoef(fe, -se)[0, 1]) if len(fe) > 2 else None,
                               'note': 'final true error = final sensed error - (sensed - true): if the controller ends near its own sensed '
                                       'target, the true error mirrors the sensing error'}}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'c90_sensing_rows.json').write_text(json.dumps(rows, default=float))
    (C.RESULTS / 'c90_sensing.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def screen(workers, n90):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('C90 rate-aware braking screen', 300, n90, list(SCREEN), [90, 45, 15])
    t0 = time.time()
    rows = pool_map(_w, make_tasks(SCREEN, 300, n90, 4), workers, 'screen')
    res = {'variants': SCREEN, 'dev_offset': 300, 'n90_per_cell': n90, 'wall_s': time.time() - t0,
           'by_variant': {v: by_angle([r for r in rows if r['variant'] == v]) for v in SCREEN},
           'paired_vs_current': {v: {str(A): paired([r for r in rows if r['variant'] == 'current' and abs(r['angle_deg']) == A],
                                                    [r for r in rows if r['variant'] == v and abs(r['angle_deg']) == A]) for A in (90, 45, 15)}
                                 for v in SCREEN if v != 'current'}}
    cur = res['by_variant']['current']
    def score(v):
        b = res['by_variant'][v]
        reg_ok = all(b[A]['both']['success'] >= cur[A]['both']['success'] - 3 and b[A]['both']['stops'] <= cur[A]['both']['stops'] + 1 for A in ('45', '15'))
        return (reg_ok and b['90']['both']['stops'] <= cur['90']['both']['stops'] + 2, b['90']['both']['success'], -b['90']['both']['stops'])
    best = max([v for v in SCREEN if v != 'current'], key=score)
    res['chosen'] = best
    res['rule'] = ('highest +-90 success among variants whose +-90 stops <= current + 2 and whose 45 / 15 deg success >= current - 3 and '
                   'stops <= current + 1 (fixed before the screen ran); confirmed on fresh pairs before use')
    (C.RESULTS / 'c90_brake_screen_rows.json').write_text(json.dumps(rows, default=float))
    (C.RESULTS / 'c90_brake_screen.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def confirm(workers, n90):
    C.assert_blocks()
    C.assert_baseline_hardware()
    scr = json.loads((C.RESULTS / 'c90_brake_screen.json').read_text())
    V = {'current': {}, scr['chosen']: SCREEN[scr['chosen']]}
    C.book_dev('C90 braking confirmation', 400, n90, list(V), [90, 45, 15])
    t0 = time.time()
    rows = pool_map(_w, make_tasks(V, 400, n90, 10), workers, 'confirm')
    res = {'variants': V, 'dev_offset': 400, 'n90_per_cell': n90, 'wall_s': time.time() - t0,
           'by_variant': {v: by_angle([r for r in rows if r['variant'] == v]) for v in V},
           'paired_vs_current': {str(A): paired([r for r in rows if r['variant'] == 'current' and abs(r['angle_deg']) == A],
                                                [r for r in rows if r['variant'] == scr['chosen'] and abs(r['angle_deg']) == A]) for A in (90, 45, 15)}}
    (C.RESULTS / 'c90_brake_confirm_rows.json').write_text(json.dumps(rows, default=float))
    (C.RESULTS / 'c90_brake_confirm.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def show(res, key='by_variant'):
    for v, x in res[key].items() if key in res else [('imu', res['imu']), ('truth', res['truth_heading'])]:
        for A, s in x.items():
            L, R = s['left'], s['right']
            print(f"{v:18s} {A:>2s}  L {L['success']}/{L['n']} R {R['success']}/{R['n']}  stops {L['stops']}/{R['stops']}  miss under/over "
                  f"L {L['underturn_miss']}/{L['overshoot_miss']} R {R['underturn_miss']}/{R['overshoot_miss']}  err p05/50/95 "
                  f"{s['both']['final_err_p05_deg']}/{s['both']['final_err_median_deg']}/{s['both']['final_err_p95_deg']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['sensing', 'brake', 'confirm'])
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--n90', type=int, default=None)
    a = ap.parse_args()
    if a.mode == 'sensing':
        r = sensing(a.workers, a.n90 or 20)
        show(r, key='none')
        print(json.dumps(r['error_budget_90'], indent=1), json.dumps(r['paired_imu_to_truth'], indent=1))
    elif a.mode == 'brake':
        r = screen(a.workers, a.n90 or 10)
        show(r)
        print('chosen', r['chosen'])
    else:
        show(confirm(a.workers, a.n90 or 20))


if __name__ == '__main__':
    main()
