#!/usr/bin/env python3
"""P90 settle probe (EVALUATION ONLY; p90_0k policy frozen; T91_DEV; nothing trains).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/p90_probe.py signals     # calibration seeds (offset 0, n 6)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/p90_probe.py probe       # fresh seeds (offset 100, n 20 at +-90)
SIGNALS: current controller, +-90. From the start of the settle (the end of the final active step) to 10 s after HOLD_HOME, every
  tick: what the Pi can measure (gyro, gravity, servo positions, servo tracking error) vs simulator truth (both feet loaded, sole
  speed over the floor). Which Pi signals flag "feet still and both loaded"? Thresholds for the Pi settle rule are chosen here.
PROBE (matched pairs): 'current' (P90 step 0), 'long_settle' (settle_hold_s 1.0 -> 2.0, nothing else), 'pi_settle' (+ the Pi-signal
  rule). Episodes run 10 s past HOLD_HOME so a later declaration does not get more room; the SCORED hold is the first 5 s after
  HOLD_HOME, recomputed from the trace exactly like cmp_scenarios (checked against the official 5 s scorer on matched episodes).
  FROM THE FINAL ACTIVE STEP (settle start): sole slide (path length and largest displacement, worse foot) up to the end of the scored
  hold; command -> HOLD_HOME (= command-to-scan: the Pi reports HOLD_HOME and the scan starts); command -> end of the first qualifying
  scored 5 s hold; command -> end of the first PHYSICALLY still 5 s window after the final active step (simulator truth, whether or
  not the controller has declared HOLD_HOME yet). A rule that only starts the clock later moves command-to-scan but not the physical
  stillness; a rule that improves the landing reduces slide from the final step.
OUTPUT results/p90_signals.json, results/p90_probe.json (+ _rows.json)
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
POST = 10.0
LIM = C.C0.HOLD_LIM
VARIANTS = {'current': {}, 'long_settle': {'settle_hold_s': 2.0}, 'pi_settle': {'pi_settle': None}}    # pi_settle filled from signals


# ---------------------------------------------------------------------------------------------------- per-episode analysis
def window_ok(rows, a, n, ref, need_status):
    w = rows[a:a + n]
    if len(w) < n:
        return None
    r0 = rows[a]
    yaw = abs(math.degrees(w[-1]['yaw_true'] - r0['yaw_true'])) <= LIM['yaw']
    drift = max(np.linalg.norm(r['xy'] - r0['xy']) for r in w) * 1000 <= LIM['drift']
    slide = max(np.linalg.norm(r['feet'] - r0['feet'], axis=1).max() for r in w) * 1000 <= LIM['slide']
    loaded = np.mean([r['load_l'] > r['loaded_thr'] and r['load_r'] > r['loaded_thr'] for r in w]) >= LIM['loaded']
    lift = sum(r['new_step'] for r in w) <= LIM['liftoffs']
    tilt = np.mean([math.hypot(r['pitch'] - ref[0], r['roll'] - ref[1]) for r in w]) <= LIM['tilt']
    st = all(r['status'] == 'hold_home' for r in w) if need_status else True
    return {'yaw': yaw, 'drift': drift, 'slide': slide, 'loaded': loaded, 'liftoff': lift, 'tilt': tilt, 'stayed': st}


def analyse(row, rows, angle):
    out = {k: row.get(k) for k in ('cell', 'seed', 'angle_deg', 'direction', 'standable', 'unsafe', 'unsafe_reason', 'outcome',
                                   'turn_s', 'heading_err_deg', 'overshoot_deg')}
    if not row.get('standable', True) or not rows:
        out['outcome'] = 'excluded' if not row.get('standable', True) else out['outcome']
        return out
    i0 = next((i for i, r in enumerate(rows) if r['status'] != 'hold_home'), 0)
    t_cmd = rows[i0]['t'] - DT
    i_set = next((i for i in range(i0, len(rows)) if rows[i]['sub'] == 'settle'), None)
    i_hold = next((i for i in range(i0 + 1, len(rows)) if rows[i]['status'] == 'hold_home'), None)
    ref = row['tilt_ref']
    n5 = int(round(C.HOLD_S / DT))
    sign = 1.0 if angle > 0 else -1.0
    y0 = rows[i0 - 1]['yaw_true'] if i0 > 0 else rows[0]['yaw_true']
    if row['unsafe'] or i_hold is None:
        out['outcome'] = 'stop' if row['unsafe'] else 'no_hold'
        out['t_final_active_s'] = None if i_set is None else rows[i_set]['t'] - t_cmd
        return out
    # SCORED hold, first 5 s after HOLD_HOME (cmp_scenarios: reference = the HOLD_HOME tick, then the following ticks)
    hc = window_ok(rows, i_hold, n5 + 1, ref, need_status=True)
    w = rows[i_hold + 1:i_hold + 1 + n5]
    r0 = rows[i_hold]
    hs = {'hold_yaw_drift_deg': math.degrees(w[-1]['yaw_true'] - r0['yaw_true']),
          'hold_drift_mm': 1000 * max(np.linalg.norm(r['xy'] - r0['xy']) for r in w),
          'hold_foot_slide_mm': 1000 * max(np.linalg.norm(r['feet'] - r0['feet'], axis=1).max() for r in w),
          'hold_both_loaded': float(np.mean([r['load_l'] > r['loaded_thr'] and r['load_r'] > r['loaded_thr'] for r in w])),
          'hold_liftoffs': int(sum(r['new_step'] for r in w)),
          'hold_tilt_deg': float(np.mean([math.hypot(r['pitch'] - ref[0], r['roll'] - ref[1]) for r in w])),
          'stayed_hold': all(r['status'] == 'hold_home' for r in w), 'motion_starts': row.get('motion_starts', 1)}
    head = math.degrees(sign * (r0['yaw_true'] - y0)) - abs(angle)
    checks = C.hold_checks(hs)
    bad = [k for k, v in checks.items() if not v]
    o = 'heading_miss' if abs(head) > C.HEAD_TOL_DEG else ('hold_fail' if bad else 'success')
    out.update(outcome5=o, hold5=hs, hold5_failed=bad, heading_err5_deg=head)
    # from the final active step
    a = i_set if i_set is not None else i_hold
    end = i_hold + n5
    seg = rows[a:end + 1]
    F = np.array([r['feet'] for r in seg])
    path = np.linalg.norm(np.diff(F, axis=0), axis=2).sum(axis=0) * 1000
    disp = np.linalg.norm(F - F[0], axis=1).max(axis=0) * 1000
    pre = rows[a:i_hold + 1]
    Fp = np.array([r['feet'] for r in pre])
    out.update(t_final_active_s=rows[a]['t'] - t_cmd, command_to_scan_s=rows[i_hold]['t'] - t_cmd,
               settle_s=rows[i_hold]['t'] - rows[a]['t'],
               slide_path_from_final_mm=float(path.max()), slide_disp_from_final_mm=float(disp.max()),
               slide_path_before_hold_mm=float((np.linalg.norm(np.diff(Fp, axis=0), axis=2).sum(axis=0) * 1000).max()) if len(Fp) > 1 else 0.0,
               slide_path_in_scored_hold_mm=float((np.linalg.norm(np.diff(np.array([r['feet'] for r in rows[i_hold:end + 1]]), axis=0), axis=2).sum(axis=0) * 1000).max()),
               time_to_first_qualifying_hold_s=(rows[i_hold]['t'] - t_cmd + C.HOLD_S) if o == 'success' else None)
    # first PHYSICALLY still 5 s window after the final active step (no status requirement), heading within 3 deg
    first = None
    for k in range(a, len(rows) - n5, 5):
        hk = math.degrees(sign * (rows[k]['yaw_true'] - y0)) - abs(angle)
        if abs(hk) > C.HEAD_TOL_DEG:
            continue
        c = window_ok(rows, k, n5 + 1, ref, need_status=False)
        if c is not None and all(c.values()):
            first = k
            break
    out['time_to_first_physical_still_s'] = None if first is None else rows[first]['t'] - t_cmd + C.HOLD_S
    out['physical_still_start_vs_hold_s'] = None if first is None else rows[first]['t'] - rows[i_hold]['t']
    return out


def signal_samples(row, rows):
    """per tick from the settle start to the end: Pi signals and truth (subsampled every 2 ticks)."""
    i_set = next((i for i, r in enumerate(rows) if r['sub'] == 'settle'), None)
    if i_set is None or row['unsafe']:
        return []
    n = 75
    out = []
    for i in range(i_set + n, len(rows) - 25, 2):
        dqs = {}
        for w in (25, 50, 75):
            q = np.array([r['q'] for r in rows[i - w:i]])
            h = w // 2
            dqs[w] = float(np.degrees(np.abs(q[h:].mean(0) - q[:h].mean(0))).max())
        win = rows[i - 25:i]
        g = np.array([r['grav'] for r in win])
        ga, gb = g[:12].mean(0), g[12:].mean(0)
        dg = math.degrees(math.acos(float(np.clip(ga @ gb / (np.linalg.norm(ga) * np.linalg.norm(gb)), -1, 1))))
        gy = float(np.linalg.norm(np.mean([r['gyro'] for r in win], axis=0)))
        dq = dqs[25]
        e = rows[i]['track_err']
        fut = rows[i:i + 25]
        fs = max(float(np.linalg.norm(fut[-1]['feet'] - fut[0]['feet'], axis=1).max()) * 1000 / (len(fut) * DT), 0.0)
        out.append({'dq': dq, 'dq50': dqs[50], 'dq75': dqs[75], 'dtilt': dg, 'gyro': gy, 'qd_fd': float(np.degrees(np.abs(rows[i]['q'] - rows[i - 1]['q']).max()) / DT),
                    'trk_asym': float(np.degrees(np.abs(e[:4]).sum() - np.abs(e[4:]).sum())), 'trk_sum': float(np.degrees(np.abs(e).sum())),
                    'both_loaded': bool(rows[i]['load_l'] > rows[i]['loaded_thr'] and rows[i]['load_r'] > rows[i]['loaded_thr']),
                    'load_ratio': float(min(rows[i]['load_l'], rows[i]['load_r']) / max(rows[i]['load_l'] + rows[i]['load_r'], 1e-6)),
                    'foot_speed_next_mm_s': fs, 'status': rows[i]['status'], 'cell': row['cell']})
    return out


# ---------------------------------------------------------------------------------------------------- workers
def _w(task):
    import t91_sim as M
    try:
        spec = M.spec_for('P90', task['variant'])
        row, rows = M.run_traced(spec, task['cell'], task['seed'], task['angle_deg'], post_hold_s=POST)
        res = {'variant': task['vname'], **analyse(row, rows, task['angle_deg'])}
        ev = [e for e in row.get('events', []) if e.get('kind') in ('pi_settle_ok', 'hold_home')]
        res['events'] = ev
        if task.get('signals'):
            res['signals'] = signal_samples(row, rows)
        return res
    except Exception as ex:
        import traceback
        return {'variant': task['vname'], 'cell': task['cell'], 'seed': task['seed'], 'angle_deg': task['angle_deg'], 'error': repr(ex),
                'tb': traceback.format_exc()}


def _check5(task):
    """official 5 s scorer vs the trace recomputation on the same episode."""
    import t91_sim as M
    spec = M.spec_for('P90', task['variant'])
    r5, _ = M.run_traced(spec, task['cell'], task['seed'], task['angle_deg'], post_hold_s=C.HOLD_S)
    r10, rows = M.run_traced(spec, task['cell'], task['seed'], task['angle_deg'], post_hold_s=POST)
    a = analyse(r10, rows, task['angle_deg'])
    keys = ('hold_yaw_drift_deg', 'hold_drift_mm', 'hold_foot_slide_mm', 'hold_both_loaded', 'hold_liftoffs', 'hold_tilt_deg')
    d = {k: (r5[k], a.get('hold5', {}).get(k)) for k in keys} if 'hold5' in a else {}
    return {'pair': (task['cell'], task['seed'], task['angle_deg']), 'official': r5['outcome'], 'recomputed': a.get('outcome5', a['outcome']),
            'max_abs_diff': max((abs(x - y) for x, y in d.values() if x == x and y is not None), default=0.0), 'turn_s': (r5['turn_s'], r10['turn_s'])}


def pool_map(fn, tasks, workers, label):
    import multiprocessing as mp
    out, t0 = [], time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)}, {time.time() - t0:.0f} s', flush=True)
    return out


def tasks(variants, offset, n, angles, signals=False):
    return [dict(vname=v, variant=dict(spec), cell=cl, seed=s, angle_deg=sg * A, signals=signals)
            for v, spec in variants.items() for A in angles for cl in C.CS.CELL_NAMES
            for s in C.seed_list('T91_DEV', cl, n if A == 90 else max(1, n // 3), offset) for sg in (+1, -1)]


# ---------------------------------------------------------------------------------------------------- signals study
def signals(workers):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('P90 settle-signal calibration', 0, 6, ['P90 current'], [90])
    res = pool_map(_w, tasks({'current': {}}, 0, 6, [90], signals=True), workers, 'signals')
    S = [s for r in res if 'signals' in r for s in r['signals']]
    still = np.array([s['foot_speed_next_mm_s'] < 0.3 and s['both_loaded'] for s in S])
    out = {'n_samples': len(S), 'episodes': len(res), 'truth_still_fraction': float(still.mean()) if S else None,
           'definition': 'truth "still" = both feet loaded AND worse sole speed over the next 0.5 s < 0.3 mm/s (simulator only)'}
    # univariate: how well does each Pi signal separate still / not still (rank AUC), and the qd finite difference the Pi would use
    def auc(x, y):
        x, y = np.asarray(x), np.asarray(y, bool)
        if y.all() or (~y).all():
            return None
        r = np.argsort(np.argsort(x))
        return float(1.0 - (r[y].mean() - (y.sum() - 1) / 2) / (~y).sum())     # P(signal smaller when still)
    out['auc_signal_smaller_when_still'] = {k: auc([s[k] for s in S], still) for k in ('dq', 'dq50', 'dq75', 'dtilt', 'gyro', 'qd_fd', 'trk_sum')}
    out['auc_abs_trk_asym_smaller_when_both_loaded'] = auc([abs(s['trk_asym']) for s in S], [s['both_loaded'] for s in S])
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    out['corr_trk_asym_vs_true_load_share'] = corr([abs(s['trk_asym']) for s in S], [s['load_ratio'] for s in S])
    out['both_loaded_fraction'] = float(np.mean([s['both_loaded'] for s in S]))
    grid = []
    for wk, ws in (('dq', 0.5), ('dq50', 1.0), ('dq75', 1.5)):
        for qt in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
            flag = np.array([s[wk] <= qt and s['gyro'] < 0.10 for s in S])
            if flag.sum() == 0:
                continue
            nz = np.array([s['cell'] != 'nominal' for s in S])
            grid.append({'win_s': ws, 'q_still_deg': qt, 'flagged_fraction': float(flag.mean()),
                         'flagged_fraction_noisy_cells': float(flag[nz].mean()),
                         'precision_truth_still': float(still[flag].mean()), 'recall_truth_still': float(flag[still].mean()) if still.any() else None,
                         'moving_when_flagged_mm_s_p95': float(np.quantile([s['foot_speed_next_mm_s'] for s, f in zip(S, flag) if f], 0.95))})
    out['grid'] = grid
    base_flag = np.array([s['gyro'] < 0.10 for s in S])
    out['existing_gyro_test_alone'] = {'flagged_fraction': float(base_flag.mean()), 'precision_truth_still': float(still[base_flag].mean())}
    # choose: the highest precision with recall >= 0.5 (enough to declare within the 6 s settle cap), ties -> looser thresholds
    # choose: recall >= 0.5 in the NOISY cells too (else the rule only ever passes in the noise-free nominal cell and every other
    # settle runs to the 6 s cap), then the highest precision; ties -> the shorter window, then the looser threshold
    ok = [g for g in grid if g['recall_truth_still'] is not None and g['recall_truth_still'] >= 0.5 and g['flagged_fraction_noisy_cells'] >= 0.4]
    best = max(ok, key=lambda g: (round(g['precision_truth_still'], 3), -g['win_s'], g['q_still_deg'])) if ok else None
    out['chosen'] = None if best is None else {'win_s': best['win_s'], 'q_still_deg': best['q_still_deg'], 'tilt_still_deg': 90.0}
    out['tilt_term'] = 'dropped: the gravity-direction change does not separate still from sliding (AUC above), so the rule uses joints + the existing gyro test'
    out['per_cell_truth_still'] = {cl: float(np.mean([st for s, st in zip(S, still) if s['cell'] == cl])) for cl in C.CS.CELL_NAMES
                                   if any(s['cell'] == cl for s in S)}
    out['episode_summary'] = summary([{k: v for k, v in r.items() if k != 'signals'} for r in res])
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'p90_signals.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ('grid', 'episode_summary')}, indent=1, default=float))
    return out


# ---------------------------------------------------------------------------------------------------- probe
def summary(rows):
    out = {}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if 'error' not in r and r.get('outcome') != 'excluded' and (d == 'both' or r.get('direction') == d)]
        o = lambda k: [r.get('outcome5', r['outcome']) for r in rr].count(k)
        q = lambda k, p: C._q([r[k] for r in rr if r.get(k) is not None], p)
        fails = {}
        for r in rr:
            for b in r.get('hold5_failed', []):
                fails[b] = fails.get(b, 0) + 1
        out[d] = {'n': len(rr), 'success': o('success'), 'success_rate': o('success') / max(len(rr), 1), 'stops': o('stop'),
                  'stop_reasons': {k: [r.get('unsafe_reason') for r in rr].count(k) for k in set(r.get('unsafe_reason') for r in rr if r.get('outcome') == 'stop')},
                  'heading_miss': o('heading_miss'), 'hold_fail': o('hold_fail'), 'hold_fail_limits': fails, 'no_hold': o('no_hold'),
                  'excluded': len([r for r in rows if r.get('outcome') == 'excluded' and (d == 'both' or r.get('direction') == d)]),
                  **{f'{k}_{p}': q(k, p) for k in ('slide_path_from_final_mm', 'slide_disp_from_final_mm', 'slide_path_before_hold_mm',
                                                   'slide_path_in_scored_hold_mm', 'command_to_scan_s', 'settle_s', 't_final_active_s',
                                                   'time_to_first_qualifying_hold_s', 'time_to_first_physical_still_s',
                                                   'physical_still_start_vs_hold_s') for p in (50, 95)},
                  'physical_still_found': sum(r.get('time_to_first_physical_still_s') is not None for r in rr)}
    return out


def probe(workers, n90):
    C.assert_blocks()
    C.assert_baseline_hardware()
    sig = json.loads((C.RESULTS / 'p90_signals.json').read_text())
    assert sig['chosen'], 'no Pi settle thresholds chosen'
    V = {k: dict(v) for k, v in VARIANTS.items()}
    V['pi_settle'] = {'pi_settle': sig['chosen']}
    C.book_dev('P90 settle probe', 100, n90, list(V), [90, 45, 15])
    t0 = time.time()
    rows = pool_map(_w, tasks(V, 100, n90, [90, 45, 15]), workers, 'probe')
    chk = pool_map(_check5, [dict(variant=V[v], cell=cl, seed=C.seed_list('T91_DEV', cl, 1, 100)[0], angle_deg=90.0)
                             for v in V for cl in C.CS.CELL_NAMES], workers, 'scorer check')
    res = {'variants': V, 'chosen_from': 'results/p90_signals.json', 'dev_offset': 100, 'n90_per_cell': n90, 'wall_s': time.time() - t0,
           'scorer_check': {'n': len(chk), 'outcome_agree': sum(c['official'] == c['recomputed'] for c in chk),
                            'max_abs_metric_diff': max(c['max_abs_diff'] for c in chk), 'turn_s_agree': all(abs(a - b) < 1e-9 for a, b in [c['turn_s'] for c in chk] if a == a),
                            'rows': chk},
           'by_variant': {}, 'paired_vs_current': {}}
    for v in V:
        for A in (90, 45, 15):
            rr = [r for r in rows if r['variant'] == v and abs(r['angle_deg']) == A]
            res['by_variant'].setdefault(v, {})[str(A)] = summary(rr)
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    cur = {key(r): r for r in rows if r['variant'] == 'current'}
    for v in V:
        if v == 'current':
            continue
        for A in (90, 45, 15):
            tr = {}
            for r in rows:
                if r['variant'] != v or abs(r['angle_deg']) != A or key(r) not in cur or r.get('outcome') == 'excluded':
                    continue
                k = f"{cur[key(r)].get('outcome5', cur[key(r)]['outcome'])}->{r.get('outcome5', r['outcome'])}"
                tr[k] = tr.get(k, 0) + 1
            res['paired_vs_current'].setdefault(v, {})[str(A)] = dict(sorted(tr.items(), key=lambda kv: -kv[1]))
    (C.RESULTS / 'p90_probe_rows.json').write_text(json.dumps(rows, default=float))
    (C.RESULTS / 'p90_probe.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['signals', 'probe'])
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--n90', type=int, default=20)
    a = ap.parse_args()
    if a.mode == 'signals':
        signals(a.workers)
    else:
        r = probe(a.workers, a.n90)
        for v, x in r['by_variant'].items():
            b = x['90']
            print(v, {d: (b[d]['success'], b[d]['n'], b[d]['stops']) for d in ('left', 'right')}, 'slide path p50/p95',
                  round(b['both']['slide_path_from_final_mm_50'], 2), round(b['both']['slide_path_from_final_mm_95'], 2),
                  'scan', round(b['both']['command_to_scan_s_50'], 1), 'qual', b['both']['time_to_first_qualifying_hold_s_50'],
                  'phys', b['both']['time_to_first_physical_still_s_50'])
        print('scorer check', {k: v for k, v in r['scorer_check'].items() if k != 'rows'})


if __name__ == '__main__':
    main()
