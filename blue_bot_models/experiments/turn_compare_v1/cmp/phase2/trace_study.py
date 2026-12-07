#!/usr/bin/env python3
"""Phase 2 DEV trace study (SIMULATION ONLY, evaluation only, CMP_DEV seeds only; CMP_VALID / CMP_FINAL never read).

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/trace_study.py --cands A1 B1 C1 --n 8 --offset 200

Runs the scored episode with the synchronized recorder (motion_trace.trace: the traced episode IS the scored episode) for each
candidate on matched CMP_DEV (cell, seed, left/right) at 15 deg with the full 5 s hold, and reduces every trace to:
  HOLD (after HOLD_HOME): which foot slides, when (time after HOLD_HOME when a foot first passes 1 / 3 mm), the foot's load then,
      the state at HOLD_HOME entry (torso speed, IMU rate, fastest servo, load split), and per joint how far the FINAL TARGET moved
      during the hold (a moving command) versus how far the servo sat from the target it had RECEIVED (servo lag / load deflection);
  TURN: the largest tracking error, split into dead time (final target - received target) and servo lag (received - angle), and
      whether the final target at that tick lies inside the 5-95 % band of the same candidate's completed turns (same direction,
      same time after the command): inside = a reasonable command the servo failed to follow; outside = an unusual command.
OUTPUT results/phase2/trace_study.json (+ per-episode rows). The seed range is logged in results/phase2/dev_seed_ledger.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CMP = HERE.parent
sys.path.insert(0, str(CMP))
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import p2_common as P2  # noqa: E402

JN = [f'{leg}_{j}' for leg in ('left', 'right') for j in ('hip_roll', 'hip_pitch', 'knee', 'ankle')]
DT = 0.02
T_TURN = 3.5                     # seconds of turn trace kept for the command envelope


def worker(task):
    import motion_trace as MT
    cand = task['cand']
    row, rows, plant = MT.trace(cand, task['cell'], task['seed'], task['angle_deg'], post_hold_s=5.0)
    A = MT.analyse(row, rows)
    i0, ih = A['i0'], A['i_hold']
    out = {k: row.get(k) for k in ('cand', 'cell', 'seed', 'angle_deg', 'direction', 'standable', 'unsafe', 'unsafe_reason', 'unsafe_t',
                                   'completed', 'turn_s', 'heading_err_deg', 'end_err_mm', 'hold_foot_slide_mm', 'hold_drift_mm',
                                   'hold_yaw_drift_deg', 'hold_tilt_deg', 'hold_both_loaded', 'hold_liftoffs')}
    if not row.get('standable'):
        return out
    tgt = np.array([r['target'] for r in rows])
    app = np.array([r['applied'] for r in rows])
    qs = np.array([r['q_servo'] for r in rows])
    out['first_trouble'] = A['first_trouble']
    # ---------------- turn: command envelope sample + largest error split
    n_keep = int(T_TURN / DT)
    seg = slice(i0, min(len(rows), i0 + n_keep))
    out['turn_target'] = tgt[seg].round(3).tolist()
    end = ih if ih is not None else len(rows) - 1
    err = np.abs(tgt[i0:end + 1] - qs[i0:end + 1])
    k = int(np.unravel_index(np.argmax(err), err.shape)[0])
    j = int(np.argmax(err[k]))
    ii = i0 + k
    out['turn_max_err'] = {'t': round(k * DT, 3), 'joint': JN[j], 'err': float(err[k, j]), 'dead_time': float(tgt[ii, j] - app[ii, j]),
                           'servo_lag': float(app[ii, j] - qs[ii, j]), 'target': float(tgt[ii, j])}
    lag = np.abs(app[i0:end + 1] - qs[i0:end + 1])
    k2 = int(np.unravel_index(np.argmax(lag), lag.shape)[0])
    j2 = int(np.argmax(lag[k2]))
    out['turn_max_servo_lag'] = {'t': round(k2 * DT, 3), 'joint': JN[j2], 'lag': float(lag[k2, j2]), 'target': float(tgt[i0 + k2, j2])}
    ft = A['first_trouble']
    if ft is not None and ft['signal'].startswith('joint'):
        it = i0 + int(round(ft['t'] / DT))
        jj = JN.index(ft['where'].replace(' ', '_'))
        out['trouble_joint'] = {'t': ft['t'], 'joint': JN[jj], 'k': int(round(ft['t'] / DT)), 'target': float(tgt[it, jj]),
                                'dead_time': float(tgt[it, jj] - app[it, jj]), 'servo_lag': float(app[it, jj] - qs[it, jj])}
    if ih is None:
        return out
    # ---------------- hold
    soles = [np.array([np.asarray(p, float).reshape(-1, 2).mean(axis=0) for p in r['soles']]) for r in rows[ih:]]
    f0 = soles[0]
    y0 = rows[ih]['yaw']
    u = np.array([-math.sin(y0), math.cos(y0)])                    # robot-left axis at HOLD_HOME
    tor = np.array([rows[ih]['x'], rows[ih]['y']])
    side = ['left' if (f - tor) @ u > 0 else 'right' for f in f0]  # geometric (physical) side of each sole
    disp = np.array([[1000 * np.linalg.norm(s[m] - f0[m]) for m in range(len(f0))] for s in soles])   # mm, per tick, per foot
    th = np.arange(len(disp)) * DT
    first = lambda thr: next(((round(float(th[i]), 2), side[int(np.argmax(disp[i]))]) for i in range(len(disp)) if disp[i].max() > thr), None)
    worst = int(np.argmax(disp.max(axis=0)))
    out['hold'] = {
        'slide_mm_by_side': {side[m]: float(disp[:, m].max()) for m in range(len(f0))},
        'slide_first_1mm': first(1.0), 'slide_first_3mm': first(3.0),
        'slide_at_0p5_1_2_5s': [float(disp[min(len(disp) - 1, int(s / DT))].max()) for s in (0.5, 1.0, 2.0, 4.98)],
        'worst_side': side[worst],
        'entry': {'torso_speed_mms': 1000 * float(np.linalg.norm(np.array([rows[ih]['x'] - rows[ih - 1]['x'], rows[ih]['y'] - rows[ih - 1]['y']])) / DT),
                  'gyro': float(rows[ih]['gyro']), 'tilt_deg': float(rows[ih]['tilt_deg']),
                  'load_l': float(rows[ih]['load_l']), 'load_r': float(rows[ih]['load_r']),
                  'servo_err_max': float(np.abs(app[ih] - qs[ih]).max())},
        'target_move_deg': {JN[m]: float(np.abs(tgt[ih:, m] - tgt[ih, m]).max()) for m in range(8)},
        'servo_err_mean_deg': {JN[m]: float(np.abs(app[ih:, m] - qs[ih:, m]).mean()) for m in range(8)},
        'servo_err_change_deg': {JN[m]: float(np.abs((app[ih:, m] - qs[ih:, m]) - (app[ih, m] - qs[ih, m])).max()) for m in range(8)},
        'joint_move_deg': {JN[m]: float(np.abs(qs[ih:, m] - qs[ih, m]).max()) for m in range(8)},
        'min_load': float(min(min(r['load_l'], r['load_r']) for r in rows[ih:])),
        'disp_trace_mm': disp[::5].max(axis=1).round(2).tolist(),
    }
    return out


def summarise(rows):
    S = {}
    for c in sorted({r['cand'] for r in rows}):
        for d in ('left', 'right'):
            rr = [r for r in rows if r['cand'] == c and r['direction'] == d and r.get('standable')]
            done = [r for r in rr if r.get('completed') and 'hold' in r]
            # command envelope from completed turns
            L = min(len(r['turn_target']) for r in done) if done else 0
            env = np.array([r['turn_target'][:L] for r in done]) if done else None
            lo, hi = (np.percentile(env, 5, axis=0), np.percentile(env, 95, axis=0)) if done else (None, None)
            stops = [r for r in rr if r.get('unsafe')]
            tj = []
            for r in stops:
                t = r.get('trouble_joint')
                if t and t['k'] < L:
                    m = JN.index(t['joint'])
                    tj.append({**t, 'inside_completed_band': bool(lo[t['k'], m] - 0.5 <= t['target'] <= hi[t['k'], m] + 0.5),
                               'band': [float(lo[t['k'], m]), float(hi[t['k'], m])], 'seed': r['seed'], 'cell': r['cell'],
                               'reason': r['unsafe_reason']})
            fail = [r for r in done if r['hold_foot_slide_mm'] > 3.0]
            ok = [r for r in done if r['hold_foot_slide_mm'] <= 3.0]
            med = lambda xs: float(np.median(xs)) if xs else float('nan')

            def grp(g):
                if not g:
                    return None
                H = [r['hold'] for r in g]
                return {'n': len(g),
                        'slide_med_mm': med([r['hold_foot_slide_mm'] for r in g]),
                        'first_1mm_s_med': med([h['slide_first_1mm'][0] for h in H if h['slide_first_1mm']]),
                        'first_3mm_s_med': med([h['slide_first_3mm'][0] for h in H if h['slide_first_3mm']]),
                        'slide_at_0p5_1_2_5s_med': [med([h['slide_at_0p5_1_2_5s'][i] for h in H]) for i in range(4)],
                        'worst_side': {s: sum(h['worst_side'] == s for h in H) for s in ('left', 'right')},
                        'worst_side_vs_turn': {'inside (toward turn)': sum(h['worst_side'] == d for h in H),
                                               'outside': sum(h['worst_side'] != d for h in H)},
                        'entry_speed_mms_med': med([h['entry']['torso_speed_mms'] for h in H]),
                        'entry_gyro_med': med([h['entry']['gyro'] for h in H]),
                        'entry_servo_err_max_med': med([h['entry']['servo_err_max'] for h in H]),
                        'target_move_max_med': med([max(h['target_move_deg'].values()) for h in H]),
                        'target_move_by_joint_med': {j: med([h['target_move_deg'][j] for h in H]) for j in JN},
                        'servo_err_change_max_med': med([max(h['servo_err_change_deg'].values()) for h in H]),
                        'joint_move_max_med': med([max(h['joint_move_deg'].values()) for h in H]),
                        'joint_move_by_joint_med': {j: med([h['joint_move_deg'][j] for h in H]) for j in JN},
                        'min_load_med': med([h['min_load'] for h in H]),
                        'turn_s_med': med([r['turn_s'] for r in g]),
                        'by_cell': {cl: sum(r['cell'] == cl for r in g) for cl in CS.CELL_NAMES}}
            S[f'{c}/{d}'] = {'n': len(rr), 'completed': len(done), 'stops': len(stops),
                             'stop_reasons': {k: sum(r['unsafe_reason'] == k for r in stops) for k in {r['unsafe_reason'] for r in stops}},
                             'hold_fail_foot_slide': grp(fail), 'hold_ok': grp(ok), 'stop_trouble_joint': tj,
                             'turn_max_servo_lag_med': {'completed': med([r['turn_max_servo_lag']['lag'] for r in done]),
                                                        'stopped': med([r['turn_max_servo_lag']['lag'] for r in stops if 'turn_max_servo_lag' in r])}}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', nargs='+', default=['A1', 'B1', 'C1'])
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--offset', type=int, default=200)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--out', default=str(P2.OUT / 'trace_study.json'))
    a = ap.parse_args()
    P2.log_dev_use('trace_study', a.offset, a.n, a.cands, a.angle)
    tasks = []
    for name in a.cands:
        cand = P2.cand(name)
        for c in CS.CELL_NAMES:
            for s in CS.seed_list('CMP_DEV', c, a.n, a.offset):
                for sg in (1, -1):
                    tasks.append({'cand': cand, 'cell': c, 'seed': s, 'angle_deg': sg * a.angle})
    t0 = time.time()
    rows = P2.pool_map(worker, tasks, a.workers)
    S = summarise([r for r in rows if 'error' not in r])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'summary': S, 'errors': [r for r in rows if 'error' in r], 'wall_s': time.time() - t0,
                                       'seeds': f'CMP_DEV offset {a.offset}, n={a.n} per cell, 6 cells, left/right, {a.angle:.0f} deg',
                                       'doc': __doc__, 'rows': rows}, default=float))
    print(json.dumps(S, indent=1, default=float)[:20000])


if __name__ == '__main__':
    main()
