#!/usr/bin/env python3
"""Phase 2 DEV hold study (SIMULATION ONLY, evaluation only, CMP_DEV only): where does the 5 s hold foot creep come from?

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/hold_study.py --n 8 --offset 200

For each matched CMP_DEV (cell, seed) it runs
  STAND   the same robot standing in HOLD_HOME from its settled start for 6 s with NO command (stop_and_stand_v1 stand controller,
          which is also what holds A, B and C after every turn): foot creep over the last 5 s, measured exactly like the hold metric;
  TURN    the scored 15 deg turn + 5 s hold for each candidate (as trace_study), adding the stance at HOLD_HOME relative to the
          pre-turn stance (fore-aft foot split and track width in the robot frame) and the direction of the creep (track width
          change vs fore-aft), with the hip-roll servo angle change.
OUTPUT results/phase2/hold_study.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import p2_common as P2  # noqa: E402


def stance(feet, yaw):
    """feet (2, 2) xy -> (fore-aft split, track width) in the robot frame [mm]; feet sorted left/right geometrically."""
    f = np.asarray(feet, float)
    fwd, lft = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    d = f[0] - f[1]
    return 1000 * abs(float(d @ fwd)), 1000 * abs(float(d @ lft))


def stand_worker(task):
    import cmp_scenarios as SC
    plant = CS.TurnPlant(task['cell'], task['seed'])
    if not plant.standable:
        return {'cell': task['cell'], 'seed': task['seed'], 'standable': False}
    ctl = SC.make_controller(task['cand'])
    ctl.begin(plant.obs, plant.yaw())
    dt = plant.dt
    feet, hr, qs = [], [], []
    import motion_trace  # noqa: F401  (same import set as the traced runs)
    e = plant.env
    for i in range(int(round(6.0 / dt))):
        req = ctl.pre_tick(dt)
        obs = plant.apply_reset(req)
        out = ctl.tick(obs, plant.yaw(), dt)
        plant.step(out)
        if plant.done:
            return {'cell': task['cell'], 'seed': task['seed'], 'standable': True, 'stopped': plant.reason}
        S = plant.sim_state()
        feet.append(S['feet_xy'].copy())
        q = np.degrees(np.asarray(e.data.qpos[e.qpos_idx], float) - np.asarray(e.servo.joint_offset, float))
        qs.append(q)
    feet = np.array(feet)
    i1 = int(round(1.0 / dt))
    slide = 1000 * np.linalg.norm(feet[i1:] - feet[i1], axis=2).max()
    q = np.array(qs)
    return {'cell': task['cell'], 'seed': task['seed'], 'standable': True, 'stopped': None, 'stand_slide_mm': float(slide),
            'stand_slide_1s_mm': float(1000 * np.linalg.norm(feet[i1 + 50] - feet[i1], axis=1).max()),
            'stand_joint_move_deg': float(np.abs(q[i1:] - q[i1]).max()), 'stand_hiproll_move_deg': float(np.abs(q[i1:, [0, 4]] - q[i1, [0, 4]]).max())}


def turn_worker(task):
    import motion_trace as MT
    row, rows, plant = MT.trace(task['cand'], task['cell'], task['seed'], task['angle_deg'], post_hold_s=5.0)
    out = {k: row.get(k) for k in ('cand', 'cell', 'seed', 'direction', 'standable', 'unsafe', 'completed', 'hold_foot_slide_mm')}
    if not row.get('completed'):
        return out
    A = MT.analyse(row, rows)
    i0, ih = A['i0'], A['i_hold']
    ft = lambda r: np.array([np.asarray(p, float).reshape(-1, 2).mean(axis=0) for p in r['soles']])
    s0 = stance(ft(rows[i0]), rows[i0]['yaw'])
    sh = stance(ft(rows[ih]), rows[ih]['yaw'])
    se = stance(ft(rows[-1]), rows[-1]['yaw'])
    q = np.array([r['q_servo'] for r in rows])
    out.update(split0_mm=s0[0], track0_mm=s0[1], split_hold_mm=sh[0], track_hold_mm=sh[1], track_change_hold_mm=se[1] - sh[1],
               split_change_hold_mm=se[0] - sh[0], hiproll_change_deg=[float(q[-1, 0] - q[ih, 0]), float(q[-1, 4] - q[ih, 4])],
               hiproll_at_hold_vs_start_deg=[float(q[ih, 0] - q[i0, 0]), float(q[ih, 4] - q[i0, 4])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', nargs='+', default=['A1', 'B1', 'C1'])
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--offset', type=int, default=200)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    P2.log_dev_use('hold_study (same pairs as trace_study)', a.offset, a.n, a.cands, 15.0)
    pairs = [(c, s) for c in CS.CELL_NAMES for s in CS.seed_list('CMP_DEV', c, a.n, a.offset)]
    stand = P2.pool_map(stand_worker, [{'cand': P2.cand('B1'), 'cell': c, 'seed': s} for c, s in pairs], a.workers)
    turns = P2.pool_map(turn_worker, [{'cand': P2.cand(n), 'cell': c, 'seed': s, 'angle_deg': sg * 15.0}
                                      for n in a.cands for c, s in pairs for sg in (1, -1)], a.workers)
    sd = {(r['cell'], r['seed']): r for r in stand}
    res = {'stand_by_cell': {}, 'turn': {}}
    for c in CS.CELL_NAMES:
        g = [r for r in stand if r['cell'] == c and r.get('standable') and not r.get('stopped')]
        res['stand_by_cell'][c] = {'n': len(g), 'slide_med_mm': float(np.median([r['stand_slide_mm'] for r in g])),
                                   'slide_over_3mm': sum(r['stand_slide_mm'] > 3 for r in g),
                                   'hiproll_move_med_deg': float(np.median([r['stand_hiproll_move_deg'] for r in g]))}
    for n in a.cands:
        g = [r for r in turns if r.get('cand') == n and r.get('completed')]
        fail = [r for r in g if r['hold_foot_slide_mm'] > 3]
        ok = [r for r in g if r['hold_foot_slide_mm'] <= 3]
        st_fail = [sd[(r['cell'], r['seed'])].get('stand_slide_mm', np.nan) for r in fail]
        st_ok = [sd[(r['cell'], r['seed'])].get('stand_slide_mm', np.nan) for r in ok]
        med = lambda xs: float(np.nanmedian(xs)) if len(xs) else float('nan')
        both = [(r['hold_foot_slide_mm'], sd[(r['cell'], r['seed'])].get('stand_slide_mm', np.nan)) for r in g]
        x = np.array([b for b in both if np.isfinite(b[1])])
        res['turn'][n] = {
            'completed': len(g), 'hold_fail': len(fail),
            'stand_slide_med_mm_when_hold_fails': med(st_fail), 'stand_slide_med_mm_when_hold_ok': med(st_ok),
            'stand_fails_too_when_hold_fails': int(sum(s > 3 for s in st_fail)),
            'corr_hold_vs_stand_slide': float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) if len(x) > 2 else None,
            'track_change_hold_med_mm': {'fail': med([r['track_change_hold_mm'] for r in fail]), 'ok': med([r['track_change_hold_mm'] for r in ok])},
            'split_change_hold_med_mm': {'fail': med([r['split_change_hold_mm'] for r in fail]), 'ok': med([r['split_change_hold_mm'] for r in ok])},
            'track_at_hold_minus_start_med_mm': {'fail': med([r['track_hold_mm'] - r['track0_mm'] for r in fail]),
                                                 'ok': med([r['track_hold_mm'] - r['track0_mm'] for r in ok])},
            'split_at_hold_med_mm': {'fail': med([r['split_hold_mm'] for r in fail]), 'ok': med([r['split_hold_mm'] for r in ok]),
                                     'start': med([r['split0_mm'] for r in g])},
            'hiproll_change_med_deg': {'fail': med([max(map(abs, r['hiproll_change_deg'])) for r in fail]),
                                       'ok': med([max(map(abs, r['hiproll_change_deg'])) for r in ok])}}
    out = P2.OUT / 'hold_study.json'
    out.write_text(json.dumps({'summary': res, 'stand': stand, 'turns': turns, 'doc': __doc__,
                               'seeds': f'CMP_DEV offset {a.offset}, n={a.n} per cell (the trace_study pairs)'}, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
