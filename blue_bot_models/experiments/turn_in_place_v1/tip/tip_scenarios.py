"""turn_in_place_v1 evaluation episodes (SIMULATION ONLY). One episode = one signed turn on one (cell, seed).

  turn            settled HOLD_HOME (pre_hold_s) -> turn_left(a) / turn_right(a) -> HOLD_HOME -> post_hold_s of silence
  turn_commands   as `turn`, plus the command semantics during the hold: the SAME turn command re-delivered (duplicate id) at
                  +1 s, a stop_and_stand at +2 s, a turn command with an out-of-range angle at +3 s - none may move the robot;
                  then at +5 s an explicit move_forward(0.25) - forward walking must start only now - and its 5 s hold
Matched conditions: left and right turns of a pair use the SAME (cell, seed) -> identical physics, servo, IMU error and start.
SCORING (simulator ground truth; the controller never sees it): true yaw, torso position, sole positions, foot loads / slip.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tip_sim as SIM  # noqa: E402
from tip_controller import TurnInPlaceV1  # noqa: E402

PRE_HOLD_S, POST_HOLD_S = 1.0, 5.0


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def sole_polys(plant):
    """footprint of each sole: the 4 lowest corners of its box geom, top-down (x, y), ordered around the centre (trace only)."""
    m, d = plant.env.model, plant.env.data
    out = []
    for g in plant.sole_geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
        w = d.geom_xpos[g] + c @ R.T
        low = w[np.argsort(w[:, 2])[:4], :2]
        ctr = low.mean(axis=0)
        out.append(low[np.argsort(np.arctan2(low[:, 1] - ctr[1], low[:, 0] - ctr[0]))])
    return np.array(out)


def run_episode(task, trace=False):
    """task: dict(cell, seed, angle_deg (signed: + = left), scenario='turn', params=None, turn_policy=None). -> row."""
    cell, seed, ang = task['cell'], int(task['seed']), float(task['angle_deg'])
    sc = task.get('scenario', 'turn')
    post_hold = float(task.get('post_hold_s', POST_HOLD_S))
    plant = SIM.TurnPlant(cell, seed)
    tp = None
    if task.get('turn_policy'):
        import tip_policy as TP
        tp = TP.load_turn_policy(task['turn_policy'])
    ctl = TurnInPlaceV1(task.get('params'), turn_policy=tp)
    ctl.begin(plant.obs, plant.yaw())
    dt = plant.dt
    S0 = plant.sim_state()
    p_ref, r_ref = S0['pitch'], S0['roll']
    row = {'cell': cell, 'seed': seed, 'angle_deg': ang, 'direction': 'left' if ang > 0 else 'right', 'scenario': sc,
           'standable': bool(plant.standable), 'friction': plant.friction, 'kp_mean': plant.kp_mean,
           'unsafe': False, 'unsafe_reason': '', 'unsafe_t': None, 'unsafe_phase': '', 'reached_hold': False, 'turn_s': float('nan'),
           'heading_change_deg': float('nan'), 'heading_err_deg': float('nan'), 'imu_change_deg': float('nan'), 'overshoot_deg': 0.0,
           'max_dist_mm': 0.0, 'final_disp_mm': float('nan'), 'slip_turn_mm': float('nan'), 'slip_geom_mm': abs(math.radians(ang)) * SIM.TRACK_HALF * 1000,
           'footprint_err_mm': float('nan'), 'hold_yaw_drift_deg': float('nan'), 'hold_drift_mm': float('nan'), 'hold_foot_slide_mm': float('nan'),
           'hold_liftoffs': 0, 'hold_both_loaded': float('nan'), 'hold_tilt_deg': float('nan'), 'stayed_hold': True, 'steps': 0,
           'k_final': float('nan'), 'guard_err_max_deg': 0.0, 'forward_ok': None, 'walk_starts': 0}
    TR = {k: [] for k in ('t', 'status', 'sub', 'x', 'y', 'yaw', 'h_cmd', 'feet', 'soles', 'load_l', 'load_r', 'qpos')} if trace else None
    st = {'phase': 'pre', 't_cmd': None, 'yaw0': None, 'xy0': None, 'slip0': None, 'feet0': None, 't_hold': None, 'xy_h': None,
          'yaw_h': None, 'feet_h': None, 'n': 0, 'nb': 0, 'tilt': [], 'done_ev': set(), 'walk_t': None}
    t_max = PRE_HOLD_S + 60.0 + 1.2 * abs(ang) + post_hold + (12.0 if sc == 'turn_commands' else 0.0)
    sign = 1.0 if ang > 0 else -1.0
    while True:
        t = plant.env.episode.t
        # ------------------------------------------------------------------ the 'higher-level model'
        if st['phase'] == 'pre' and t >= PRE_HOLD_S - 1e-9:
            S = plant.sim_state()
            st.update(phase='turn', t_cmd=t, yaw0=S['yaw_u'], xy0=S['xy'].copy(), slip0=S['slip_m'].copy(), feet0=S['feet_xy'].copy())
            st['imu0'] = plant.yaw()
            e = ctl.turn_left(abs(ang), command_id='T1') if ang > 0 else ctl.turn_right(abs(ang), command_id='T1')
            if not e['accepted']:
                row['unsafe_reason'] = 'turn rejected: ' + e['why']
                break
        if sc == 'turn_commands' and st['phase'] == 'hold':
            th = t - st['t_hold']
            for key, at, fn in (('dup', 1.0, lambda: (ctl.turn_left(abs(ang), command_id='T1') if ang > 0 else ctl.turn_right(abs(ang), command_id='T1'))),
                                ('stop', 2.0, lambda: ctl.stop_and_stand(command_id='S1')),
                                ('bad', 3.0, lambda: ctl.turn_left(720.0, command_id='T2')),
                                ('fwd', 5.0, lambda: ctl.move_forward(0.25, command_id='F1'))):
                if key not in st['done_ev'] and th >= at - 1e-9:
                    r = fn()
                    st['done_ev'].add(key)
                    if key == 'fwd':
                        st['phase'], st['walk_t'] = 'walk', t
                        row['forward_accepted'] = bool(r['accepted'])
        # ------------------------------------------------------------------ one control tick
        req = ctl.pre_tick(dt)
        obs = plant.apply_reset(req)
        out = ctl.tick(obs, plant.yaw(), dt)
        obs, info = plant.step(out)
        S = plant.sim_state()
        t1 = plant.env.episode.t
        status = ctl.status()
        if TR is not None:
            for k, v in (('t', t1), ('status', status), ('sub', out.get('turn_sub') or ''), ('x', S['xy'][0]), ('y', S['xy'][1]),
                         ('yaw', S['yaw_u']), ('h_cmd', (st['yaw0'] + out['heading_rel']) if (out.get('heading_rel') is not None and st['yaw0'] is not None) else float('nan')),
                         ('feet', S['feet_xy'].copy()), ('soles', sole_polys(plant)), ('load_l', S['load_l']), ('load_r', S['load_r']), ('qpos', plant.env.data.qpos.copy())):
                TR[k].append(v)
        if plant.done:
            row.update(unsafe=True, unsafe_reason=plant.reason, unsafe_t=t1, unsafe_phase=st['phase'])
            break
        if st['phase'] == 'turn':
            rel = S['yaw_u'] - st['yaw0']
            row['overshoot_deg'] = max(row['overshoot_deg'], math.degrees(sign * rel) - abs(ang))
            row['max_dist_mm'] = max(row['max_dist_mm'], 1000 * float(np.linalg.norm(S['xy'] - st['xy0'])))
            if out.get('heading_rel') is not None:
                row['guard_err_max_deg'] = max(row['guard_err_max_deg'], abs(math.degrees(rel - out['heading_rel'])))
            if status == ctl.HOLD_HOME:
                st.update(phase='hold', t_hold=t1, xy_h=S['xy'].copy(), yaw_h=S['yaw_u'], feet_h=S['feet_xy'].copy())
                lt = ctl.last_turn
                row.update(reached_hold=True, turn_s=t1 - st['t_cmd'], heading_change_deg=math.degrees(rel),
                           heading_err_deg=math.degrees(rel) - ang, imu_change_deg=math.degrees(plant.yaw() - st['imu0']),
                           final_disp_mm=1000 * float(np.linalg.norm(S['xy'] - st['xy0'])),
                           slip_turn_mm=1000 * float(np.mean(S['slip_m'] - st['slip0'])), steps=int(lt['n']), k_final=float(lt['k']),
                           pivots=lt['pivots'])
                # footprint: where the soles would be if the start stance had rotated rigidly about the torso start point
                want = np.array([st['xy0'] + _rot(f - st['xy0'], rel) for f in st['feet0']])
                row['footprint_err_mm'] = 1000 * float(np.linalg.norm(S['feet_xy'] - want, axis=1).max())
            elif t1 - st['t_cmd'] > t_max:
                row['unsafe_reason'] = 'no HOLD_HOME (timeout)'
                break
        elif st['phase'] == 'hold':
            if status != ctl.HOLD_HOME:
                row['stayed_hold'] = False
            st['n'] += 1
            st['nb'] += int(S['load_l'] > S['loaded_thr'] and S['load_r'] > S['loaded_thr'])
            st['tilt'].append(math.hypot(S['pitch'] - p_ref, S['roll'] - r_ref))
            row['hold_liftoffs'] += int(S['new_step'])
            row['hold_drift_mm'] = max(0.0 if np.isnan(row['hold_drift_mm']) else row['hold_drift_mm'], 1000 * float(np.linalg.norm(S['xy'] - st['xy_h'])))
            row['hold_foot_slide_mm'] = max(0.0 if np.isnan(row['hold_foot_slide_mm']) else row['hold_foot_slide_mm'],
                                            1000 * float(np.linalg.norm(S['feet_xy'] - st['feet_h'], axis=1).max()))
            row['hold_yaw_drift_deg'] = math.degrees(S['yaw_u'] - st['yaw_h'])
            if sc == 'turn' and t1 - st['t_hold'] >= post_hold - 1e-9:
                break
        elif st['phase'] == 'walk':
            if status == ctl.HOLD_HOME and t1 - st['walk_t'] > 2.0:
                row['forward_ok'] = True
                st['phase'], st['end'] = 'hold2', t1 + 2.0
            elif t1 - st['walk_t'] > 30.0:
                row['forward_ok'] = False
                break
        elif st['phase'] == 'hold2' and t1 >= st['end']:
            break
    if st['n']:
        row['hold_both_loaded'] = st['nb'] / st['n']
        row['hold_tilt_deg'] = float(np.mean(st['tilt']))
    turns = [e for e in ctl.events if e.get('kind') in ('turn_left', 'turn_right') and e.get('accepted')]
    row['walk_starts'] = len([e for e in ctl.sas.events if e.get('kind') == 'walk_start'])
    row['motion_starts'] = len(turns) + row['walk_starts']
    allowed = 1 + int(sc == 'turn_commands' and 'fwd' in st['done_ev'])
    if row['motion_starts'] > allowed:
        row['stayed_hold'] = False
    row['events'] = [dict(e) for e in ctl.events]
    row['episode_s'] = plant.env.episode.t
    if trace:
        row['trace'] = TR
        row['plant'] = plant
    return row


def run_many(tasks, workers=7, label=''):
    import multiprocessing as mp
    t0 = time.time()
    if workers <= 1:
        return [_safe_run(t) for t in tasks]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_safe_run, tasks, chunksize=1)):
            rows.append(r)
            if label and (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)} episodes, {time.time() - t0:.0f} s', flush=True)
    return rows


def _safe_run(task):
    try:
        import os
        os.nice(5)
    except OSError:
        pass
    try:
        return run_episode(task)
    except Exception as ex:                       # an evaluation error is reported, never silently dropped
        import traceback
        return {**{k: task.get(k) for k in ('cell', 'seed', 'angle_deg', 'scenario')}, 'error': repr(ex), 'tb': traceback.format_exc()}


def matched_tasks(seed_set, n, angle_deg, cells=None, scenario='turn', offset=0, **kw):
    """left AND right turn on every (cell, seed): matched conditions."""
    cells = cells or SIM.CELL_NAMES
    return [dict(cell=c, seed=s, angle_deg=sgn * abs(angle_deg), scenario=scenario, **kw)
            for c in cells for s in SIM.seed_list(seed_set, c, n, offset) for sgn in (+1, -1)]
