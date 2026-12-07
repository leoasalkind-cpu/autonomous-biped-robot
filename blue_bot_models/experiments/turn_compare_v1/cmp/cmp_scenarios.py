"""turn_compare_v1 episodes (SIMULATION ONLY): ONE runner and ONE scorer for all three candidates.

    cand = {'name': 'A1', 'kind': 'pivot', 'policy': <tip .actor.npz>}        turn_in_place_v1 controller (+ its learned residual)
    cand = {'name': 'B1', 'kind': 'arc', 'radius': 0.20, 'params': {...}, 'policy': <arc .actor.npz>}
  turn            settled HOLD_HOME (1 s) -> turn_left(A) / turn_right(A) -> HOLD_HOME -> post_hold_s of silence
  turn_commands   as `turn`, then (in HOLD_HOME) the same turn re-delivered (duplicate id) at +1 s, stop_and_stand at +2 s, an invalid
                  angle at +3 s - none may move it - and an explicit move_forward(0.25) at +5 s (walking must start only then)
MATCHED CONDITIONS: every candidate and both directions run on the same (cell, seed) -> identical physics, servos, IMU error, start.
SCORING (simulator ground truth only; no controller sees it), per episode:
  heading change / error / overshoot past the target (true yaw); completion = reached HOLD_HOME without a protective stop;
  displacement from the start (max during the turn, final); for arcs: deviation of the torso path from the intended arc (max,
  mean) and the error at the intended endpoint (total, along / across the final heading); swept floor area of the whole robot,
  its clearance radius around the start point and its extents; hold stability over post_hold_s (turn_in_place_v1 T6 measures).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402

PRE_HOLD_S, POST_HOLD_S = 1.0, 5.0
SWEEP_EVERY = 5                                 # ticks between swept-area samples (0.1 s; < 8 mm of travel)


def make_controller(cand, walker=None):
    pol = cand.get('policy')
    if cand['kind'] == 'pivot':
        from tip_controller import TurnInPlaceV1
        tp = None
        if pol:
            import tip_policy as TP
            tp = TP.load_turn_policy(pol)
        return TurnInPlaceV1(cand.get('params'), turn_policy=tp, walker=walker)
    from arc_controller import ArcTurnV1
    tp = None
    if pol:
        import arc_policy as AP
        tp = AP.load_arc_policy(pol)
    return ArcTurnV1(cand['radius'], cand.get('params'), turn_policy=tp, walker=walker)


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def run_episode(task, trace=False):
    """task: dict(cand, cell, seed, angle_deg (signed, + = left), scenario='turn', post_hold_s, sweep=True). -> row"""
    cand = task['cand']
    cell, seed, ang = task['cell'], int(task['seed']), float(task['angle_deg'])
    sc = task.get('scenario', 'turn')
    post_hold = float(task.get('post_hold_s', POST_HOLD_S))
    plant = CS.TurnPlant(cell, seed)
    ctl = make_controller(cand)
    ctl.begin(plant.obs, plant.yaw())
    dt = plant.dt
    S0 = plant.sim_state()
    p_ref, r_ref = S0['pitch'], S0['roll']
    R = cand.get('radius')
    A = math.radians(ang)
    row = {'cand': cand['name'], 'kind': cand['kind'], 'radius_m': R, 'cell': cell, 'seed': seed, 'angle_deg': ang,
           'direction': 'left' if ang > 0 else 'right', 'scenario': sc, 'standable': bool(plant.standable),
           'unsafe': False, 'unsafe_reason': '', 'unsafe_t': None, 'unsafe_phase': '', 'reached_hold': False, 'completed': False,
           'turn_s': float('nan'), 'heading_change_deg': float('nan'), 'heading_err_deg': float('nan'), 'overshoot_deg': 0.0,
           'max_dist_mm': 0.0, 'final_disp_mm': float('nan'), 'arc_len_mm': 1000 * R * abs(A) if R else 0.0,
           'arc_dev_max_mm': float('nan'), 'arc_dev_mean_mm': float('nan'), 'end_err_mm': float('nan'), 'end_along_mm': float('nan'),
           'end_across_mm': float('nan'), 'slip_turn_mm': float('nan'), 'footprint_err_mm': float('nan'), 'guard_err_max_deg': 0.0,
           'hold_yaw_drift_deg': float('nan'), 'hold_drift_mm': float('nan'), 'hold_foot_slide_mm': float('nan'), 'hold_liftoffs': 0,
           'hold_both_loaded': float('nan'), 'hold_tilt_deg': float('nan'), 'stayed_hold': True}
    TR = {k: [] for k in ('t', 'status', 'x', 'y', 'yaw', 'qpos')} if trace else None
    st = {'phase': 'pre', 'n': 0, 'nb': 0, 'tilt': [], 'done_ev': set(), 'dev': [], 'k': 0}
    poly = CS.arc_polyline(R, A) if R else None
    sweep = None
    t_max = PRE_HOLD_S + 60.0 + 1.2 * abs(ang) + post_hold + (12.0 if sc == 'turn_commands' else 0.0)
    sign = 1.0 if ang > 0 else -1.0
    while True:
        t = plant.env.episode.t
        if st['phase'] == 'pre' and t >= PRE_HOLD_S - 1e-9:
            S = plant.sim_state()
            st.update(phase='turn', t_cmd=t, yaw0=S['yaw_u'], xy0=S['xy'].copy(), slip0=S['slip_m'].copy(), feet0=S['feet_xy'].copy())
            if task.get('sweep', True):
                sweep = CS.Sweep(plant, st['xy0'], st['yaw0'])
                sweep.add()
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
        req = ctl.pre_tick(dt)
        obs = plant.apply_reset(req)
        out = ctl.tick(obs, plant.yaw(), dt)
        plant.step(out)
        S = plant.sim_state()
        t1 = plant.env.episode.t
        status = ctl.status()
        if TR is not None:
            for k, v in (('t', t1), ('status', status), ('x', S['xy'][0]), ('y', S['xy'][1]), ('yaw', S['yaw_u']), ('qpos', plant.env.data.qpos.copy())):
                TR[k].append(v)
        if plant.done:
            row.update(unsafe=True, unsafe_reason=plant.reason, unsafe_t=t1, unsafe_phase=st['phase'])
            break
        if st['phase'] == 'turn':
            st['k'] += 1
            if sweep is not None and st['k'] % SWEEP_EVERY == 0:
                sweep.add()
            rel = S['yaw_u'] - st['yaw0']
            row['overshoot_deg'] = max(row['overshoot_deg'], math.degrees(sign * rel) - abs(ang))
            P = CS.to_start_frame(S['xy'], st['xy0'], st['yaw0'])
            row['max_dist_mm'] = max(row['max_dist_mm'], 1000 * float(np.linalg.norm(P)))
            if poly is not None:
                st['dev'].append(CS.dist_to_polyline(P, poly))
            if out.get('heading_rel') is not None:
                row['guard_err_max_deg'] = max(row['guard_err_max_deg'], abs(math.degrees(rel - out['heading_rel'])))
            if status == 'hold_home':
                if sweep is not None:
                    sweep.add()
                st.update(phase='hold', t_hold=t1, xy_h=S['xy'].copy(), yaw_h=S['yaw_u'], feet_h=S['feet_xy'].copy())
                row.update(reached_hold=True, completed=True, turn_s=t1 - st['t_cmd'], heading_change_deg=math.degrees(rel),
                           heading_err_deg=math.degrees(rel) - ang, final_disp_mm=1000 * float(np.linalg.norm(P)),
                           slip_turn_mm=1000 * float(np.mean(S['slip_m'] - st['slip0'])), final_xy_mm=(1000 * P).tolist())
                # turn_in_place_v1 T4: soles vs a rigid rotation of the starting stance about the torso start point
                want = np.array([st['xy0'] + _rot(f - st['xy0'], rel) for f in st['feet0']])
                row['footprint_err_mm'] = 1000 * float(np.linalg.norm(S['feet_xy'] - want, axis=1).max())
                if poly is not None:
                    end = CS.arc_point(R, A)
                    d = P - end
                    u = np.array([math.cos(A), math.sin(A)])               # intended final heading in the start frame
                    row.update(arc_dev_max_mm=1000 * max(st['dev']), arc_dev_mean_mm=1000 * float(np.mean(st['dev'])),
                               end_err_mm=1000 * float(np.linalg.norm(d)), end_along_mm=1000 * float(u @ d),
                               end_across_mm=1000 * float(sign * (u[0] * d[1] - u[1] * d[0])))
            elif t1 - st['t_cmd'] > t_max:
                row['unsafe_reason'] = 'no HOLD_HOME (timeout)'
                break
        elif st['phase'] == 'hold':
            if status != 'hold_home':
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
            if status == 'hold_home' and t1 - st['walk_t'] > 2.0:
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
    if sweep is not None:
        row.update(sweep.stats())
    ev = list(ctl.events)
    turns = [e for e in ev if e.get('kind') in ('turn_left', 'turn_right') and e.get('accepted')]
    fwd = [e for e in ev if e.get('kind') == 'move_forward' and e.get('accepted')]
    row['motion_starts'] = len(turns) + len(fwd)
    row['walk_starts'] = len(fwd)
    allowed = 1 + int(sc == 'turn_commands' and 'fwd' in st['done_ev'])
    if row['motion_starts'] > allowed:
        row['stayed_hold'] = False
    row['events'] = [dict(e) for e in ev]
    row['episode_s'] = plant.env.episode.t
    if trace:
        row['trace'] = TR
        row['plant'] = plant
        row['sweep_mask'] = sweep.mask() if sweep is not None else None
        row['start'] = (st.get('xy0'), st.get('yaw0'))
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
    except Exception as ex:
        import traceback
        return {**{k: task.get(k) for k in ('cell', 'seed', 'angle_deg', 'scenario')}, 'cand': task['cand']['name'], 'error': repr(ex),
                'tb': traceback.format_exc()}


def matched_tasks(cand, seed_set, n, angle_deg, cells=None, scenario='turn', offset=0, **kw):
    """left AND right on every (cell, seed): matched conditions (the same list for every candidate)."""
    cells = cells or CS.CELL_NAMES
    return [dict(cand=cand, cell=c, seed=s, angle_deg=sg * abs(angle_deg), scenario=scenario, **kw)
            for c in cells for s in CS.seed_list(seed_set, c, n, offset) for sg in (+1, -1)]
