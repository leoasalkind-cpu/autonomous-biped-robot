"""stop_and_stand_v1 evaluation scenarios (SIMULATION ONLY). One episode = one scenario on one (cell, seed).

  goal_short      move_forward(0.25) -> stands -> 5 s hold
  goal_long       move_forward(1.0)  -> stands -> 5 s hold
  stop_startup    move_forward(1.0); stop_and_stand() at t ~ U(0.5, 2.0) s (startup correction active) -> 5 s hold
  stop_left       move_forward(1.0); stop_and_stand() when the gait clock reaches a point of the LEFT swing (phase U(0.10, 0.40))
                  after t ~ U(5, 7) s (cruising at 0.070) -> 5 s hold
  stop_right      same, RIGHT swing (phase U(0.60, 0.90))
  stop_steady     move_forward(1.0); stop_and_stand() at t ~ U(6, 9) s (any phase) -> 5 s hold
  hold_long       as stop_steady, then LONG_HOLD_S of silence (outlasts every timer of the cancelled 1 m goal)
  repeat_restart  move_forward(1.0, id A); stop (id S1) at U(6, 9) s; +0.3 s stop again (S2, during the transition);
                  +2.0 s re-delivered move_forward(1.0, id A) (duplicate of the cancelled command); +3.0 s stop (S3) and a
                  re-delivered S1; 5 s after 'standing': explicit restart move_forward(0.25, id B) -> stands -> 5 s hold
Hold durations are evaluation settings only (the controller has no hold timer).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sas_sim as SIM  # noqa: E402
from sas_controller import StopAndStandV1  # noqa: E402

SCENARIOS = ['goal_short', 'goal_long', 'stop_startup', 'stop_left', 'stop_right', 'stop_steady', 'hold_long', 'repeat_restart']
HOLD_S = 5.0
LONG_HOLD_S = 60.0
SETTLE_TIMEOUT_S = 8.0


def _fwd_lat(xy, origin, heading):
    a = np.array([math.cos(heading), math.sin(heading)])
    d = np.asarray(xy) - origin
    return float(a @ d), float(np.array([-a[1], a[0]]) @ d)


def run_episode(task, trace=False):
    """task: dict(scenario, cell, seed, params=None, stand_policy=None, hold_s, long_hold_s). -> row (dict)."""
    sc, cell, seed = task['scenario'], task['cell'], int(task['seed'])
    hold_s, long_hold = float(task.get('hold_s', HOLD_S)), float(task.get('long_hold_s', LONG_HOLD_S))
    rng = np.random.default_rng([seed, SCENARIOS.index(sc)])
    plant = SIM.SimPlant(cell, seed)
    sp = None
    if task.get('stand_policy'):
        import sas_policy as SP
        sp = SP.load_stand_policy(task['stand_policy'])
    ctl = StopAndStandV1(task.get('params'), stand_policy=sp)
    ctl.begin(plant.obs, plant.yaw())
    dt = plant.dt
    s0 = plant.sim_state()
    p_ref, r_ref = s0['pitch'], s0['roll']
    t_stop_at = float(rng.uniform(0.5, 2.0)) if sc == 'stop_startup' else float(rng.uniform(5.0, 7.0)) \
        if sc in ('stop_left', 'stop_right') else float(rng.uniform(6.0, 9.0))
    swing = task.get('stop_at_swing') or ('left' if sc == 'stop_left' else 'right' if sc == 'stop_right' else None)
    u_phase = float(rng.uniform(0.10, 0.40)) if swing == 'left' else float(rng.uniform(0.60, 0.90))
    dist = 0.25 if sc == 'goal_short' else 1.0
    row = {'scenario': sc, 'cell': cell, 'seed': seed, 'standable': bool(plant.standable), 'stop_requested': False,
           'unsafe_before_stop': False, 'unsafe_after_stop': False, 'unsafe_reason': '', 'unsafe_t': None, 'settle_s': None,
           'travel_after_stop_m': float('nan'), 'goal_err_m': float('nan'), 'lateral_err_m': float('nan'), 'drift_m': float('nan'),
           'foot_slide_m': float('nan'), 'liftoffs_standing': 0, 'both_loaded_frac': float('nan'), 'pitch_change_deg': float('nan'),
           'roll_change_deg': float('nan'), 'knee_asym_deg': float('nan'), 'restart_ok': False, 'stayed_standing': True,
           'report_both_loaded': None, 'stop_phase': None, 'stop_swing_sim': None, 'v_cmd_at_stop': None, 'odo_err_m': float('nan'),
           'est_at_stop_m': float('nan'), 'fwd_at_stop_m': float('nan'), 'distance_m': dist if sc.startswith('goal') else None}
    st = {'phase': 'walk', 'walk_origin': None, 'walk_heading': None, 't_req': None, 'xy_req': None, 't_stand': None,
          'xy_stand': None, 'feet_stand': None, 'n_hold': 0, 'n_both': 0, 'pitch': [], 'roll': [], 'knee': [], 'drift': 0.0,
          'slide': 0.0, 'end_t': None, 'events_done': set(), 'restart_t': None, 'walks': 0}
    TR = {k: [] for k in ('t', 'status', 'cmd', 'amp', 'x', 'y', 'pitch', 'roll', 'load_l', 'load_r', 'phase', 'qpos')} if trace else None
    ctl.move_forward(dist, command_id='A')
    t_max = 120.0 if sc != 'hold_long' else 60.0 + long_hold
    prev_status = ctl.status()
    while True:
        t = plant.env.episode.t
        status = ctl.status()
        # ---------------------------------------------------------- scripted commands from the 'higher-level model'
        if st['phase'] == 'walk' and sc not in ('goal_short', 'goal_long'):
            fire = False
            if swing is not None:
                ph = float(math.atan2(plant.obs[93], plant.obs[94]) / (2 * math.pi)) % 1.0
                if t >= t_stop_at:
                    prev = st.get('ph_prev')
                    if prev is not None and ((prev <= u_phase < ph) or (ph < prev and (u_phase > prev or u_phase < ph))):
                        fire = True
                    st['ph_prev'] = ph
            elif t >= t_stop_at:
                fire = True
            if fire and status == ctl.WALKING:
                ctl.stop_and_stand(command_id='S1')
        if sc == 'repeat_restart' and st['t_req'] is not None:
            tr_ = t - st['t_req']
            for key, at, fn in (('S2', 0.3, lambda: ctl.stop_and_stand(command_id='S2')),
                                ('A_dup', 2.0, lambda: ctl.move_forward(1.0, command_id='A')),
                                ('S3', 3.0, lambda: (ctl.stop_and_stand(command_id='S3'), ctl.stop_and_stand(command_id='S1')))):
                if key not in st['events_done'] and tr_ >= at:
                    fn()
                    st['events_done'].add(key)
            if st['phase'] == 'hold' and st['t_stand'] is not None and t - st['t_stand'] >= hold_s and 'B' not in st['events_done']:
                ctl.move_forward(0.25, command_id='B')
                st['events_done'].add('B')
                st['restart_t'] = t
        # ---------------------------------------------------------- one control tick
        req = ctl.pre_tick(dt)
        obs = plant.apply_reset(req)
        if req['reset_clock']:
            S = plant.sim_state()
            st['walk_origin'], st['walk_heading'] = S['xy'].copy(), plant.yaw()
            st['walks'] += 1
            if st['walks'] > 1:
                st['phase'] = 'walk2'
        out = ctl.tick(obs, plant.yaw(), dt)
        # stop request (explicit or the goal's own braking) - recorded at the tick it happened
        new_ev, st['ev_ptr'] = ctl.events[st.get('ev_ptr', 0):], len(ctl.events)
        for e in [e for e in new_ev if e.get('kind') == 'stop_begin']:
            S = plant.sim_state()
            if st['phase'] == 'walk' and st['t_req'] is None:
                st['t_req'], st['xy_req'] = t, S['xy'].copy()
                row['stop_requested'] = True
                row['stop_phase'] = float(out['phase'])
                row['v_cmd_at_stop'] = float(e['v_cmd'])
                lo = [S['load_l'] < S['air_thr'], S['load_r'] < S['air_thr']]
                row['stop_swing_sim'] = 'left' if lo[0] and not lo[1] else 'right' if lo[1] and not lo[0] else 'none' if not any(lo) else 'both'
                f, _ = _fwd_lat(S['xy'], st['walk_origin'], st['walk_heading'])
                row['fwd_at_stop_m'] = f
                row['est_at_stop_m'] = float(ctl.stop['est0'])
                row['est_cmd_at_stop_m'] = float(ctl.stop['est0_cmd'])
                row['est_kin_at_stop_m'] = float(ctl.stop['est0_kin'])
                row['stop_reason'] = e['reason']
            elif st['phase'] == 'walk2':
                st['t_req2'] = t
        obs, info = plant.step(out)
        S = plant.sim_state()
        t1 = plant.env.episode.t
        status = ctl.status()
        if TR is not None:
            for k, v in (('t', t1), ('status', status), ('cmd', out['cmd']), ('amp', out['amp']), ('x', S['xy'][0]), ('y', S['xy'][1]),
                         ('pitch', S['pitch'] - p_ref), ('roll', S['roll'] - r_ref), ('load_l', S['load_l']), ('load_r', S['load_r']),
                         ('phase', out['phase']), ('qpos', plant.env.data.qpos.copy())):
                TR[k].append(v)
        if plant.done:
            row['unsafe_reason'], row['unsafe_t'] = plant.reason, t1
            if st['t_req'] is None:
                row['unsafe_before_stop'] = True
            else:
                row['unsafe_after_stop'] = True
            break
        # ---------------------------------------------------------- standing report + hold measurements
        if st['phase'] == 'walk' and st['t_req'] is not None and status == ctl.STANDING and prev_status == ctl.STOPPING:
            st['phase'], st['t_stand'] = 'hold', t1
            st['xy_stand'], st['feet_stand'] = S['xy'].copy(), S['feet_xy'].copy()
            row['settle_s'] = t1 - st['t_req']
            row['report_both_loaded'] = bool(S['load_l'] > S['loaded_thr'] and S['load_r'] > S['loaded_thr'])
            f, l = _fwd_lat(S['xy'], st['walk_origin'], st['walk_heading'])
            fr, _ = _fwd_lat(S['xy'], st['xy_req'], st['walk_heading'])
            row['travel_after_stop_m'] = fr
            row['lateral_err_m'] = l
            row['fwd_final_m'] = f
            row['odo_err_m'] = float(row['est_at_stop_m']) - float(row['fwd_at_stop_m'])
            if sc.startswith('goal'):
                row['goal_err_m'] = f - dist
        elif st['phase'] == 'hold':
            if status != ctl.STANDING and st['restart_t'] is None:
                row['stayed_standing'] = False
            st['n_hold'] += 1
            st['n_both'] += int(S['load_l'] > S['loaded_thr'] and S['load_r'] > S['loaded_thr'])
            st['pitch'].append(S['pitch'] - p_ref); st['roll'].append(S['roll'] - r_ref)
            st['knee'].append(abs(math.degrees(S['q'][2] - S['q'][6])))
            st['drift'] = max(st['drift'], float(np.linalg.norm(S['xy'] - st['xy_stand'])))
            st['slide'] = max(st['slide'], float(np.linalg.norm(S['feet_xy'] - st['feet_stand'], axis=1).max()))
            row['liftoffs_standing'] += int(S['new_step'])
        elif st['phase'] == 'walk2' and status == ctl.STANDING and prev_status == ctl.STOPPING:
            f, _ = _fwd_lat(S['xy'], st['walk_origin'], st['walk_heading'])
            row['restart_err_m'] = f - 0.25
            row['restart_ok'] = abs(f - 0.25) <= 0.075
            st['phase'], st['end_t'] = 'hold2', t1 + hold_s
        # ---------------------------------------------------------- episode end
        hold_len = long_hold if sc == 'hold_long' else hold_s
        if st['phase'] == 'hold' and t1 - st['t_stand'] >= hold_len and sc != 'repeat_restart':
            break
        if st['phase'] == 'hold2' and t1 >= st['end_t']:
            break
        if st['t_req'] is not None and st['t_stand'] is None and t1 - st['t_req'] > SETTLE_TIMEOUT_S:
            break
        if t1 > t_max:
            break
        prev_status = status
    if st['n_hold']:
        row['both_loaded_frac'] = st['n_both'] / st['n_hold']
        row['pitch_change_deg'], row['roll_change_deg'] = float(np.mean(st['pitch'])), float(np.mean(st['roll']))
        row['knee_asym_deg'] = float(np.mean(st['knee']))
        row['drift_m'], row['foot_slide_m'] = st['drift'], st['slide']
    if sc == 'repeat_restart' and row['unsafe_after_stop'] and st.get('restart_t') is not None:
        row['restart_ok'] = False
    walk_starts = [e for e in ctl.events if e.get('kind') == 'walk_start']
    allowed = 1 + int(sc == 'repeat_restart' and 'B' in st['events_done'])
    if len(walk_starts) > allowed:
        row['stayed_standing'] = False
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
        rows = [run_episode(t) for t in tasks]
    else:
        with mp.get_context('spawn').Pool(workers) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(_safe_run, tasks, chunksize=1)):
                rows.append(r)
                if (i + 1) % max(1, len(tasks) // 10) == 0:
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
        return {**{k: task[k] for k in ('scenario', 'cell', 'seed')}, 'error': repr(ex), 'tb': traceback.format_exc()}


def tasks_for(seed_set, n, cells=None, scenarios=None, params=None, stand_policy=None, offset=0, **kw):
    cells = cells or SIM.CELLS
    scenarios = scenarios or SCENARIOS
    return [dict(scenario=sc, cell=c, seed=s, params=params, stand_policy=stand_policy, **kw)
            for c in cells for s in SIM.seed_list(seed_set, c, n, offset) for sc in scenarios]
