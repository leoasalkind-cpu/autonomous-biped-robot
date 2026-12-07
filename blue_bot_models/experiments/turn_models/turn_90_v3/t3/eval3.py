"""turn_90_v3 evaluation (SIMULATION ONLY): matched left / right +-90 deg episodes (eval17.turn_tasks: 2 grips x seeds x 2 placements x both directions,
command time uniform in the V17 evaluation range 3-10 s = any gait phase; the swing at the command is classified from the true contacts), hold 5 s
for every profile (the V15 episode end = brake + settle_max 4 s + hold), the physical plan watchdog (env3).

A candidate = {'zip': turn policy, 'scale': profile speed, 'stop': 'hybrid' (S_hybrid_res acts after the brake = Pi walker v17_turn_k3_2500k) or
'turn_handoff' (the turn policy acts throughout, same 0.8 s handoff)}.

Outcome per attempt (every attempt counted): success = V17/V18 strict success (final heading within +-5 deg for the WHOLE hold AND the strict quiet
hold: both feet loaded, no lift-off, drift <= 30 mm, sole slide <= 5 mm, 0.5 s torso speed <= 10 mm/s, IMU rate <= 0.10 rad/s, tilt change <= 3 deg);
otherwise the first failure class: 'fall' / 'protective:<reason>' (incl. 'protective:heading' = plan watchdog) / 'incomplete' (never braked, or
the finish timed out and the heading is off) / 'heading_miss' / 'hold_fail'.
"""
import json
import math

import numpy as np

import common3 as C3
import eval17 as E17

_ENV, _POL = {}, {}


def _pol(z):
    if z not in _POL:
        from stable_baselines3 import PPO
        _POL[z] = PPO.load(z, device='cpu')
    return _POL[z]


def env_for(scale, stop_kind, plan_watchdog=True):
    key = (float(scale), stop_kind, bool(plan_watchdog))
    if key not in _ENV:
        import torch as th
        th.set_num_threads(1)
        from env3 import Turn3Env
        cfg = C3.C17.load_config(C3.CFG17)
        stop = C3.K3['stop'] if stop_kind == 'hybrid' else C3.K1_STOP
        env = Turn3Env(C3.C17.cfg_d_turn(cfg), C3.K3['fin'], stop, rate_scale=scale, plan_watchdog=plan_watchdog)
        C3.C17.push_state(env)
        _ENV[key] = env
    return _ENV[key]


TURN_FEATS = list(range(121, 125))


def run(task):
    env = env_for(task['scale'], task['stop'], task.get('plan_watchdog', True))
    c15 = C3.C17.cfg15()
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn(task['turn'])
    pt = _pol(task['zip'])
    ps = _pol(C3.S_ZIP) if task['stop'] == 'hybrid' else None
    obs, _ = env.reset(seed=int(task['seed']))
    while True:
        if ps is not None and env.req_t is not None:
            a = ps.predict(np.delete(obs, TURN_FEATS)[None], deterministic=True)[0][0]
        else:
            a = pt.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return row_from(env, info, task)


def row_from(env, info, task):
    v = info['v9']
    T = v.get('t17') or {}
    s = v.get('s15') or {}
    res = T.get('result') or {'success': False, 'checks': {}, 'strict_hold_success': False}
    ck = res.get('checks') or {}
    H = s.get('hold') or {}
    e = env.env
    tr = env.turn
    ang = task['turn']['angle_deg']
    achieved = (math.copysign(1, ang) * math.degrees(wrap(float(e.yaw()) - tr['h_cmd']))) if tr is not None else None
    stop = v.get('stop') or ''
    m18 = env.m18
    strict = bool(res.get('strict_hold_success'))
    heading_ok = bool(ck.get('heading_within_tol'))
    success = strict and heading_ok
    if success:
        cls = 'success'
    elif stop in ('fell', 'broke'):
        cls = 'fall'
    elif stop:
        cls = f'protective:{stop}'
    elif T.get('stop_req_t') is None or (m18.get('brake_timeout') and not heading_ok):
        cls = 'incomplete'
    elif not heading_ok:
        cls = 'heading_miss'
    else:
        cls = 'hold_fail'
    return {'name': task['name'], 'dir': 'left' if ang > 0 else 'right', 'seed': task['seed'], 'grip': task['grip'], 'placement': task['placement'],
            'mu': task['mu'], 'swing_at_cmd': T.get('swing_at_cmd'), 'success': float(success), 'class': cls, 'protective_stop': stop,
            'plan_trip_t': env.x3['plan_trip_t'], 'plan_trip_phase': env.x3['plan_trip_phase'], 'plan_err_max_deg': env.x3['plan_err_max_deg'],
            'final_err_deg': T.get('final_err_deg'), 'achieved_deg': achieved, 'overshoot_deg': T.get('overshoot_deg'), 'peak_rate_dps': env.x3['peak_rate_dps'],
            'settle_s': T.get('settle_s'), 'cmd_t': T.get('cmd_t'), 'brake_t': T.get('stop_req_t'), 'brake_timeout': m18.get('brake_timeout'),
            'err_brake_deg': m18.get('err_brake'), 'err_end_deg': m18.get('err_end'), 'displacement_m': T.get('displacement_m'),
            'hold_slide_mm': 1000 * H['slide_m'] if 'slide_m' in H else None, 'hold_speed_mmps': 1000 * H['speed_avg_max'] if 'speed_avg_max' in H else None,
            'hold_tilt_change_deg': H.get('tilt_change_max'), 'peak_pitch_deg': s.get('peak_pitch_deg'), 'peak_roll_deg': s.get('peak_roll_deg'),
            'strict_checks': res.get('strict_checks'), 'checks': ck,
            'trace': env.x3['trace'] if task.get('trace') else None}


def tasks(cands, block, n_seeds, offset=0):
    cfg = C3.C17.load_config(C3.CFG17)
    cfg['eval']['seeds']['V3'] = C3.SEEDS[block]
    return E17.turn_tasks(cands, cfg, 'V3', n_seeds, offset=offset, cfg_path=C3.CFG17)


def summarize(rows):
    out = {}
    for n in sorted(set(r['name'] for r in rows)):
        out[n] = {}
        for d in ('left', 'right', 'both'):
            X = [r for r in rows if r['name'] == n and (d == 'both' or r['dir'] == d)]
            k = int(sum(r['success'] for r in X))
            q = lambda key, p: (float(np.percentile([r[key] for r in X if r.get(key) is not None], p)) if any(r.get(key) is not None for r in X) else None)
            cls = {}
            for r in X:
                cls[r['class']] = cls.get(r['class'], 0) + 1
            out[n][d] = {'n': len(X), 'success': k, 'rate': k / max(len(X), 1), 'wilson95': C3.wilson(k, len(X)), 'classes': cls,
                         'achieved_deg_p50': q('achieved_deg', 50), 'final_err_p05_p50_p95': [q('final_err_deg', 5), q('final_err_deg', 50), q('final_err_deg', 95)],
                         'overshoot_p50_p95': [q('overshoot_deg', 50), q('overshoot_deg', 95)], 'peak_rate_dps_p50_p95': [q('peak_rate_dps', 50), q('peak_rate_dps', 95)],
                         'settle_s_p50_p90': [q('settle_s', 50), q('settle_s', 90)], 'displacement_m_p50': q('displacement_m', 50),
                         'hold_slide_mm_p50_p95': [q('hold_slide_mm', 50), q('hold_slide_mm', 95)], 'peak_roll_deg_p50': q('peak_roll_deg', 50),
                         'peak_pitch_deg_p50': q('peak_pitch_deg', 50), 'hold_tilt_change_p50': q('hold_tilt_change_deg', 50),
                         'plan_err_max_p50_p95': [q('plan_err_max_deg', 50), q('plan_err_max_deg', 95)]}
        out[n]['weaker_rate'] = min(out[n]['left']['rate'], out[n]['right']['rate'])
    return out


def pool_run(T, workers):
    P = E17.pool(workers)
    try:
        rows = list(P.imap_unordered(run, T, chunksize=2))
    finally:
        P.close()
    return rows


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


if __name__ == '__main__':
    print(json.dumps(C3.verify_parents()))
