"""turn_90_v4 / night_v19 sequence runner (SIMULATION ONLY): one continuous MuJoCo state per attempt, frozen or trained drivers per segment.

Candidate = {'turn': turn policy key ('T17' frozen half-speed V17 with K3 hybrid stop after the turn, 'V3', or a zip path for a V4 child),
             'walker': walker zip key ('W' = V13 CL clearance 3500k unless overridden by 'walker_zip'), 'stop': stop policy ('S17'),
             'profile', 'v_turn'}.
Drivers: walk = walker; walkstop stop = S17 (V17 hybrid, 0.8 s handoff); turn = turn policy; turn's stop = S17 for 'T17' (K3 hybrid) else the
turn policy itself (K1, as trained).
Scores per attempt: every segment row (env4), completed = no protective stop / fall anywhere, every stop reaches standing within 4 s and completes
its hold (V15 non-strict hold: both feet loaded, no lift-off, drift, tilt), every turn ends within +-5 deg for the whole hold (V17 success), every
walk advances >= 30 mm along its heading; strict = completed with the strict quiet hold at every stop / turn. first_fail = the first segment
(and transition) that failed.
"""
import copy
import math

import numpy as np

import common4 as C4

_ENV, _POL = {}, {}
POLS = {'T17': C4.T_ZIP, 'V3': C4.V3_ZIP, 'S17': C4.S_ZIP, 'W': C4.W_CLR_ZIP, 'W_STR': C4.W_STR_ZIP}


def pol(key):
    z = POLS.get(key, key)
    if z not in _POL:
        from stable_baselines3 import PPO
        _POL[z] = PPO.load(z, device='cpu')
    return _POL[z]


def env_for(profile, v_turn):
    key = (profile, float(v_turn))
    if key not in _ENV:
        import torch as th
        th.set_num_threads(1)
        from env4 import Pres4Env
        cfg = C4.C17.load_config(C4.CFG17)
        env = Pres4Env(C4.C17.cfg_d_turn(cfg), C4.K3['fin'], C4.K1_STOP, profile=profile, v_turn=v_turn, plan_watchdog=True)
        C4.C17.push_state(env)
        _ENV[key] = env
    return _ENV[key]


def presentation_seq(first_sign, t_stop=5.0, hold=3.0, walk2=6.0, second_turn=True, v=C4.V_PRIMARY):
    """walk -> STOP -> hold -> turn (first_sign) from rest -> hold -> walk on the new heading -> STOP -> hold -> turn (opposite) -> hold."""
    s = [{'kind': 'walkstop', 'v': v, 't_stop': t_stop, 'hold': hold},
         {'kind': 'turn', 'angle': first_sign * 90.0, 't_cmd': 0.0, 'hold': hold},
         {'kind': 'walkstop', 'v': v, 't_stop': walk2, 'hold': hold, 'heading': 'final'}]
    if second_turn:
        s.append({'kind': 'turn', 'angle': -first_sign * 90.0, 't_cmd': 0.0, 'hold': hold})
    return s


def drivers(cand, seg):
    walker = cand.get('walker', 'W')
    if seg['kind'] == 'walkstop':
        return walker, cand.get('stop', 'S17')
    t = cand['turn']
    return t, (cand.get('stop', 'S17') if t == 'T17' else t)


def kind_of(key):
    return 'walker' if key in ('W', 'W_STR') or str(key).endswith('walker.zip') or 'walk_' in str(key) else ('stop' if key == 'S17' else 'turn')


def run_sequence(task):
    import torch as th
    th.set_num_threads(1)
    env = env_for(task.get('profile', 'P50'), task.get('v_turn', C4.V_PRIMARY))
    if task.get('walker_zip'):
        POLS['WCHILD'] = task['walker_zip']
    seq = copy.deepcopy(task['seq'])
    cand = {k: task[k] for k in ('turn', 'walker', 'stop') if k in task}
    if task.get('walker_zip'):
        cand['walker'] = 'WCHILD'
    for s in seq:
        s['walk_drv'], s['stop_drv'] = drivers(cand, s)
    c15 = C4.C17.cfg15()
    mu = task.get('mu')
    if mu is None:
        import eval15 as E15
        mu = E15.grip_mu(c15, task['grip'], task['seed'])
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', mu, trace=False)
    env.set_cmd(seq[0].get('v', C4.V_PRIMARY))
    env.set_push(None)
    env.set_sequence(seq)
    obs, _ = env.reset(seed=int(task['seed']))
    info = {}
    cap = {'t': [], 'qpos': []} if task.get('capture') else None
    if cap is not None:
        cap['yaw0'], cap['xy0'] = float(env.env.yaw()), env.env.data.qpos[0:2].tolist()
    while True:
        d = env.driver()
        k = 'walker' if d in ('W', 'W_STR', 'WCHILD') else ('stop' if d == 'S17' else 'turn')
        a = pol(d).predict(env.view(obs, k)[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if cap is not None:
            cap['t'].append(env.t_off + float(env.env.episode.t))
            cap['qpos'].append(env.env.data.qpos.copy())
        if term or trunc:
            break
    S = info['seq4']
    out = score(task, S, len(seq))
    if cap is not None:
        out['capture'] = cap
    return out


def seg_ok(s, strict=False):
    if s['protective'] or not s['standing']:
        return False
    ck = s.get('stop_checks') or {}
    base = all(ck.get(k, False) for k in ('standing_within_limit', 'hold_completed', 'both_feet_loaded', 'no_liftoffs', 'drift', 'tilt_change'))
    if strict:
        base = base and bool(s.get('stop_success'))
    if s['kind'] == 'turn':
        base = base and bool(s.get('heading_ok'))
    else:
        base = base and s['advance_m'] >= 0.03
    return bool(base)


def score(task, S, n_seg):
    segs = S['segs']
    names = []
    for s in segs:
        names.append('walk+stop' if s['kind'] == 'walkstop' and s['i'] == 0 else ('turn %s' % ('L' if (s['angle'] or 0) > 0 else 'R') if s['kind'] == 'turn'
                                                                                  else 'walk-away+stop'))
    ok = [seg_ok(s) for s in segs]
    strict = [seg_ok(s, True) for s in segs]
    completed = len(segs) == n_seg and all(ok)
    first = None
    for i, s in enumerate(segs):
        if not ok[i]:
            why = s['stop'] or ('no standing' if not s['standing'] else ('heading miss' if s['kind'] == 'turn' and not s.get('heading_ok') else
                                                                          ('no advance' if s['kind'] == 'walkstop' and s['advance_m'] < 0.03 else 'hold')))
            first = {'segment': names[i], 'i': i, 'why': why}
            break
    if first is None and len(segs) < n_seg:
        first = {'segment': 'sequence', 'i': len(segs), 'why': 'ended early'}
    out = {k: task.get(k) for k in ('name', 'turn', 'walker_zip', 'profile', 'v_turn', 'seed', 'placement', 'grip', 'order', 'surface', 'set')}
    out.update({'segs': segs, 'seg_names': names, 'seg_ok': ok, 'seg_strict': strict, 'completed': float(completed),
                'strict': float(completed and all(strict)), 'first_fail': first, 'n_segs_done': len(segs)})
    if task.get('trace'):
        out['trace'] = S['trace']
    return out


def pool(tasks, workers, fn=None):
    import multiprocessing as mp
    fn = fn or run_sequence
    if workers <= 1:
        return [fn(t) for t in tasks]
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p:
        return p.map(fn, tasks, chunksize=1)
