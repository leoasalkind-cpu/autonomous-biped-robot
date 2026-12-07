"""V17 evaluation (SIMULATION ONLY): identical episodes for every policy; every attempted episode counts.

TURN  episodes: V15's evaluation conditions (seed -> grip mu, 2 cover-mass placements at 1.76 kg, settled start, Pi profile to 0.025 m/s) with
      Turn_Left(90) / Turn_Right(90) at a seed-derived walking time (any gait phase), matched left / right pairs (same seed, placement, grip,
      command time), 5 s hold; plus plain walks (no command) to check walking is preserved.
STOP  episodes: V15's own task builder (eval15.tasks) with the V17 hybrid environment."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402
import eval15 as E15  # noqa: E402

GRIPS = ('low', 'normal')
_W = {}


def pool(n):
    return mp.get_context('spawn').Pool(n)


def t_cmd_for(seed, rng_range):
    return float(np.random.default_rng([int(seed), 1717]).uniform(*rng_range))


# ------------------------------------------------------------------ turn
def _turn_env(mode, cfg_path, overrides=None):
    key = ('turn', mode, cfg_path, repr(overrides))
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_t17 import TurnEnv
        cfg = C17.load_config(cfg_path)
        if overrides:
            import copy
            cfg = copy.deepcopy(cfg)
            for k, v in overrides.items():
                cfg['turn'][k] = v
        env = TurnEnv(C17.cfg_d_turn(cfg), mode=mode)
        C17.push_state(env)
        _W[key] = (env, cfg)
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run_turn(task):
    """task: name, zip, mode ('learner' | 'parent'), placement, seed, grip, mu, turn (None | {'t_cmd', 'angle_deg', 'hold'}), cfg, overrides,
    capture (qpos every 4 physics steps for videos), inject (watchdog fault test: {'t_after_cmd': s, 'offset_deg': d})."""
    import mujoco
    env, cfg = _turn_env(task['mode'], task['cfg'], task.get('overrides'))
    c15 = C17.cfg15()
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn(task['turn'])
    pol = _policy(task['zip'])
    cap, orig = [], None
    e0 = env.env
    if task.get('capture'):
        orig = mujoco.mj_step

        def step_cap(m, d, *a):
            orig(m, d, *a)
            if m is e0.model and int(round(d.time / m.opt.timestep)) % 4 == 0:
                cap.append((float(d.time), d.qpos.copy()))
        mujoco.mj_step = step_cap
    inj = task.get('inject')
    try:
        obs, _ = env.reset(seed=int(task['seed']))
        e = env.env
        t_start = float(e.data.time)
        if task.get('capture'):
            cap.append((t_start, e.data.qpos.copy()))
            start_view = [{'yaw': float(e.yaw()), 'torso_xy': e.data.xpos[e.root][:2].tolist()}]
        ptr = []
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            if inj and env.turn is not None and env.req_t is None:
                tr = env.turn
                if float(e.episode.t) - tr['t0'] >= inj['t_after_cmd'] and not tr.get('_inj'):
                    tr['_inj'] = True
                    tr['h_start'] += math.radians(inj['offset_deg'])          # fault: the reference jumps by offset_deg
            obs, _, term, trunc, info = env.step(a)
            t = float(e.episode.t)
            if not ptr or t - ptr[-1][0] >= 0.1 - 1e-9:
                g = e.gravity_robot()
                ptr.append((round(t, 2), round(math.degrees(math.atan2(g[0], -g[2])), 2), round(math.degrees(math.atan2(-g[1], -g[2])), 2)))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = info['v9']
    T = v.get('t17') or {}
    s = v.get('s15') or {}
    res = T.get('result') or {'success': False, 'checks': {}, 'strict_hold_success': False}
    row = {k: task.get(k) for k in ('name', 'kind', 'placement', 'seed', 'mu', 'grip', 'set')}
    row['turn_spec'] = task['turn']
    row['protective_stop'] = v.get('stop') or ''
    row['travel_m'] = float(v.get('travel_m', float('nan')))
    row['abs_xt_mean_m'] = float(v.get('abs_xt_mean_m', float('nan')))
    row['head_absmean_deg'] = float(v.get('head_absmean_deg', float('nan')))
    row['pitch_trace'] = ptr
    if task['turn'] is None:
        row['completed'] = float(not row['protective_stop'])
        row['moving_completion'] = float(row['completed'] and row['travel_m'] >= 0.5 * 0.344)
    else:
        H = s.get('hold') or {}
        row.update({'angle_deg': task['turn']['angle_deg'], 'dir': 'left' if task['turn']['angle_deg'] > 0 else 'right',
                    'success': float(bool(res.get('success'))), 'strict_hold': float(bool(res.get('strict_hold_success'))), 'checks': res.get('checks'),
                    'strict_checks': res.get('strict_checks'), 'cmd_t': T.get('cmd_t'), 'swing_at_cmd': T.get('swing_at_cmd'), 'phase_at_cmd': T.get('phase_at_cmd'),
                    'final_err_deg': T.get('final_err_deg'), 'overshoot_deg': T.get('overshoot_deg'), 'settle_s': T.get('settle_s'), 'turn_s': T.get('turn_s'),
                    'displacement_m': T.get('displacement_m'), 'slip_turn_mm': T.get('slip_turn_mm'), 'max_dev_ref_deg': T.get('max_dev_ref_deg'),
                    'anchored_rule_trip_s': T.get('anchored_rule_trip_t'), 'max_abs_from_cmd_deg': T.get('max_abs_from_cmd_deg'),
                    'stop_req_t': T.get('stop_req_t'), 'standing_t': s.get('standing_t'), 'hold_slide_mm': 1000 * H['slide_m'] if 'slide_m' in H else None,
                    'hold_speed_mmps': 1000 * H['speed_avg_max'] if 'speed_avg_max' in H else None, 'extra_steps': s.get('steps_after'),
                    'fall': float(row['protective_stop'] in ('fell', 'broke')), 'protective': float(bool(row['protective_stop'])),
                    'trace': T.get('trace'), 'pen': T.get('pen'), 'reward_turn': T.get('reward_turn')})
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
        row['trace9'] = start_view
    return row


def turn_tasks(policies, cfg, block, n_seeds, angle=90.0, offset=0, n_walk=0, cfg_path=None, t_range=None, hold=None, overrides=None):
    """matched left / right pairs: every (seed, placement, grip) gets BOTH directions with the same command time."""
    c15 = C17.cfg15()
    E = cfg['turn']['eval']
    t_range = t_range or E['t_cmd_s']
    hold = hold or E['hold_s']
    T = []
    for g in GRIPS:
        for s in [cfg['eval']['seeds'][block] + offset + i for i in range(n_seeds)]:
            tc = t_cmd_for(s, t_range)
            for pl in c15['robot']['placements']:
                for sign in (1.0, -1.0):
                    for n, p in policies.items():
                        T.append({**p, 'name': n, 'placement': pl, 'seed': s, 'grip': g, 'mu': E15.grip_mu(c15, g, s),
                                  'turn': {'t_cmd': tc, 'angle_deg': sign * angle, 'hold': float(hold)}, 'set': 'turn', 'cfg': cfg_path, 'overrides': overrides})
        for s in [cfg['eval']['seeds'][block] + offset + 5000 + i for i in range(n_walk)]:
            for pl in c15['robot']['placements']:
                for n, p in policies.items():
                    T.append({**p, 'name': n, 'placement': pl, 'seed': s, 'grip': g, 'mu': E15.grip_mu(c15, g, s), 'turn': None, 'set': 'walk', 'cfg': cfg_path,
                              'overrides': overrides})
    return T


def _q(a, q):
    a = np.array([x for x in a if x is not None and np.isfinite(x)], float)
    return float(np.percentile(a, q)) if len(a) else float('nan')


def summarize_turn(rows, name):
    out = {}
    for d in ('left', 'right', 'both'):
        S = [r for r in rows if r['name'] == name and r.get('turn_spec') and (d == 'both' or r['dir'] == d)]
        if not S:
            continue
        n = len(S)
        k = int(sum(r['success'] for r in S))
        kh = int(sum(r['strict_hold'] for r in S))
        o = {'n': n, 'success': {'k': k, 'rate': k / n, 'ci95': C17.wilson(k, n)}, 'strict_hold': {'k': kh, 'rate': kh / n, 'ci95': C17.wilson(kh, n)}}
        for key in ('fall', 'protective'):
            c = int(sum(r[key] for r in S))
            o[key] = {'k': c, 'rate': c / n}
        o['protective_by_reason'] = {}
        for r in S:
            if r['protective_stop']:
                o['protective_by_reason'][r['protective_stop']] = o['protective_by_reason'].get(r['protective_stop'], 0) + 1
        o['failed_checks'] = {}
        for r in S:
            for c, ok in (r.get('checks') or {}).items():
                if not ok:
                    o['failed_checks'][c] = o['failed_checks'].get(c, 0) + 1
        fe = [r['final_err_deg'] for r in S if r.get('final_err_deg') is not None and not r['protective_stop']]
        o['final_err_deg'] = {'median': _q(fe, 50), 'p05': _q(fe, 5), 'p95': _q(fe, 95), 'mean': float(np.mean(fe)) if fe else float('nan'),
                              'abs_p95': _q([abs(x) for x in fe], 95), 'n': len(fe)}
        for key in ('overshoot_deg', 'settle_s', 'turn_s', 'displacement_m', 'slip_turn_mm', 'max_dev_ref_deg', 'hold_slide_mm', 'hold_speed_mmps', 'extra_steps'):
            vals = [r.get(key) for r in S if not r['protective_stop']]
            o[key] = {'median': _q(vals, 50), 'p90': _q(vals, 90), 'p95': _q(vals, 95)}
        o['anchored_rule_would_trip'] = int(sum(1 for r in S if r.get('anchored_rule_trip_s') is not None))
        o['by_phase'] = {}
        for sw in ('left swing', 'right swing', 'double support', 'both unloaded'):
            R = [r for r in S if r.get('swing_at_cmd') == sw]
            if R:
                kk = int(sum(r['success'] for r in R))
                o['by_phase'][sw] = {'n': len(R), 'success': kk / len(R), 'protective': int(sum(r['protective'] for r in R))}
        out[d] = o
    W = [r for r in rows if r['name'] == name and r.get('turn_spec') is None]
    if W:
        c = int(sum(r['completed'] for r in W))
        out['walk'] = {'n': len(W), 'completed': c / len(W), 'moving_completion': float(np.mean([r['moving_completion'] for r in W])),
                       'travel_m': float(np.mean([r['travel_m'] for r in W])), 'abs_xt_mean_m': float(np.nanmean([r['abs_xt_mean_m'] for r in W])),
                       'head_absmean_deg': float(np.nanmean([r['head_absmean_deg'] for r in W]))}
    return out


# ------------------------------------------------------------------ stop (hybrid): V15's own runner with the V17 environment
def _stop_env(arm, cfg_path):
    """arm None = the plain hybrid (config stop.hybrid, V15 reward) used for the 3-way comparison; else a training arm."""
    key = ('stop', arm, cfg_path)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_s17 import HybridStop
        cfg = C17.load_config(cfg_path)
        env = HybridStop(C17.cfg_d_stop(cfg, arm), mode='learner')
        C17.push_state(env)
        _W[key] = env
    return _W[key]


def run_stop(task):
    """task as eval15.run with mode 'hybrid' (+ 'arm', 'cfg17'); other modes go to eval15.run unchanged (v1 baseline 'parent', V15 'learner')."""
    if task['mode'] != 'hybrid':
        return E15.run(task)
    env = _stop_env(task.get('arm'), task['cfg17'])
    k = (task['parent_stem'], 'learner', 'S17:' + str(task.get('arm')))
    E15._W[k] = (env, C17.cfg15())
    row = E15.run({**task, 'mode': 'learner', 'cfg': 'S17:' + str(task.get('arm'))})
    m = getattr(env, 'm17', {})
    row['handoff'] = {'t': m.get('handoff_t'), 'after_req_s': m.get('handoff_after_req_s'), 'pre_v_max_mmps': 1000 * m.get('pre', {}).get('v_max', 0.0),
                      'post_v_max_mmps': 1000 * m.get('post', {}).get('v_max', 0.0), 'post_acc_max': m.get('post', {}).get('acc_max', 0.0),
                      'post_slide_mm': m.get('post', {}).get('slide_mm', 0.0), 'post_steps': m.get('post', {}).get('steps', 0)}
    return row
