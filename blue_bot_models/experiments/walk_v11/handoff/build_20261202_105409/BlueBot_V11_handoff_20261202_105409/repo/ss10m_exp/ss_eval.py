"""Goal SS10M evaluation (SIMULATION ONLY): one loop per episode, every metric the selection needs.

Environment: juan_imitation/ji_eval._make_env (Goal V2's evaluation env + reference 'v2' | 'juan' + mass variant), then the
cell's STRESS applied at t = 0 (after the reset, before the first step):
  com_mm     torso CoM fore-aft shift [mm]            kp        servo stiffness x
  dead_ms    bus dead time [ms] (effective ~ +40 ms)  friction  floor/foot friction x
  lean_deg   ankle zero offset on both ankles [deg] -> initial body pitch (+ = toes down -> leans forward)
Task: 'goal' = Goal V2's 1 m goal task (the goal controller ramps 0.01 m/s^2 to 0.05 m/s, as on the robot), or
'sequence' = Goal V3's fixed stand-walk-stop-walk test (0 / 0.03 / 0 / 0.05 / 0 m/s).

Per episode: unsafe (stop rule / fall / break) and its reason; startup (first 2 s) stop split BACKWARD / FORWARD, forward
and backward pitch peak, peak pitch rate, CoM fore-aft excursion over the loaded sole(s), FIRST-STEP SUCCESS (no stop in
2 s, >= 2 alternating touchdowns by 2.5 s, first touchdowns land ahead of the stance foot); whole walk: 1 m reached, time
to 1 m, forward distance, average forward speed (to the goal or the end), steps / alternating steps, effective step
length (forward / steps), stance slip (mean, loaded feet), edge-contact fraction (loaded foot on its toe/heel quarter),
joint-limit ticks; sequence: drift while commanded to stand.
SEED SETS (independent of every seed used before; never used for anything else):
  VAL_QUICK  guard at every checkpoint      VAL_GATE  stage gates      FINAL (LOCKED)  only after training
"""
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation')):
    if p not in sys.path:
        sys.path.insert(0, p)

V2_BEST = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
J500 = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints' / 'checkpoint_500k'
BASELINES = {'goal_v2': (str(V2_BEST), 'v2'), 'juan_zero_shot': (str(V2_BEST), 'juan'),
             'juan_500k': ((str(J500) + '.zip', str(J500) + '_vecnormalize.pkl'), 'juan')}
SHELL = ('cover_shell', 1.711)
CAD = ('cad_scaled', 1.711)
# name -> (physics case, mass variant, stress, task)
CELLS = {
    'm_shell': ('randomized', SHELL, None, 'goal'),
    'm_cad': ('randomized', CAD, None, 'goal'),
    'com_fwd15': ('randomized', SHELL, {'com_mm': 15.0}, 'goal'),
    'com_fwd22': ('randomized', SHELL, {'com_mm': 22.0}, 'goal'),
    'com_back15': ('randomized', SHELL, {'com_mm': -15.0}, 'goal'),
    'stiff_slow': ('randomized', SHELL, {'kp': 1.15, 'dead_ms': 80.0}, 'goal'),
    'fric_low': ('randomized', SHELL, {'friction': 0.6}, 'goal'),
    'lean_fwd': ('randomized', SHELL, {'lean_deg': 1.5}, 'goal'),
    'lean_back': ('randomized', SHELL, {'lean_deg': -1.5}, 'goal'),
    'backfall': ('backfall', SHELL, None, 'goal'),
    'sequence': ('randomized', SHELL, None, 'sequence'),
}
STRESS_CELLS = ('com_fwd15', 'com_fwd22', 'com_back15', 'stiff_slow', 'fric_low', 'lean_fwd', 'lean_back', 'backfall')


def _seeds(base, n):
    return list(range(base, base + n))


def seed_set(name, n):
    """VAL_QUICK 1.7M.., VAL_GATE 1.8M.., FINAL 1.9M.. (cell index x 1000 offsets)."""
    base = {'VAL_QUICK': 1_700_000, 'VAL_GATE': 1_800_000, 'FINAL': 1_900_000}[name]
    return {c: _seeds(base + 1000 * i, n) for i, c in enumerate(CELLS)}


def _apply_stress(env, st):
    import mujoco
    from blue_bot_rl import robot as R
    if not st:
        return
    if 'com_mm' in st:
        env.model.body_ipos[env.root] = env.model.body_ipos[env.root] + R.BODY_FROM_ROBOT[:, 0] * st['com_mm'] / 1000
    if 'kp' in st:
        env.servo.kp = env.servo.kp * st['kp']
    if 'dead_ms' in st:
        env.bus['dead'] = st['dead_ms'] / 1000
    if 'friction' in st:
        env.model.geom_friction[:, 0] = env.model.geom_friction[:, 0] * st['friction']
    if 'lean_deg' in st:
        env.servo.joint_offset = np.array(env.servo.joint_offset, float)
        env.servo.joint_offset[[3, 7]] += math.radians(st['lean_deg'])
    mujoco.mj_forward(env.model, env.data)


def _make(task):
    import ji_eval as JE
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.command_seq import CommandSequence
    from blue_bot_rl.v2.env_goal3 import EVAL_SEQUENCE, EVAL_SEQUENCE_ACCEL, _SeqCtrl
    JE._CUR['task'] = {'ref': task['ref'], 'mass': task['mass'][0], 'kg': task['mass'][1]}
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = task['seconds']
    env, obs = JE._make_env(cfg_d, task['case'], 'goal', target=task.get('target', 1.0), seed=task['seed'])
    _apply_stress(env, task.get('stress'))
    if task['task'] == 'sequence':
        seq = CommandSequence(env.np_random, task['seconds'], accel=(EVAL_SEQUENCE_ACCEL, EVAL_SEQUENCE_ACCEL))
        seq.segments, seq.pattern = [(v, d) for v, d in EVAL_SEQUENCE], 'eval'
        env.ctrl, env.mode = _SeqCtrl(seq), 'velocity'
        env.target = env.start_xy + 1e3 * env.ahead
    env._max_steps = int(round(task['seconds'] / env.dt))
    return env, obs, cfg_d


def run_episode(task):
    try:
        os.nice(5)
    except OSError:
        pass
    from blue_bot_rl.v2 import gait_lab as G
    env, obs, cfg_d = _make(task)
    model, vn = G.load_policy(task['policy'], cfg_d)
    m, d, tr = env.model, env.data, env.tracker
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    f0 = env.root_rot()[:, 0]
    axes = [int(np.argmax(np.abs(d.geom_xmat[g].reshape(3, 3).T @ f0))) for g in soles]
    half = [float(m.geom_size[g][a]) for g, a in zip(soles, axes)]
    h0 = env.yaw()
    fwd0 = np.array([math.cos(h0), math.sin(h0)])
    com0 = d.subtree_com[env.root][:2].copy()
    P, RATE, CF, SLIP = [], [], [], []
    edge, loaded_ticks, alt, steps, tds, stop_t = 0, 0, 0, 0, [], None
    stand_drift, prev_cmd_walk, stand_start = 0.0, False, None
    info, t = {}, 0.0
    while True:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        t = env.episode.t
        g, gy = env.gravity_robot(), env.gyro_robot()
        fwd = env.root_rot()[:, 0].copy(); fwd[2] = 0.0; fwd /= max(np.linalg.norm(fwd), 1e-9)
        loads = np.asarray(tr.loads, float)
        loaded = [i for i in (0, 1) if loads[i] > tr.load]
        feet = np.array([d.geom_xpos[i][:2] for i in soles])
        for leg in (0, 1):
            if tr.new_step[leg]:
                steps += 1
                if tr.new_alt_step:
                    alt += 1
                    if len(tds) < 2 and t <= 2.5:
                        tds.append(1000 * float((feet[leg] - feet[1 - leg]) @ fwd0))
        for leg in loaded:
            loaded_ticks += 1
            SLIP.append(1000 * float(tr.slip_speed[leg]))
            c = d.geom_xpos[soles[leg]]
            pts = [float((d.contact[i].pos - c) @ fwd) for i in range(d.ncon)
                   if env.geom_foot[d.contact[i].geom1] == leg or env.geom_foot[d.contact[i].geom2] == leg]
            if pts and (min(pts) > 0.5 * half[leg] or max(pts) < -0.5 * half[leg]):
                edge += 1
        if t <= 2.0 + 1e-9:
            P.append(math.degrees(math.atan2(g[0], -g[2])))
            RATE.append(math.degrees(gy[1]))
            if loaded:
                sup = np.mean([d.geom_xpos[soles[i]] for i in loaded], axis=0)
                CF.append(1000 * float((d.subtree_com[env.root] - sup) @ fwd))
        if task['task'] == 'sequence':
            cmd = float(env.command.vec[0])
            if cmd > 0.005:
                prev_cmd_walk, stand_start = True, None
            elif prev_cmd_walk:
                pos = float((d.subtree_com[env.root][:2] - com0) @ fwd0)
                if stand_start is None:
                    stand_start = pos
                stand_drift = max(stand_drift, abs(pos - stand_start))
        if term or trunc:
            if term:
                stop_t = t
            break
    mm = info.get('episode_metrics', {})
    stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else '')
    unsafe = float(bool(stop))
    p = np.array(P) - P[0]
    early = unsafe and stop_t is not None and stop_t <= 2.0 + 1e-6
    back = early and p[-1] < 0
    forward = float((d.subtree_com[env.root][:2] - com0) @ fwd0)
    reached = float(mm.get('reached', 0.0))
    ttt = float(mm.get('time_to_target_s', float('nan')))
    t_end = ttt if reached and np.isfinite(ttt) else t
    return {'tag': task['tag'], 'cell': task['cell'], 'seed': task['seed'], 'seconds': t, 'unsafe': unsafe, 'stop': stop,
            'su_back_stop': float(back), 'su_fwd_stop': float(early and not back),
            'su_fwd_pitch_deg': float(p.max()), 'su_back_pitch_deg': float(-p.min()),
            'su_pitch_rate_dps': float(np.max(np.abs(RATE))) if RATE else float('nan'),
            'su_com_fa_exc_mm': float(np.ptp(CF)) if CF else float('nan'),
            'first_step_success': float((not early) and sum(1 for x in tds) >= 2 and np.mean(tds) > 0) if tds else 0.0,
            'reached_1m': reached, 'time_to_1m_s': ttt if reached else float('nan'), 'forward_m': forward,
            'avg_speed_mps': forward / max(t_end, 1e-6), 'steps': float(steps), 'alt_steps': float(alt),
            'step_len_mm': 1000 * forward / max(steps, 1), 'slip_mm_s': float(np.mean(SLIP)) if SLIP else float('nan'),
            'edge_frac': edge / max(loaded_ticks, 1), 'lim_ticks': float(mm.get('lim_viol_ticks', 0.0)),
            'stand_drift_mm': 1000 * stand_drift if task['task'] == 'sequence' else float('nan')}


def evaluate(policies, seeds, workers=8, pool=None, seconds_goal=32.0, seconds_seq=27.0, cells=None):
    """policies {name: (policy dir | (zip, pkl), ref)} -> {name: {cell: [rows]}} on IDENTICAL seeds per cell."""
    cells = cells or list(seeds)
    tasks = []
    for n, (pol, ref) in policies.items():
        for c in cells:
            case, mass, stress, kind = CELLS[c]
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    own = pool is None
    pool = pool or mp.get_context('spawn').Pool(workers)
    try:
        rows = pool.map(run_episode, tasks, chunksize=1)
    finally:
        if own:
            pool.close(); pool.join()
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in cells} for n in policies}


def summarize(res):
    """per policy: per-cell means + aggregate safety / startup / walking numbers used by guards, gates and selection."""
    out = {}
    for n, by in res.items():
        cm = {c: {k: float(np.nanmean([r[k] for r in rows])) if rows else float('nan')
                  for k in rows[0] if isinstance(rows[0][k], float)} for c, rows in by.items() if rows}
        allr = [r for rows in by.values() for r in rows]
        goal = [r for c, rows in by.items() if CELLS[c][3] == 'goal' for r in rows]
        stress = [r for c, rows in by.items() if c in STRESS_CELLS for r in rows]
        mean = lambda rs, k: float(np.nanmean([r[k] for r in rs])) if rs else float('nan')
        out[n] = {'cells': cm, 'unsafe_all': mean(allr, 'unsafe'), 'unsafe_stress': mean(stress, 'unsafe'),
                  'unsafe_worst_cell': max(v['unsafe'] for v in cm.values()),
                  'su_stop': mean(goal, 'su_back_stop') + mean(goal, 'su_fwd_stop'), 'su_back_stop': mean(goal, 'su_back_stop'),
                  'su_fwd_pitch_deg': mean(goal, 'su_fwd_pitch_deg'), 'su_back_pitch_deg': mean(goal, 'su_back_pitch_deg'),
                  'su_pitch_rate_dps': mean(goal, 'su_pitch_rate_dps'), 'first_step_success': mean(goal, 'first_step_success'),
                  'reached_1m': mean(goal, 'reached_1m'), 'time_to_1m_s': mean(goal, 'time_to_1m_s'),
                  'forward_m': mean(goal, 'forward_m'), 'avg_speed_mps': mean(goal, 'avg_speed_mps'),
                  'step_len_mm': mean(goal, 'step_len_mm'), 'slip_mm_s': mean(goal, 'slip_mm_s'), 'edge_frac': mean(goal, 'edge_frac'),
                  'stand_drift_mm': cm.get('sequence', {}).get('stand_drift_mm', float('nan')),
                  'unsafe_sequence': cm.get('sequence', {}).get('unsafe', float('nan')), 'n': len(allr)}
    return out


def safety_score(s):
    """SAFETY FIRST, then startup, then walking (higher = better). Used for best-checkpoint ranking only; gates and
    guards use explicit thresholds. Weights: unsafe (all cells) 4, worst cell 1, startup stops 3, startup forward+backward
    pitch 0.05/deg, first-step success 0.5, 1 m success 1, time to 1 m 0.02/s, slip 0.005/(mm/s)."""
    t1 = s['time_to_1m_s'] if np.isfinite(s['time_to_1m_s']) else 40.0
    return (-4.0 * s['unsafe_all'] - 1.0 * s['unsafe_worst_cell'] - 3.0 * s['su_stop']
            - 0.05 * (s['su_fwd_pitch_deg'] + s['su_back_pitch_deg']) + 0.5 * s['first_step_success']
            + 1.0 * s['reached_1m'] - 0.02 * t1 - 0.005 * (s['slip_mm_s'] if np.isfinite(s['slip_mm_s']) else 50.0))
