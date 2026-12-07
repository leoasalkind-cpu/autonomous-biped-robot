"""V06 shared helpers (SIMULATION ONLY, no training): start-condition counterfactuals, per-tick startup trace, startup metrics.

Everything builds on the existing evaluation stack (ss10m_exp/ss_eval._make -> juan_imitation/ji_eval._make_env ->
gait_lab.reset_episode on BlueBotGoal3Env), so a 'std' start here is exactly the start every previous review measured.

Start conditions (applied after the reset + the cell's stress, before the first policy step):
  std        as evaluated so far: joints = home + U(+-0.05 rad) per joint, servo targets = home (+ calibration offsets),
             random gait phase, goal controller 0.01 m/s^2 ramp
  clean      joints exactly at home, zero velocities, re-grounded (removes the reset joint noise only)
  settle     servos hold the home targets for SETTLE_S of physics before t = 0 (policy, gait clock and command frozen),
             so the robot starts from rest in its own offset pose - what the real robot does after homing
  phase0     gait phase 0 at t = 0 (the Pi controller's default), otherwise std
  robot      settle + phase0 = the real robot's start
  cmd0       command held at 0 (stepping in place) for the whole trace         -> does the speed ramp matter?
  instant    command jumps to v_max at t = 0 (no ramp)                          -> does the speed ramp matter?
  nodelay    bus dead time 0, compute 1 ms                                      -> does actuator delay matter?
  stand      reference amplitude 0 + zero action: the robot just holds home    -> is the home pose itself stable?
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v04_impact_robust'),
          str(ROOT / 'v05_safe_acceleration'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

SETTLE_S = 1.5
SAG = [1, 2, 3, 5, 6, 7]             # hip pitch, knee, ankle (physical left, right)
ROLL = [0, 4]
V05A = ROOT / 'runs_v2' / 'v05_A_cons' / 'checkpoints' / 'checkpoint_450k'
V04A = ROOT / 'runs_v2' / 'v04_A_v2' / 'checkpoints' / 'checkpoint_500k'
J500 = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints' / 'checkpoint_500k'
V2_BEST = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
POLICIES = {
    'goal_v2': (str(V2_BEST), 'v2'),
    'juan_500k': ((str(J500) + '.zip', str(J500) + '_vecnormalize.pkl'), 'juan'),
    'v04a_500k': ((str(V04A) + '.zip', str(V04A) + '_vecnormalize.pkl'), 'v2'),
    'v05a_450k': ((str(V05A) + '.zip', str(V05A) + '_vecnormalize.pkl'), 'v2'),
    'ref_only': (None, 'v2'),                    # zero residual: the scripted reference alone
}
# seed bases never used before (1.7-1.9M SS10M, 2.1-2.6M V03, 3.1-3.6M V04, 4.0-4.6M V05)
SEEDS = {'V06_PROBE': 5_000_000, 'V06_DEV': 5_100_000, 'V06_SELECT': 5_300_000, 'V06_FINAL': 5_600_000}


CELL_ORDER = ['m_shell', 'm_cad', 'com_fwd15', 'com_fwd22', 'com_back15', 'stiff_slow', 'fric_low', 'lean_fwd', 'lean_back',
              'backfall', 'sequence', 'stiff_only', 'slow_only', 'nominal']


def seeds_for(name, cells, n):
    base = SEEDS[name]
    return {c: list(range(base + 1000 * CELL_ORDER.index(c), base + 1000 * CELL_ORDER.index(c) + n)) for c in cells}


def pitch_roll(env):
    g = env.gravity_robot()
    return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))


def _servo_hold(env, target):
    from blue_bot_rl.env import BlueBotEnv
    import mujoco
    sv = env.servo
    slack = sv.backlash if np.any(sv.backlash) else None
    inv = 1.0 / sv.speed
    _, _, tau_c = BlueBotEnv.servo_torque(env, target, slack, inv)
    env.data.ctrl[env.act_ids] = tau_c
    mujoco.mj_step(env.model, env.data)


def rebase_start(env):
    """After moving the robot before t = 0: restart the goal geometry, heading, bus and sensor history from here."""
    from blue_bot_rl.v2.env_goal import GoalController
    import mujoco
    d, ep, cmd = env.data, env.episode, env.command
    mujoco.mj_forward(env.model, d)
    h = env.yaw()
    cmd.heading0 = cmd.heading_target = h
    cmd.start_xy = d.qpos[0:2].copy()
    cmd.ref_xy = cmd.start_xy.copy()
    env.ahead = np.array([math.cos(h), math.sin(h)])
    env.start_xy = d.qpos[0:2].copy()
    D = env.goal['D']
    env.target = env.start_xy + D * env.ahead
    env.goal['d_prev'] = D
    env.ctrl = GoalController(env.ctrl.g, D) if isinstance(env.ctrl, GoalController) else env.ctrl
    if getattr(env, 'bus', None) is not None:
        from blue_bot_rl.v2.env_robust import RES
        q = d.qpos[env.qpos_idx] - env.servo.joint_offset
        env.fb_q, env.fb_t, env.fb_qd = np.round(q / RES) * RES, np.full(env.nu, d.time), np.zeros(env.nu)
        env.applied = ep.target.copy()
        env.pending = [[] for _ in range(env.nu)]
        env.tick_t0, env.tick_events = None, []
    env.tracker.reset()
    ep.gyro_filtered = None
    env._last_imu = None
    reading = env.read_sensors()
    ep.sensor_buf.extend([reading] * ep.sensor_buf.maxlen)
    ep.last_qvel = d.qvel[env.dof_idx].copy()
    ep.clearance = env.soles()[0][:, 2] - env.home_sole_z
    return env.observe()


STAND_TILT_DEG = 8.0


def settle_checked(env, seconds=SETTLE_S, tilt_max=STAND_TILT_DEG):
    """Servos hold the home targets for `seconds` (time, gait clock, command frozen). -> standable: False if the robot falls
    (the env's own fall test) or tilts > tilt_max while merely holding still (it could not stand in its home pose)."""
    dt = env.model.opt.timestep
    p0, r0 = pitch_roll(env)
    ok = True
    for k in range(int(round(seconds / dt))):
        _servo_hold(env, env.episode.target)
        if k % 10 == 0:
            p, r = pitch_roll(env)
            if (env.gravity_robot()[2] > -0.6 or env.com_height() < 0.5 * env.home_height
                    or math.hypot(p - p0, r - r0) > tilt_max):
                ok = False
                break
    return ok


def settle(env, seconds=SETTLE_S):
    env._v06_standable = settle_checked(env, seconds)
    return rebase_start(env)


def clean(env):
    import mujoco
    d = env.data
    d.qpos[env.qpos_idx] = env.home_joint
    d.qvel[:] = 0.0
    mujoco.mj_forward(env.model, d)
    env.ground()
    return rebase_start(env)


class _HoldCtrl:
    def __init__(self, inner, hold_s, dt):
        self.inner, self.hold, self.dt, self.t = inner, hold_s, dt, 0.0
        self.g = getattr(inner, 'g', None)

    def __getattr__(self, k):                      # est / v / D come from the wrapped goal controller
        return getattr(self.__dict__['inner'], k)

    def step(self, dt):
        self.t += dt
        return 0.0 if self.t <= self.hold + 1e-9 else self.inner.step(dt)


def apply_start(env, obs, start):
    """-> new obs. `start` may combine conditions with '+' (e.g. 'robot+cmd0')."""
    from blue_bot_rl.v2.env_goal import GoalController
    parts = start.split('+')
    for s in parts:
        if s in ('settle', 'robot'):
            obs = settle(env)
        elif s == 'clean':
            obs = clean(env)
    for s in parts:
        if s in ('phase0', 'robot'):
            env.command.phase = 0.0
            obs = env.observe()
        elif s == 'cmd0':
            env.ctrl = _HoldCtrl(env.ctrl, 1e9, env.dt)
        elif s.startswith('hold'):                     # e.g. hold1.0 = stand-step in place 1 s, then the goal ramp
            env.ctrl = _HoldCtrl(env.ctrl, float(s[4:]), env.dt)
        elif s == 'instant':
            env.ctrl = GoalController({**env.ctrl.g, 'accel': 100.0}, env.goal['D'])
        elif s == 'nodelay':
            if getattr(env, 'bus', None) is not None:
                env.bus['dead'], env.bus['compute'] = 0.0, 0.001
        elif s == 'stand':
            env.ref_amp = 0.0
            obs = env.observe()
        elif s not in ('std', 'legacy', 'settle', 'clean', 'robot'):
            raise ValueError(s)
    return obs


def make(task):
    """task: ref, cell, seed, seconds, start, (stress override). -> env, obs, cfg_d."""
    import ss_eval as E
    import v05_eval as V5
    cells = dict(E.CELLS)
    cells.update({'stiff_only': ('randomized', E.SHELL, {'kp': 1.15}, 'goal'),
                  'slow_only': ('randomized', E.SHELL, {'dead_ms': 80.0}, 'goal'),
                  'nominal': ('nominal', E.SHELL, None, 'goal')})
    case, mass, stress, kind = cells[task['cell']]
    env, obs, cfg_d = E._make(dict(ref=task['ref'], mass=mass, case=case, seed=task['seed'], seconds=task['seconds'],
                                   task='goal', stress=stress))
    if task.get('target', 0.05) != 0.05:
        V5.set_target(env, task['target'])
    obs = apply_start(env, obs, task.get('start', 'std'))
    return env, obs, cfg_d


def trace(env, obs, policy, cfg_d, seconds, zero_action=False, pert=None, gate=None):
    """Per-tick record of the first `seconds`. pert = (t_s, pitch_rate_rad_s): an angular-velocity kick about the robot's
    pitch axis at time t_s (applied once). gate = (t0, t1): EVALUATION-ONLY counterfactual, the policy action is scaled by 0
    before t0, ramped linearly to 1 at t1 (= 'reference-only startup, then hand over to the policy')."""
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl import robot as R
    import mujoco
    model = vn = None
    if policy is not None and not zero_action:
        model, vn = G.load_policy(policy, cfg_d)
    d, tr, m = env.data, env.tracker, env.model
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    W = env.weight
    rec = {k: [] for k in ('t', 'pitch', 'roll', 'rate_p', 'rate_r', 'load_l', 'load_r', 'slip_l', 'slip_r', 'cmd', 'phase',
                           'vx', 'com_fwd', 'cf_sup', 'err_sag', 'err_all', 'res_sag', 'res_roll', 'tgt_step', 'impact')}
    act_hist = []
    p0, r0 = pitch_roll(env)
    h0 = env.yaw()
    fwd0 = np.array([math.cos(h0), math.sin(h0)])
    com0 = d.subtree_com[env.root][:2].copy()
    q_servo0 = d.qpos[env.qpos_idx] - env.servo.joint_offset
    rec['init_target_err_deg'] = float(np.degrees(np.abs(env.episode.target - q_servo0)).max())
    stop, info, prev_tgt = None, {}, env.episode.target.copy()
    pert_done = False
    while True:
        if model is None:
            a = np.zeros(env.nu)
        else:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        if gate is not None:
            a = a * float(np.clip((env.episode.t - gate[0]) / max(gate[1] - gate[0], 1e-6), 0.0, 1.0))
        if pert and not pert_done and env.episode.t >= pert[0] - 1e-9:
            d.qvel[3:6] += pert[1] * R.BODY_FROM_ROBOT[:, 1]
            mujoco.mj_forward(m, d)
            pert_done = True
        obs, _, term, trunc, info = env.step(a)
        ep = env.episode
        t = ep.t
        p, r = pitch_roll(env)
        gy = env.gyro_robot()
        loads = np.asarray(tr.loads, float) / W
        cmd_t = ep.target_buf[-1]
        q_servo = d.qpos[env.qpos_idx] - env.servo.joint_offset
        err = np.degrees(env.applied - q_servo) if getattr(env, 'bus', None) is not None else np.degrees(ep.target - q_servo)
        res = np.degrees(env.cfg2.residual.residual_scale * env.v2.res_f)
        loaded = [i for i in (0, 1) if loads[i] * W > tr.load]
        fwd = env.root_rot()[:, 0].copy(); fwd[2] = 0.0; fwd /= max(np.linalg.norm(fwd), 1e-9)
        cf = float('nan')
        if loaded:
            sup = np.mean([d.geom_xpos[soles[i]] for i in loaded], axis=0)
            cf = 1000 * float((d.subtree_com[env.root] - sup) @ fwd)
        for k, v in (('t', t), ('pitch', p - p0), ('roll', r - r0), ('rate_p', math.degrees(gy[1])), ('rate_r', math.degrees(gy[0])),
                     ('load_l', loads[0]), ('load_r', loads[1]), ('slip_l', 1000 * float(tr.slip_speed[0])),
                     ('slip_r', 1000 * float(tr.slip_speed[1])), ('cmd', float(env.command.vec[0])), ('phase', env.phase()),
                     ('vx', float(info.get('forward_velocity', 0.0))),
                     ('com_fwd', 1000 * float((d.subtree_com[env.root][:2] - com0) @ fwd0)), ('cf_sup', cf),
                     ('err_sag', float(np.sqrt(np.mean(err[SAG] ** 2)))), ('err_all', float(np.abs(err).max())),
                     ('res_sag', float(np.sqrt(np.mean(res[SAG] ** 2)))), ('res_roll', float(np.sqrt(np.mean(res[ROLL] ** 2)))),
                     ('tgt_step', float(np.degrees(np.abs(cmd_t - prev_tgt)).max())), ('impact', float(env.v2.impact_bw))):
            rec[k].append(v)
        act_hist.append(np.asarray(a, float))
        prev_tgt = cmd_t.copy()
        if term:
            mm = info.get('episode_metrics', {})
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'term')
            rec['stop_t'] = t
            break
        if t >= seconds - 1e-9 or trunc:
            break
    rec['stop'] = stop
    rec['actions'] = np.array(act_hist)
    rec['p0_abs'] = p0
    return rec


def _osc(x, amp):
    """number of half-oscillations: sign changes between excursions beyond +-amp."""
    s, n = 0, 0
    for v in x:
        c = 1 if v > amp else -1 if v < -amp else 0
        if c and c != s:
            n += s != 0
            s = c
    return n


def startup_metrics(rec, t1=2.0):
    t = np.array(rec['t'])
    k = t <= t1 + 1e-9
    a = {key: np.array(rec[key])[k] for key in ('pitch', 'roll', 'rate_p', 'rate_r', 'load_l', 'load_r', 'slip_l', 'slip_r',
                                                 'vx', 'com_fwd', 'cf_sup', 'err_sag', 'res_sag', 'res_roll', 'impact', 'cmd')}
    tt = t[k]
    early = rec['stop'] is not None and rec.get('stop_t', 99) <= t1 + 1e-9
    L, Rr = a['load_l'], a['load_r']
    single = (np.minimum(L, Rr) < 0.05) & (np.maximum(L, Rr) > 0.5)
    lift = np.where(np.minimum(L, Rr) < 0.05)[0]
    # weight transfer: the share of body weight the more-loaded foot carries; a clean first step goes ~0.5 -> ~1 -> ~0.5
    stance = [(L[i] if L[i] > Rr[i] else Rr[i]) for i in range(len(L))]
    slips = np.concatenate([a['slip_l'][L > 0.2], a['slip_r'][Rr > 0.2]])
    early_win = tt <= 0.6
    return {
        'stop2s': float(early), 'stop': rec['stop'] or '',
        'pitch_max': float(a['pitch'].max()), 'pitch_min': float(a['pitch'].min()),
        'pitch_rms': float(np.sqrt(np.mean(a['pitch'] ** 2))), 'roll_absmax': float(np.abs(a['roll']).max()),
        'roll_rms': float(np.sqrt(np.mean(a['roll'] ** 2))),
        'rate_p_peak': float(np.abs(a['rate_p']).max()), 'rate_r_peak': float(np.abs(a['rate_r']).max()),
        'rate_p_rms': float(np.sqrt(np.mean(a['rate_p'] ** 2))), 'rate_r_rms': float(np.sqrt(np.mean(a['rate_r'] ** 2))),
        'osc_p': float(_osc(a['pitch'], 2.0)), 'osc_r': float(_osc(a['roll'], 2.0)),
        'surge_mm_06': float(a['com_fwd'][early_win].max()) if early_win.any() else float('nan'),
        'vx_peak_06': float(a['vx'][early_win].max()) if early_win.any() else float('nan'),
        'cmd_at_06': float(a['cmd'][early_win][-1]) if early_win.any() else float('nan'),
        'back_mm_2s': float(a['com_fwd'].max() - a['com_fwd'][-1]),
        'cf_sup_max': float(np.nanmax(a['cf_sup'])) if np.isfinite(a['cf_sup']).any() else float('nan'),
        't_first_lift': float(tt[lift[0]]) if len(lift) else float('nan'),
        'single_frac': float(single.mean()), 'stance_load_max': float(max(stance)) if stance else float('nan'),
        'slip_mm_s': float(slips.mean()) if len(slips) else float('nan'),
        'impact_max_bw': float(a['impact'].max()),
        'err_sag_06': float(a['err_sag'][early_win].mean()) if early_win.any() else float('nan'),
        'err_sag_2s': float(a['err_sag'].mean()), 'err_max_t0': float(rec['err_all'][0]),
        'init_target_err_deg': rec['init_target_err_deg'],
        'res_sag_06': float(a['res_sag'][early_win].mean()) if early_win.any() else float('nan'),
        'res_sag_2s': float(a['res_sag'].mean()), 'res_roll_2s': float(a['res_roll'].mean()),
    }


def ci95(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float('nan'), float('nan')
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))


def attach_recorder(env, seconds=3.0):
    """Wrap env.step (evaluation only) to record the first `seconds` exactly like trace(); returns the live rec dict.
    Call right before the first policy step (after any start condition)."""
    import mujoco  # noqa: F401
    d, tr, m = env.data, env.tracker, env.model
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    W = env.weight
    rec = {k: [] for k in ('t', 'pitch', 'roll', 'rate_p', 'rate_r', 'load_l', 'load_r', 'slip_l', 'slip_r', 'cmd', 'phase',
                           'vx', 'com_fwd', 'cf_sup', 'err_sag', 'err_all', 'res_sag', 'res_roll', 'tgt_step', 'impact')}
    p0, r0 = pitch_roll(env)
    h0 = env.yaw()
    fwd0 = np.array([math.cos(h0), math.sin(h0)])
    com0 = d.subtree_com[env.root][:2].copy()
    q_servo0 = d.qpos[env.qpos_idx] - env.servo.joint_offset
    rec['init_target_err_deg'] = float(np.degrees(np.abs(env.episode.target - q_servo0)).max())
    rec['stop'], rec['p0_abs'] = None, p0
    acts, prev = [], [env.episode.target.copy()]
    step = env.step

    def step_(a):
        res = step(a)
        obs, _, term, trunc, info = res
        ep = env.episode
        t = ep.t
        if t <= seconds + 1e-9:
            p, r = pitch_roll(env)
            gy = env.gyro_robot()
            loads = np.asarray(tr.loads, float) / W
            cmd_t = ep.target_buf[-1]
            q_servo = d.qpos[env.qpos_idx] - env.servo.joint_offset
            err = np.degrees(env.applied - q_servo) if getattr(env, 'bus', None) is not None else np.degrees(ep.target - q_servo)
            res_ = np.degrees(env.cfg2.residual.residual_scale * env.v2.res_f)
            loaded = [i for i in (0, 1) if loads[i] * W > tr.load]
            fwd = env.root_rot()[:, 0].copy(); fwd[2] = 0.0; fwd /= max(np.linalg.norm(fwd), 1e-9)
            cf = float('nan')
            if loaded:
                sup = np.mean([d.geom_xpos[soles[i]] for i in loaded], axis=0)
                cf = 1000 * float((d.subtree_com[env.root] - sup) @ fwd)
            for k, v in (('t', t), ('pitch', p - p0), ('roll', r - r0), ('rate_p', math.degrees(gy[1])), ('rate_r', math.degrees(gy[0])),
                         ('load_l', loads[0]), ('load_r', loads[1]), ('slip_l', 1000 * float(tr.slip_speed[0])),
                         ('slip_r', 1000 * float(tr.slip_speed[1])), ('cmd', float(env.command.vec[0])), ('phase', env.phase()),
                         ('vx', float(info.get('forward_velocity', 0.0))),
                         ('com_fwd', 1000 * float((d.subtree_com[env.root][:2] - com0) @ fwd0)), ('cf_sup', cf),
                         ('err_sag', float(np.sqrt(np.mean(err[SAG] ** 2)))), ('err_all', float(np.abs(err).max())),
                         ('res_sag', float(np.sqrt(np.mean(res_[SAG] ** 2)))), ('res_roll', float(np.sqrt(np.mean(res_[ROLL] ** 2)))),
                         ('tgt_step', float(np.degrees(np.abs(cmd_t - prev[0])).max())), ('impact', float(env.v2.impact_bw))):
                rec[k].append(v)
            acts.append(np.asarray(a, float))
            prev[0] = cmd_t.copy()
            rec['alt_steps'] = int(tr.alt_steps)
        if term and rec['stop'] is None:
            mm = info.get('episode_metrics', {})
            rec['stop'] = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'term')
            rec['stop_t'] = t
        rec['actions'] = acts
        return res
    env.step = step_
    return rec


def st_row(rec, t1=2.0):
    """startup metrics with an 'st_' prefix for evaluation rows (stops after t1 do not count as startup stops)."""
    if not rec.get('t'):
        return {}
    r = dict(rec)
    if r.get('stop_t', 0.0) > t1 + 1e-9:
        r['stop'] = None
    m = startup_metrics(r, t1)
    out = {f'st_{k}': v for k, v in m.items() if k != 'stop'}
    out['st_stop_reason'] = m['stop']
    out['st_alt_steps_3s'] = float(rec.get('alt_steps', 0))
    return out
