"""Goal V4 locomotion measurements (SIMULATION ONLY). Shared by the diagnosis, the reward replay, the protected
evaluations and the viewer. All body quantities use the TRUE MuJoCo state (not the biased IMU the policy sees).

Frames / conventions (blue_bot_rl/robot.py): robot frame x forward, y LEFT, z up. pitch = atan2(g_x, -g_z) of gravity
in the robot frame: NEGATIVE = nose-up = BACKWARD lean. roll = atan2(g_y, -g_z). Gyro in the robot frame: x = roll rate,
y = pitch rate. "Heading frame" = the torso yaw, origin at the CoM ground projection: fwd along the heading, lat to the
left. Foot position = the SOLE geom centre (the foot body origin sits 26 mm outboard of the sole). Leg index = physical
order of the environment (0 = left, 1 = right, as in blue_bot_rl/v2/reference.py LEGS).
"""
import math
from pathlib import Path

import numpy as np

from blue_bot_rl.v2 import gait_lab as G

SKIP_S = 2.0


def sole_geoms(env):
    m = env.model
    return [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]


def _hull(pts):
    pts = sorted(map(tuple, pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def support_margin(point, poly):
    """Signed distance [m] from point to the convex polygon edge (positive inside)."""
    if len(poly) < 3:
        return float('nan')
    d, inside = [], True
    for i in range(len(poly)):
        a, b = np.array(poly[i]), np.array(poly[(i + 1) % len(poly)])
        e, w = b - a, np.asarray(point) - a
        cr = e[0] * w[1] - e[1] * w[0]
        inside &= cr >= 0
        t = np.clip(w @ e / (e @ e), 0, 1)
        d.append(np.linalg.norm(w - t * e))
    return float(min(d) if inside else -min(d))


class Recorder4:
    def __init__(self, env, series=False):
        self.env, self.series = env, series
        self.sole = sole_geoms(env)
        self.R = []
        self.td = []              # touchdowns: (t, leg, fwd_world, lat_world, step_len, other foot)
        self.last_td_fwd = [None, None]
        self.prev_com = None
        self.prev_gyro = None
        self.state = np.zeros(2, int)
        self.t_change = np.zeros(2)
        self.swing, self.stance = [], []
        self.swing_track = [None, None]   # per swing: start (fwd, lat) relative to the heading frame of the body at lift-off
        self.swing_exc = []               # (fwd excursion, lat excursion) per completed swing, world heading axes

    def _axes(self):
        e = self.env
        h = e.yaw()
        return np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])

    def step(self):
        e, d = self.env, self.env.data
        t, dt = e.episode.t, e.dt
        tr = e.tracker
        fwd_ax, lat_ax = self._axes()
        g = e.gravity_robot()
        pitch, roll = math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(g[1], -g[2]))
        gyro = e.gyro_robot()
        com = d.subtree_com[e.root].copy()
        vcom = np.zeros(3) if self.prev_com is None else (com - self.prev_com) / dt
        acc = np.zeros(3) if self.prev_gyro is None else (gyro - self.prev_gyro) / dt
        self.prev_com, self.prev_gyro = com, gyro.copy()
        feet = np.array([d.geom_xpos[g_] for g_ in self.sole])
        rel = feet[:, :2] - com[:2]
        f_fwd, f_lat = rel @ fwd_ax, rel @ lat_ax
        loaded = tr.loads > tr.load
        corners = []
        for leg in (0, 1):
            if loaded[leg]:
                gi = self.sole[leg]
                c, Rm, s = d.geom_xpos[gi], d.geom_xmat[gi].reshape(3, 3), e.model.geom_size[gi]
                corners += [(c + Rm @ np.array([sx * s[0], sy * s[1], 0.0]))[:2] for sx in (-1, 1) for sy in (-1, 1)]
        margin = support_margin(com[:2], _hull(corners)) if corners else float('nan')
        stance_leg = 0 if loaded[0] and not loaded[1] else 1 if loaded[1] and not loaded[0] else -1
        com_vs_stance = (np.nan, np.nan) if stance_leg < 0 else (-f_fwd[stance_leg], abs(f_lat[stance_leg]))   # lat: |CoM - stance sole|
        q = d.qpos[e.qpos_idx]
        tgt = e.episode.target_buf[-1]
        delayed = e.episode.target_buf[-1 - min(e.servo.action_delay, len(e.episode.target_buf) - 1)]
        for leg in (0, 1):                                   # contact state machine (GaitTracker thresholds)
            air, ground = tr.loads[leg] < tr.unload, tr.loads[leg] > tr.load
            if self.state[leg] == 0 and air:
                if t > SKIP_S:
                    self.stance.append(t - self.t_change[leg])
                self.state[leg], self.t_change[leg] = 1, t
                self.swing_track[leg] = (feet[leg, :2] @ fwd_ax, feet[leg, :2] @ lat_ax, feet[leg, :2] @ lat_ax)
            elif self.state[leg] == 1:
                if self.swing_track[leg] is not None:
                    f0, l0, lmax = self.swing_track[leg]
                    la = feet[leg, :2] @ lat_ax
                    self.swing_track[leg] = (f0, l0, la if abs(la - l0) > abs(lmax - l0) else lmax)
                if ground:
                    if t > SKIP_S and t - self.t_change[leg] >= tr.min_air:
                        self.swing.append(t - self.t_change[leg])
                        if self.swing_track[leg] is not None:
                            f0, l0, lmax = self.swing_track[leg]
                            self.swing_exc.append((feet[leg, :2] @ fwd_ax - f0, abs(lmax - l0)))
                    self.state[leg], self.t_change[leg] = 0, t
            if tr.new_step[leg] and t > SKIP_S:
                fw = float(feet[leg, :2] @ e.ahead)
                stride = fw - self.last_td_fwd[leg] if self.last_td_fwd[leg] is not None else np.nan
                self.td.append((t, leg, fw, float(f_fwd[leg] - f_fwd[1 - leg]), stride))
            if tr.new_step[leg]:
                self.last_td_fwd[leg] = float(feet[leg, :2] @ e.ahead)
        row = {'t': t, 'phase': e.phase(), 'cmd': float(e.command.vec[0]), 'pitch': pitch, 'roll': roll,
               'roll_rate': math.degrees(gyro[0]), 'pitch_rate': math.degrees(gyro[1]),
               'roll_acc': math.degrees(acc[0]), 'pitch_acc': math.degrees(acc[1]),
               'com_fwd_v': float(vcom[:2] @ fwd_ax), 'com_lat_v': float(vcom[:2] @ lat_ax), 'com_z': float(com[2]),
               'com_z_v': float(vcom[2]), 'com_lat': float(com[:2] @ (np.array([-e.ahead[1], e.ahead[0]]))),
               'foot_fwd': f_fwd.tolist(), 'foot_lat': f_lat.tolist(), 'load': (tr.loads / e.weight).tolist(),
               'loaded': loaded.tolist(), 'support_margin_mm': 1000 * margin, 'com_vs_stance_fwd_mm': 1000 * com_vs_stance[0],
               'com_vs_stance_lat_mm': 1000 * com_vs_stance[1], 'slip_mm_s': (1000 * tr.slip_speed).tolist(),
               'q': q.tolist(), 'q_ref': e.v2.q_ref.tolist(), 'res': (e.cfg2.residual.residual_scale * e.v2.res_f).tolist(),
               'track_err': (q - delayed).tolist(), 'lim_margin': np.minimum(q - e.joint_lo, e.joint_hi - q).tolist(),
               'clear': (1000 * tr.clearance).tolist(),
               'stance_width_mm': 1000 * abs(float(f_lat[0] - f_lat[1])) if loaded.all() else float('nan')}
        self.R.append(row)

    # ------------------------------------------------------------------ summary
    def summary(self):
        R = [r for r in self.R if r['t'] > SKIP_S]
        if len(R) < 5:                                      # ended (fell) during the ramp-in: counted as unsafe by the caller
            return {'short_episode': 1.0}
        A = lambda k: np.array([r[k] for r in R], float)
        rms = lambda x: float(np.sqrt(np.nanmean(np.square(x)))) if len(x) else float('nan')
        pk = lambda x: float((np.nanpercentile(x, 95) - np.nanpercentile(x, 5)) / 2) if len(x) else float('nan')
        med = lambda x: float(np.nanmedian(x)) if len(x) and np.isfinite(x).any() else float('nan')
        pitch, roll = A('pitch'), A('roll')
        q, qr, res = A('q'), A('q_ref'), A('res')
        dev = qr - np.array(self.env.home_joint)
        loaded = A('loaded')
        single = float(np.mean(loaded.sum(1) == 1))
        cl = A('com_lat')
        lat = cl - (np.convolve(cl, np.ones(50) / 50, mode='same') if len(cl) >= 50 else cl.mean())   # detrended over ~1 s
        td = [x for x in self.td]
        strides = [x[4] for x in td if np.isfinite(x[4])]
        steps = [x[3] for x in td]
        exc = np.array(self.swing_exc) if self.swing_exc else np.zeros((0, 2))
        names = ('hip_roll', 'hip_pitch', 'knee', 'ankle')
        contrib = {n: {'range_deg': float(np.degrees(np.ptp(q[:, [i, i + 4]], axis=0).mean())),
                       'ref_rms_deg': float(np.degrees(np.sqrt(np.mean(dev[:, [i, i + 4]] ** 2)))),
                       'residual_rms_deg': float(np.degrees(np.sqrt(np.mean(res[:, [i, i + 4]] ** 2)))),
                       'residual_mean_deg': np.degrees(res[:, [i, i + 4]].mean(0)).round(2).tolist(),
                       'track_rms_deg': float(np.degrees(rms(A('track_err')[:, [i, i + 4]]))),
                       'min_limit_margin_deg': float(np.degrees(A('lim_margin')[:, [i, i + 4]].min()))}
                   for i, n in enumerate(names)}
        return {
            'pitch_mean_deg': float(pitch.mean()), 'pitch_rms_deg': rms(pitch), 'pitch_back_peak_deg': float(-np.percentile(pitch, 1)),
            'pitch_back_share': float(np.mean(pitch < 0)), 'pitch_osc_deg': pk(pitch),
            'roll_rms_deg': rms(roll - roll.mean()), 'roll_amp_deg': pk(roll), 'roll_rate_rms_dps': rms(A('roll_rate')),
            'pitch_rate_rms_dps': rms(A('pitch_rate')), 'ang_acc_rms_dps2': rms(np.hypot(A('roll_acc'), A('pitch_acc'))),
            'com_lat_amp_mm': 1000 * pk(lat), 'com_lat_v_rms_mm_s': 1000 * rms(A('com_lat_v')),
            'com_z_v_rms_mm_s': 1000 * rms(A('com_z_v')), 'com_fwd_v_mean_mm_s': 1000 * float(A('com_fwd_v').mean()),
            'com_vs_stance_lat_mm': med(A('com_vs_stance_lat_mm')), 'com_vs_stance_fwd_mm': med(A('com_vs_stance_fwd_mm')),
            'support_margin_p5_mm': float(np.nanpercentile(A('support_margin_mm'), 5)) if np.isfinite(A('support_margin_mm')).any() else float('nan'),
            'com_outside_support_share': float(np.nanmean(A('support_margin_mm') < 0)),
            'stance_width_mm': med(A('stance_width_mm')), 'single_support_share': single, 'double_support_share': float(np.mean(loaded.sum(1) == 2)),
            'flight_share': float(np.mean(loaded.sum(1) == 0)),
            'swing_s': med(np.array(self.swing)), 'stance_s': med(np.array(self.stance)),
            'stride_mm': 1000 * med(np.array(strides)) if strides else float('nan'),
            'step_len_mm': 1000 * med(np.abs(steps)) if steps else float('nan'), 'n_touchdowns': len(td),
            'swing_fwd_exc_mm': 1000 * med(exc[:, 0]) if len(exc) else float('nan'),
            'swing_lat_exc_mm': 1000 * med(exc[:, 1]) if len(exc) else float('nan'),
            'fwd_lat_ratio': float(med(exc[:, 0]) / max(med(exc[:, 1]), 1e-4)) if len(exc) else float('nan'),
            'foot_lat_range_mm': 1000 * float(np.mean([pk(A('foot_lat')[:, i]) * 2 for i in (0, 1)])),
            'foot_fwd_range_mm': 1000 * float(np.mean([pk(A('foot_fwd')[:, i]) * 2 for i in (0, 1)])),
            'foot_sep_fwd_p95_mm': 1000 * float(np.percentile(np.abs(A('foot_fwd')[:, 0] - A('foot_fwd')[:, 1]), 95)),
            'stance_slip_mm_s': float(np.mean((A('slip_mm_s') * A('loaded')).sum(1))),
            'clear_peak_mm': float(np.mean([np.percentile(A('clear')[:, i], 98) for i in (0, 1)])),
            'joints': contrib, 'ankle_min_deg': float(np.degrees(q[:, [3, 7]].min())),
            'ankle_floor_margin_deg': float(np.degrees(q[:, [3, 7]].min()) - G.ANKLE_FLOOR_DEG),
        }


def run_episode(task):
    """task: dict(spec, case, mode, seed, seconds, policy (dir | (zip, pkl) | None), speed, series)."""
    spec, case, mode, seed = task['spec'], task['case'], task['mode'], task['seed']
    cfg_d = G.variant_config(spec)
    cfg_d['base']['episode_seconds'] = task.get('seconds', 40.0)
    env, obs = G.make_env(cfg_d, case, mode, target=task.get('target', 1.0), seed=seed, speed=task.get('speed', 0.05))
    env._max_steps = int(task.get('seconds', 40.0) / env.dt)
    pol = task.get('policy')
    if pol is None:
        act = lambda o: np.zeros(env.nu)
    else:
        model, vn = G.load_policy(pol, cfg_d)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    rec = Recorder4(env, series=task.get('series', False))
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        rec.step()
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
            out = {'tag': task.get('tag'), 'case': case, 'mode': mode, 'seed': seed, 'seconds': secs,
                   'unsafe': float(bool(stop) or m['fell'] > 0 or m['broke'] > 0),
                   'stop': stop or ('fell' if m['fell'] else 'broke' if m['broke'] else ''), 'reached': m['reached'],
                   'final_distance_m': m['final_distance_m'], 'forward_m': m['forward_disp_m'], 'speed_mm_s': 1000 * m['forward_disp_m'] / secs,
                   'lateral_m': m['lateral_disp_m'], 'heading_dev_deg': m['max_heading_dev_deg'], 'alt_per_s': m['alternating_steps'] / secs,
                   'alt_share': m['alternating_share'], 'clear_mm': m['mean_step_clearance_mm'],
                   'slip_per_forward': m['stance_slip_m'] / max(abs(m['forward_disp_m']), 1e-3), 'lim_ticks': m['lim_viol_ticks'],
                   'scheduled_steps_per_s': 2 / env.reference.p.period, **rec.summary()}
            if task.get('series'):
                out['series'] = [{k: v for k, v in r.items() if k not in ('q_ref', 'res', 'track_err', 'lim_margin')} for r in rec.R]
            return out


SCALARS = None


def aggregate(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != 'seed']
    out = {'n': len(rows)}
    for k in keys:
        x = np.array([r.get(k, np.nan) for r in rows], float)
        x = x[np.isfinite(x)]
        out[k] = float(np.median(x) if k == 'slip_per_forward' else np.mean(x)) if len(x) else float('nan')
        out[k + '_se'] = float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float('nan')
    out['lim_episodes'] = float(np.mean([r['lim_ticks'] > 0 for r in rows]))
    out['success'] = out.get('reached', float('nan'))
    out['success_se'] = out.get('reached_se', float('nan'))       # the eligibility rules read success / success_se
    out['stops'] = {s: sum(r['stop'] == s for r in rows) for s in {r['stop'] for r in rows}}
    j = [r['joints'] for r in rows if 'joints' in r]
    if j:
        out['joints'] = {n: {k: (float(np.mean([x[n][k] for x in j])) if not isinstance(j[0][n][k], list)
                                 else np.mean([x[n][k] for x in j], axis=0).round(2).tolist()) for k in j[0][n]} for n in j[0]}
    return out
