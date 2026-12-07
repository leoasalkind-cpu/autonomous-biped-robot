#!/usr/bin/env python3
"""V7 matched evaluation (EVALUATION ONLY, simulation). Items 2-3 of the V7 request.

Every policy runs in the SAME environment (env_v7.V7Env: V06-B3-A's training env, 1.806 kg mass model) on the SAME (placement, seed)
episodes, so physics, randomization draws, sensor noise and start state are identical; only the walker differs.
  V06       V06-B3-A 300K composite (V7Env with e = 0: bit-identical to V06's own composite, preflight check)
  V7:<zip>  a V7 checkpoint (deterministic)
  GoalV2    Goal V2 (the walker that walked on the real floor), driven on the same inner environment - Pi-profile replay only

Start: robot protocol as on the Pi (servos hold the home pose 1.0 s, gait phase 0, no kick). Starts that cannot stand still are dropped
(identical for every walker). Two command PROFILES, reported SEPARATELY:
  native  V06's own ramp: 0 -> 0.070 m/s at 0.014 m/s^2 (5 s), then cruise; 10 s
  pi      the Pi floor trial: 0 -> 0.025 m/s at 0.010 m/s^2 (2.5 s), then hold; 5 s
Masses: v7_shell / v7_cad at 1.806 kg (the assembled robot), and V06's training centre (cover_shell / cad_scaled 1.711 kg) as a
mass reference on the same seeds.

Per-episode metrics (first two steps = from t 0 to the touchdown that ends the 2nd swing; 3.0 s if fewer than 2 swings):
  pitch_fwd_2s / pitch_back_2s   peak forward (+) / backward (-) torso pitch change in the first two steps [deg] (true torso attitude)
  clear_2s_mm / clear_mm         median peak swing-foot clearance (lowest point of the foot above the floor) [mm]
  n_swings, swing_rate           clean swings (foot off the floor >= 40 ms, load < 0.05 BW) and swings per second
  shuffle_frac                   share of swings whose peak clearance < 3 mm
  drag_2s_s / drag_s / drag_mm   toe drag: foot touching (lowest point < 1 mm), carrying < 0.25 BW and sliding forward > 30 mm/s
  track_rms_2s / track_rms       RMS of (commanded target - measured angle) over the 6 sagittal joints [deg]; track_max over all 8
  travel_m, cmd_dist_m, travel_ratio   actual CoM travel along the start heading, integrated command (to the end or the stop), and
                                 travel / the command integrated over the WHOLE profile (native 0.525 m, Pi 0.094 m)
  cruise_mps                     native: CoM speed over 6-10 s
  stop / stop_t                  simulator stop (fall / tilt / gyro / heading / 3 BW)
  pi_trip / pi_trip_t            the Pi floor limits applied to the true state: tilt > 15 deg or angular rate > 3 rad/s
  walk_ok                        no stop, no Pi trip, travel_ratio >= 0.7, >= 4 clean swings, shuffle_frac <= 0.25, drag <= 20 % of t
  walk_score                     clip(travel_ratio, -0.5, 1.1) - 1.0 stop - 0.5 pi_trip - 0.5 shuffle_frac - drag share - 0.03 max(0, |pitch| peak - 5)
                                 (a walker that stays upright by barely moving gets ~0)
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402

PROFILES = {'native': dict(v=0.070, accel=0.014, seconds=10.0), 'pi': dict(v=0.025, accel=0.010, seconds=5.0)}
SEEDS = {'V7_DEV': 9_100_000, 'V7_BASE': 9_300_000, 'V7_FINAL': 9_600_000}      # V7_FINAL reserved for the post-training locked final
MASS_1806 = [('v7_shell', CM.EVAL_KG), ('v7_cad', CM.EVAL_KG)]
MASS_V06 = [('cover_shell', CM.V06_TRAIN_CENTRE_KG), ('cad_scaled', CM.V06_TRAIN_CENTRE_KG)]
JOINTS = ['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle']
SAG = [1, 2, 3, 5, 6, 7]
LIFT_BW, LIFT_MM, MIN_SWING_S = 0.05, 1.0, 0.04
DRAG_MM, DRAG_BW, DRAG_V = 1.0, 0.25, 0.03
PI_TILT_DEG, PI_GYRO = 15.0, 3.0
_W = {}


def seeds(block, n, offset=0):
    b = SEEDS[block] + offset
    return list(range(b, b + n))


# --------------------------------------------------------------------------------------------------------- worker side
def _env():
    if 'env' not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v7 import V7Env
        env = V7Env(CM.v7_config())
        CM.push_state(env)
        _W['env'] = env
    return _W['env']


def _policy(name):
    if name in _W.get('pol', {}):
        return _W['pol'][name]
    _W.setdefault('pol', {})
    if name == 'V06':
        p = ('zero', None)
    elif name == 'GoalV2':
        from blue_bot_rl.v2 import gait_lab as G
        p = ('goal_v2', G.load_policy(str(CM.GOAL_V2), json.loads((CM.GOAL_V2 / 'config_v2.json').read_text())))
    elif name.startswith('V7:'):
        from stable_baselines3 import PPO
        p = ('v7', PPO.load(name[3:], device='cpu'))
    else:
        raise ValueError(name)
    _W['pol'][name] = p
    return p


def true_attitude(e):
    """(pitch, roll) in deg of the TRUE torso (+ pitch = nose forward / down, as on the Pi), angular rate (robot frame) rad/s, tilt deg."""
    from blue_bot_rl import robot as R
    Rw = e.root_rot() @ R.BODY_FROM_ROBOT                  # robot axes in world
    fx, fy, fz = Rw[:, 0], Rw[:, 1], Rw[:, 2]
    pitch = math.degrees(math.asin(float(np.clip(-fx[2], -1, 1))))
    roll = math.degrees(math.asin(float(np.clip(fy[2], -1, 1))))
    tilt = math.degrees(math.acos(float(np.clip(fz[2], -1, 1))))
    w = R.BODY_FROM_ROBOT.T @ e.data.qvel[3:6]             # free-joint angular velocity is in the torso body frame
    return pitch, roll, tilt, w


def run(task):
    """task: policy, profile, placement, kg, seed, trace(bool), capture(bool: physics-rate qpos for video). -> row (+ trace)."""
    import mujoco
    env = _env()
    prof = PROFILES[task['profile']]
    env.set_eval(task['placement'], task['kg'], prof['v'], prof['accel'], prof['seconds'])
    kind, pol = _policy(task['policy'])
    cap, orig_step = [], None
    if task.get('capture'):
        orig_step = mujoco.mj_step
        e0 = env.env

        def step_cap(m, d, *a):
            orig_step(m, d, *a)
            if m is e0.model and int(round(d.time / m.opt.timestep)) % 4 == 0:
                cap.append((float(d.time), d.qpos.copy()))
        mujoco.mj_step = step_cap
    try:
        obs, info = env.reset(seed=int(task['seed']))
        e = env.env
        row = run_episode(env, e, obs, kind, pol, task, info, cap)
    finally:
        if orig_step is not None:
            mujoco.mj_step = orig_step
    return row


def run_episode(env, e, obs, kind, pol, task, info, cap):
    import mujoco
    W = e.weight
    t_start = float(e.data.time)
    p0, r0, _, _ = true_attitude(e)
    h0 = e.yaw()
    fwd0 = np.array([math.cos(h0), math.sin(h0)])
    lat0 = np.array([-fwd0[1], fwd0[0]])
    com0 = e.data.subtree_com[e.root][:2].copy()
    raw = e.observe()
    if task.get('capture'):
        cap.append((float(e.data.time), e.data.qpos.copy()))
    tr = {k: [] for k in ('t', 'cmd_mps', 'cmd_dist_m', 'travel_m', 'lateral_m', 'pitch_deg', 'roll_deg', 'pitch_imu_deg', 'pitch_rate_dps',
                          'tilt_deg', 'gyro_max', 'clear_l_mm', 'clear_r_mm', 'load_l_bw', 'load_r_bw', 'vfoot_l', 'vfoot_r', 'e_abs')}
    qc, qm, qf = [], [], []
    stop, stop_t, info_last = None, None, {}
    while True:
        if kind == 'zero':
            a = np.zeros(8)
            obs, _, term, trunc, info_last = env.step(a)
        elif kind == 'v7':
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info_last = env.step(a)
        else:
            model, vn = pol
            act = model.predict(vn.normalize_obs(raw[None]), deterministic=True)[0][0]
            raw, _, term, trunc, info_last = e.step(act)
        if kind != 'goal_v2':
            raw = None
        t = e.episode.t
        d = e.data
        pitch, roll, tilt, w = true_attitude(e)
        gi = e.gravity_robot()
        pts, vel = e.soles()
        loads = np.asarray(e.tracker.loads, float) / W
        com = d.subtree_com[e.root][:2] - com0
        for k, v in (('t', t), ('cmd_mps', float(e.command.vec[0])), ('cmd_dist_m', float(getattr(e.ctrl, 'est', 0.0))),
                     ('travel_m', float(com @ fwd0)), ('lateral_m', float(com @ lat0)), ('pitch_deg', pitch - p0), ('roll_deg', roll - r0),
                     ('pitch_imu_deg', math.degrees(math.atan2(gi[0], -gi[2]))), ('pitch_rate_dps', math.degrees(float(w[1]))),
                     ('tilt_deg', tilt), ('gyro_max', float(np.abs(w).max())),
                     ('clear_l_mm', 1000 * float(pts[0, 2])), ('clear_r_mm', 1000 * float(pts[1, 2])),
                     ('load_l_bw', float(loads[0])), ('load_r_bw', float(loads[1])),
                     ('vfoot_l', float(vel[0, :2] @ fwd0)), ('vfoot_r', float(vel[1, :2] @ fwd0)),
                     ('e_abs', float(np.abs(env.last_parts.get('e', np.zeros(8))).mean()) if kind == 'v7' else 0.0)):
            tr[k].append(v)
        qc.append(np.asarray(e.episode.target_buf[-1], float).copy())
        qm.append((d.qpos[e.qpos_idx] - e.servo.joint_offset).copy())
        qf.append(np.asarray(getattr(e, 'fb_q', d.qpos[e.qpos_idx]), float).copy())
        if term:
            mm = info_last.get('episode_metrics', {})
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'term')
            stop_t = t
            break
        if trunc or t >= PROFILES[task['profile']]['seconds'] - 1e-9:
            break
    T = {k: np.asarray(v, float) for k, v in tr.items()}
    T['q_cmd'], T['q_meas'], T['q_fb'] = np.degrees(np.array(qc)), np.degrees(np.array(qm)), np.degrees(np.array(qf))
    row = {k: task[k] for k in ('policy', 'profile', 'placement', 'kg', 'seed')}
    row['standable'] = bool(info.get('standable', True))
    row['mass_kg'] = float(e.model.body_mass[1:].sum())
    row.update(metrics(T, stop, stop_t, task['profile']))
    if task.get('trace'):
        row['trace'] = {k: v.tolist() for k, v in T.items()}
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def planned_distance(profile):
    """integrated command over the full profile duration (linear ramp, then hold) [m] - the distance the walker was asked to cover"""
    P = PROFILES[profile]
    t_r = P['v'] / P['accel']
    T = P['seconds']
    return 0.5 * P['accel'] * min(T, t_r) ** 2 + P['v'] * max(0.0, T - t_r)


def swings(T):
    """clean swings per foot: [(foot, t_off, t_on, peak clearance mm)] (foot off the floor >= MIN_SWING_S)."""
    out, dt = [], float(np.median(np.diff(T['t']))) if len(T['t']) > 1 else 0.02
    for f, (ck, lk) in enumerate((('clear_l_mm', 'load_l_bw'), ('clear_r_mm', 'load_r_bw'))):
        off = (T[lk] < LIFT_BW) & (T[ck] > LIFT_MM)
        i, n = 0, len(off)
        while i < n:
            if off[i]:
                j = i
                while j < n and off[j]:
                    j += 1
                if (j - i) * dt >= MIN_SWING_S - 1e-9:
                    out.append((f, float(T['t'][i]), float(T['t'][min(j, n - 1)]), float(T[ck][i:j].max())))
                i = j
            else:
                i += 1
    return sorted(out, key=lambda s: s[1])


def metrics(T, stop, stop_t, profile):
    t = T['t']
    sw = swings(T)
    t2 = sw[1][2] if len(sw) >= 2 else min(3.0, float(t[-1]))
    k2 = t <= t2 + 1e-9
    err = T['q_cmd'] - T['q_meas']
    drag = np.zeros(len(t), bool)
    drag_mm = 0.0
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    for ck, lk, vk in (('clear_l_mm', 'load_l_bw', 'vfoot_l'), ('clear_r_mm', 'load_r_bw', 'vfoot_r')):
        dk = (T[ck] < DRAG_MM) & (T[lk] < DRAG_BW) & (T[vk] > DRAG_V)
        drag |= dk
        drag_mm += 1000 * float(np.sum(T[vk][dk]) * dt)
    pi_bad = (T['tilt_deg'] > PI_TILT_DEG) | (T['gyro_max'] > PI_GYRO)
    pi_t = float(t[np.argmax(pi_bad)]) if pi_bad.any() else None
    travel, cmd_d = float(T['travel_m'][-1]), float(T['cmd_dist_m'][-1])
    ratio = travel / planned_distance(profile)               # vs the WHOLE profile: an early stop / fall scores low
    clear_all = [s[3] for s in sw]
    clear_2 = [s[3] for s in sw[:2]]
    shuffle = float(np.mean([c < 3.0 for c in clear_all])) if clear_all else 1.0
    drag_share = float(drag.mean())
    p_fwd, p_back = float(T['pitch_deg'][k2].max()), float(T['pitch_deg'][k2].min())
    cr = (t >= 6.0) & (t <= 10.0 + 1e-9)
    cruise = float((T['travel_m'][cr][-1] - T['travel_m'][cr][0]) / (t[cr][-1] - t[cr][0])) if profile == 'native' and cr.sum() > 20 else float('nan')
    stopped = stop is not None
    m = {
        'stop': stop or '', 'stop_t': stop_t, 'stopped': float(stopped), 'pi_trip': float(pi_t is not None), 'pi_trip_t': pi_t,
        't_end': float(t[-1]), 't_2steps': float(t2), 'n_swings_2s_window': int(sum(1 for s in sw if s[1] <= t2)),
        'pitch_fwd_2s': p_fwd, 'pitch_back_2s': p_back, 't_pitch_fwd_2s': float(t[k2][np.argmax(T['pitch_deg'][k2])]),
        't_pitch_back_2s': float(t[k2][np.argmin(T['pitch_deg'][k2])]),
        'pitch_fwd_all': float(T['pitch_deg'].max()), 'pitch_back_all': float(T['pitch_deg'].min()),
        'pitch_fwd_3s': float(T['pitch_deg'][t <= 3.0 + 1e-9].max()), 'pitch_back_3s': float(T['pitch_deg'][t <= 3.0 + 1e-9].min()),
        't_pitch_fwd_3s': float(t[t <= 3.0 + 1e-9][np.argmax(T['pitch_deg'][t <= 3.0 + 1e-9])]),
        't_pitch_back_3s': float(t[t <= 3.0 + 1e-9][np.argmin(T['pitch_deg'][t <= 3.0 + 1e-9])]),
        'pitch_rate_peak_2s': float(np.abs(T['pitch_rate_dps'][k2]).max()),
        't_first_lift': float(sw[0][1]) if sw else float('nan'),
        'clear_2s_mm': float(np.median(clear_2)) if clear_2 else 0.0, 'clear_mm': float(np.median(clear_all)) if clear_all else 0.0,
        'n_swings': len(sw), 'swing_rate': len(sw) / max(float(t[-1]), 1e-6), 'shuffle_frac': shuffle,
        'drag_2s_s': float(drag[k2].sum() * dt), 'drag_s': float(drag.sum() * dt), 'drag_share': drag_share, 'drag_mm': drag_mm,
        'track_rms_2s': float(np.sqrt(np.mean(err[k2][:, SAG] ** 2))), 'track_rms': float(np.sqrt(np.mean(err[:, SAG] ** 2))),
        'track_max': float(np.abs(err).max()),
        'travel_m': travel, 'cmd_dist_m': cmd_d, 'travel_ratio': ratio, 'cruise_mps': cruise,
        'lateral_m': float(T['lateral_m'][-1]), 'e_abs_mean': float(T['e_abs'].mean()),
    }
    m['walk_ok'] = float((not stopped) and pi_t is None and ratio >= 0.7 and len(sw) >= 4 and shuffle <= 0.25 and drag_share <= 0.20)
    pk = max(abs(p_fwd), abs(p_back))
    m['walk_score'] = float(float(np.clip(ratio, -0.5, 1.1)) - 1.0 * stopped - 0.5 * (pi_t is not None) - 0.5 * shuffle
                            - drag_share - 0.03 * max(0.0, pk - 5.0))
    return m


# --------------------------------------------------------------------------------------------------------- driver side
KEYS = ['walk_ok', 'walk_score', 'stopped', 'pi_trip', 'pitch_fwd_2s', 'pitch_back_2s', 'pitch_fwd_3s', 'pitch_back_3s', 'pitch_rate_peak_2s', 't_first_lift', 'clear_2s_mm',
        'clear_mm', 'n_swings', 'shuffle_frac', 'drag_2s_s', 'drag_share', 'drag_mm', 'track_rms_2s', 'track_rms', 'track_max', 'travel_m',
        'travel_ratio', 'cruise_mps', 'lateral_m']


def evaluate(policies, profile, masses, seed_list, pool, trace=False):
    tasks = [dict(policy=p, profile=profile, placement=pl, kg=kg, seed=s, trace=trace) for p in policies for pl, kg in masses for s in seed_list]
    rows = pool.map(run, tasks, chunksize=1)
    bad = {(r['placement'], r['seed']) for r in rows if not r['standable']}
    return [r for r in rows if (r['placement'], r['seed']) not in bad], sorted(bad)


def summarize(rows, policy, profile, placements=None):
    R = [r for r in rows if r['policy'] == policy and r['profile'] == profile and (placements is None or r['placement'] in placements)]
    out = {'n': len(R)}
    for k in KEYS:
        v = np.array([r[k] for r in R if r[k] is not None and np.isfinite(r[k])], float)
        out[k] = float(v.mean()) if len(v) else float('nan')
    out['stop_reasons'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    return out


def paired(rows, a, b, profile, key, placements=None, b_rows=None):
    """mean and 95 % CI of (a - b) on identical (placement or seed) episodes; b_rows: b from another result set paired by seed."""
    A = {(r['placement'], r['seed']): r for r in rows if r['policy'] == a and r['profile'] == profile and (placements is None or r['placement'] in placements)}
    src = b_rows if b_rows is not None else rows
    if b_rows is None:
        Bm = {(r['placement'], r['seed']): r for r in src if r['policy'] == b and r['profile'] == profile}
        pairs = [(A[k][key], Bm[k][key]) for k in A if k in Bm]
    else:
        Bm = {r['seed']: r for r in src if r['policy'] == b and r['profile'] == profile}
        pairs = [(A[k][key], Bm[k[1]][key]) for k in A if k[1] in Bm]
    dlt = np.array([x - y for x, y in pairs if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)], float)
    if len(dlt) < 2:
        return {'n': len(dlt), 'mean': float('nan'), 'ci': [float('nan')] * 2}
    se = dlt.std(ddof=1) / math.sqrt(len(dlt))
    return {'n': int(len(dlt)), 'mean': float(dlt.mean()), 'ci': [float(dlt.mean() - 1.96 * se), float(dlt.mean() + 1.96 * se)]}


def pool(n=9):
    return mp.get_context('spawn').Pool(n)


def main():
    ap = argparse.ArgumentParser(description='matched V06 / V7 evaluation at 1.806 kg (simulation only)')
    ap.add_argument('--policies', nargs='+', default=['V06'])
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--block', default='V7_BASE', choices=['V7_DEV', 'V7_BASE'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = seeds(a.block, a.n)
    with pool() as P:
        res = {}
        for prof in PROFILES:
            rows, bad = evaluate(a.policies, prof, MASS_1806, s, P)
            res[prof] = {'rows': rows, 'unstandable': bad, 'summary': {p: summarize(rows, p, prof) for p in a.policies}}
    (out / 'eval.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(json.dumps({p: {k: v['summary'] for k, v in res.items()} for p in a.policies}, indent=1, default=float)[:4000])


if __name__ == '__main__':
    main()
