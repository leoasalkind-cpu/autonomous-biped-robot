#!/usr/bin/env python3
"""V131 videos (SIMULATION ONLY, 12-20 05:30; = ../v130_20261219/video_v130.py on imit131 + eval_v131, same layout and options, plus
--rug FLOOR for every column: hard (default) | soft_mild | rug_soft | rug_pile3 | rug_thick (eval_v131.RUGS) | JSON {solref_t, solimp_w,
margin}. The soft floor changes only the contact physics (softer, sinking contact; the pile margin makes the ground act 0-6 mm above
the drawn floor), so on a rug the feet look slightly sunk into / floating over the drawn floor. Labels name the floor. V127 docstring: (12-19; = speedsters/v125_20261217/video_v126.py on imit127 + eval_v127, plus an optional fixed
disturbance protocol per column: --pert std (eval_v127.std_protocol: push 0.6 at 3 s, trip 0.7 at 6 s, slip or sag 1.0 at 9 s by seed) or a
JSON list [[t, kind, strength, angle|null], ...], applied to the columns in --pert-cols (default: all); those columns' labels name the
disturbances, and their times are in the per-column json), the usual layout (experiments/videos_20261209/straight_line_videos.py): 3D view from behind on the
green start line with footprints, FRONT + SIDE views, top-down map with the torso path, live stats (speed, heading, pitch, roll), then
the slow-motion 5 s launch with side / front views, torso pitch / roll and joint plots (target vs actual).
Each column = one checkpoint from a standing start on the V125/V126 training env (imit125 = imit124.RunRampEnv + fixed friction:
real-servo speed and bus timing, measured bus 'A'), 12 s, deterministic policy, its own speed plan: 'self' (own leg-speed estimate +
the governor lead the checkpoint was TRAINED with, eval_v125.trained_gov: 0.03 for V126 and v125_stable from 15.0M) or 'time' (timed
ramp 0.10 m/s^2), at the checkpoint's trained top speed, on floor friction MU (condim 4 + the friction study's torsion; 'rand' = V124's
random 0.5-1.2).
    video_v131.py --name NAME --seed SEED --title TEXT --model STEM PACE MU LABEL ROLE [--model ...] [--pert std|JSON] [--pert-cols 0,2]
                  [--rug hard|soft_mild|rug_soft|rug_pile3|rug_thick|JSON] [--workers 3]"""
import argparse
import json
import math
import multiprocessing as mp
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SP = HERE.parent
EXP = SP.parent / 'experiments'
sys.path.insert(0, str(EXP / 'videos_20261209'))
import straight_line_videos as S  # noqa: E402

ACCEL = 0.10


def run_one_v131(job):
    import torch as th
    th.set_num_threads(1)
    sys.path.insert(0, str(HERE))
    import imit131 as J
    import eval_v131 as EV
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    import mujoco
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    stem = job['stem']
    m_ = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(stem + '_state.json').read_text())
    mon = J.make_env(0, job['seed'], v_top=float(st['v_top']))()
    e = mon.env
    gov = EV.trained_gov(stem)
    e.set_cfg({'p_ramp': 1.0, 'p_weak_r': 0.0, 'pace': job['pace'], 'p_pace_time': 0.0, 'accel': [ACCEL, ACCEL], 'fric_mu': job['mu'],
               'fric_mu_range': None, 'pert_p': 0.0, 'pert_fixed': job.get('pert'), 'rug_p': 0.0, 'rug_fixed': job.get('rug', 'hard'),
               **{k: gov[k] for k in EV.GOV_KEYS}})
    obs, _ = mon.reset(seed=job['seed'])
    cap = {'qpos': [], 't': [], 'feet': [], 'load': [], 'sole_z': [], 'tgt': [], 'qj': [], 'fmat': [], 'h': [], 'pitch': [], 'roll': [], 'plan': []}
    x0 = e.data.qpos[0:2].copy()
    yaw0 = float(e.command.heading_target)
    done, info = False, {}
    pev, kn0 = [], {k: 0 for k in J.KINDS}
    while not done:
        a, _ = m_.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        cap['qpos'].append(e.data.qpos.copy())
        cap['t'].append(e.t_now())
        cap['feet'].append([e.data.xpos[e.foot_bodies[k]][:2].copy() for k in (0, 1)])
        cap['load'].append((e.foot_forces() / max(float(e.weight), 1e-6)).tolist())
        pts, _ = e.soles()
        cap['sole_z'].append([float(pts[k][2]) for k in (0, 1)])
        cap['fmat'].append(np.asarray(e.data.xmat[e.foot_bodies], float).reshape(-1, 3, 3)[:, :2, :].copy())
        cap['tgt'].append(np.asarray(e.episode.target_buf[-1], float).copy())
        cap['qj'].append(e.data.qpos[e.qpos_idx].copy())
        cap['h'].append(math.degrees(float(e.heading_error())))
        g = e.gravity_robot()
        cap['pitch'].append(math.degrees(math.atan2(g[0], -g[2])))
        cap['roll'].append(math.degrees(math.atan2(-g[1], -g[2])))
        cap['plan'].append(float(e.v_tgt))
        if e.P is not None:
            for k_ in J.KINDS:
                if e.P['kind_n'][k_] > kn0[k_]:
                    pev.append([round(float(cap['t'][-1]), 2), k_])
            kn0 = dict(e.P['kind_n'])
    im = info['imit']
    fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
    lat = np.array([-fwd[1], fwd[0]])
    loc = lambda p: (float((np.asarray(p) - x0) @ fwd), float((np.asarray(p) - x0) @ lat))  # noqa: E731
    n = len(cap['t'])
    torso = [loc(q[0:2]) for q in cap['qpos']]
    row = {'completed': im['stop'] is None, 'stop': im['stop'], 'stop_t': cap['t'][-1], 'dist_m': torso[-1][0], 'lat_end_m': torso[-1][1],
           'head_end_deg': float(np.mean(cap['h'][-25:]))}
    margin = 0.0
    # touchdowns + swing apex per foot (as straight_line_videos.run_one)
    td, cur = [], [None, None]
    for k in range(n):
        for leg in (0, 1):
            ld = cap['load'][k][leg]
            if ld <= 0.05:
                z = 1000 * (cap['sole_z'][k][leg] - margin)
                cur[leg] = z if cur[leg] is None else max(cur[leg], z)
            elif ld > 0.3 and cur[leg] is not None:
                fx, fy = loc(cap['feet'][k][leg])
                td.append({'k': k, 'leg': leg, 'x': fx, 'y': fy, 'world': cap['feet'][k][leg].tolist(), 'apex_mm': cur[leg]})
                cur[leg] = None
    FM = cap['fmat']
    fax = []
    for leg in (0, 1):
        R0 = FM[0][leg]
        ax, sg = max(((a_, g_) for a_ in range(3) for g_ in (1.0, -1.0)), key=lambda t_: t_[1] * float(R0[:, t_[0]] @ fwd))
        v0 = sg * R0[:, ax]
        fax.append((ax, sg, math.atan2(float(v0 @ lat), float(v0 @ fwd))))
    for s_ in td:
        ax, sg, a0 = fax[s_['leg']]
        vv = sg * FM[s_['k']][s_['leg']][:, ax]
        a_ = math.atan2(float(vv @ lat), float(vv @ fwd)) - a0
        s_['yaw'] = math.degrees((a_ + math.pi) % (2 * math.pi) - math.pi)
    # render (as straight_line_videos.run_one)
    m = e.model
    gnd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    if gnd >= 0 and m.geom_type[gnd] == mujoco.mjtGeom.mjGEOM_PLANE:
        m.geom_size[gnd, 0] = max(m.geom_size[gnd, 0], 12.0)
        m.geom_size[gnd, 1] = max(m.geom_size[gnd, 1], 12.0)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, job['vw'])
    m.vis.global_.offheight = max(m.vis.global_.offheight, job['vh'])
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, job['vh'], job['vw'], max_geom=12000)
    sw = (job['vw'] // 2 - 4) // 2 * 2
    r2 = mujoco.Renderer(m, S.SMALL_H, sw, max_geom=12000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    rot = np.array([[fwd[0], lat[0], 0.0], [fwd[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
    FOOT = [np.array([0.15, 0.39, 0.92, 1.0], np.float32), np.array([0.91, 0.35, 0.05, 1.0], np.float32)]

    def add(sc, kind, size, pos, rgba, R=rot):
        if sc.ngeom < sc.maxgeom:
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], kind, np.asarray(size, float), np.asarray(pos, float), R, rgba)
            sc.ngeom += 1
    frames, fronts, sides = [], [], []
    zf = margin + 0.0008

    def marks(sc, k):
        add(sc, mujoco.mjtGeom.mjGEOM_BOX, [3.0, 0.0025, 0.0004], [*(x0 + 2.85 * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for j in range(-1, 61):                                      # 10 cm ticks across the line (6 m)
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.0015, 0.03, 0.0004], [*(x0 + 0.1 * j * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for s in td:
            if s['k'] > k:
                break
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.012, 0.008, 0.0005], [*s['world'], zf + 0.0002], FOOT[s['leg']])
    for k in range(S.SUB - 1, n, S.SUB):
        d.qpos[:] = cap['qpos'][k]
        mujoco.mj_forward(m, d)
        xf = torso[k][0]
        look = x0 + xf * fwd
        cam.lookat[:] = [look[0] + 0.12 * fwd[0], look[1] + 0.12 * fwd[1], 0.10]
        cam.distance, cam.elevation, cam.azimuth = 1.05, -32.0, math.degrees(yaw0)
        r.update_scene(d, camera=cam)
        marks(r.scene, k)
        frames.append(r.render().copy())
        p = d.xpos[1]
        for az, store in ((180.0, fronts), (90.0, sides)):
            cam.lookat[:] = [p[0], p[1], 0.17]
            cam.distance, cam.elevation, cam.azimuth = 0.85, -8.0, math.degrees(yaw0) + az
            r2.update_scene(d, camera=cam)
            marks(r2.scene, k)
            store.append(r2.render().copy())
    r.close()
    r2.close()
    nl = min(n, int(round(S.LAUNCH_S / 0.02)))
    fw = (job['vw'] - S.LSIDE[0] - 6) // 2 * 2
    r3 = mujoco.Renderer(m, S.LSIDE[1], S.LSIDE[0], max_geom=12000)
    r4 = mujoco.Renderer(m, S.LSIDE[1], fw, max_geom=12000)
    ls, lf = [], []
    for k in range(nl):
        d.qpos[:] = cap['qpos'][k]
        mujoco.mj_forward(m, d)
        p = d.xpos[1]
        for rr, az, dist, store in ((r3, 90.0, 0.85, ls), (r4, 180.0, 0.90, lf)):
            cam.lookat[:] = [p[0], p[1], 0.17]
            cam.distance, cam.elevation, cam.azimuth = dist, -8.0, math.degrees(yaw0) + az
            rr.update_scene(d, camera=cam)
            marks(rr.scene, k)
            store.append(rr.render().copy())
    r3.close()
    r4.close()
    tg, qj = np.stack(cap['tgt'][:nl]), np.stack(cap['qj'][:nl])
    q0 = qj[0].copy()
    extra = {'l_side': np.stack(ls), 'l_front': np.stack(lf), 'l_pitch': np.asarray(cap['pitch'][:nl], float), 'l_roll': np.asarray(cap['roll'][:nl], float),
             'l_tgt': np.degrees(tg - q0), 'l_qj': np.degrees(qj - q0), 'pitch_t': np.asarray(cap['pitch'], float), 'roll_t': np.asarray(cap['roll'], float),
             'cmd_t': np.asarray(cap['plan'], float)}
    out = S.OUT / job['video'] / f"{job['idx']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = None if row['completed'] else f"{row['stop']} at {row['stop_t']:.1f} s"
    np.savez_compressed(out, frames=np.stack(frames), fronts=np.stack(fronts), sides=np.stack(sides), t=np.array(cap['t']), torso=np.array(torso),
                        head=np.array(cap['h']), **extra)
    meta = {'label': job['label'], 'role': job['role'], 'td': [{k: v for k, v in s.items() if k != 'world'} for s in td], 'stop': stop,
            'dist_m': row['dist_m'], 'lat_end_m': row['lat_end_m'], 'head_end_deg': row['head_end_deg'], 'n': n, 'walk_s': job['walk_s'],
            'v_end': im.get('v_end'), 't_reach_s': im.get('t_reach_s'), 'v_top': float(st['v_top']), 'mu': job['mu'],
            'fric_mu_used': im.get('fric_mu'), 'gov_lead': gov['gov_lead'], 'gov_src': gov['src'], 'pert_protocol': job.get('pert'),
            'pert_events': pev, 'pert_ok': im.get('pert_ok'), 'pert_n': im.get('pert_n'), 'rug': job.get('rug_name', 'hard')}
    (out.with_suffix('.json')).write_text(json.dumps(meta, default=float))
    return job['label'], stop, round(row['dist_m'], 2), round(100 * row['lat_end_m'], 1)


def main():
    sys.path.insert(0, str(HERE))
    import eval_v131 as EV
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--title', required=True)
    ap.add_argument('--model', nargs=5, action='append', metavar=('STEM', 'PACE', 'MU', 'LABEL', 'ROLE'), required=True)
    ap.add_argument('--band', default=None, help='pitch band lo,hi deg (green) for the stats')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--pert', default=None, help="'std' or a JSON list [[t, kind, strength, angle_deg|null], ...]")
    ap.add_argument('--pert-cols', default=None, help='comma list of column indices that get the disturbances (default: all)')
    ap.add_argument('--rug', default='hard', help='floor for every column: hard | soft_mild | rug_soft | rug_pile3 | rug_thick | JSON')
    a = ap.parse_args()
    nm = len(a.model)
    vw = min(S.W // nm - 16, 620)
    cols = set(range(nm)) if a.pert_cols is None else {int(x) for x in a.pert_cols.split(',')}
    proto = None if not a.pert else (EV.std_protocol(a.seed) if a.pert == 'std' else [list(x) for x in json.loads(a.pert)])
    desc = '' if not proto else ' + ' + ', '.join(f'{k} {s:g} at {tt:g} s' for tt, k, s, _ in proto)
    rug = EV.RUGS[a.rug] if a.rug in EV.RUGS else json.loads(a.rug)
    rname = a.rug if a.rug in EV.RUGS else 'custom floor ' + a.rug
    fdesc = '' if rname == 'hard' else f' on {rname}'
    labs = [lab + fdesc + (desc if i in cols else '') for i, (_, _, _, lab, _) in enumerate(a.model)]
    jobs = [{'video': a.name, 'idx': i, 'stem': str(Path(st).resolve()), 'pace': pace, 'mu': None if mu == 'rand' else float(mu), 'label': labs[i],
             'role': role, 'seed': a.seed, 'vw': vw - vw % 2, 'vh': 400, 'walk_s': 12.0, 'pert': proto if i in cols else None, 'rug': rug, 'rug_name': rname}
            for i, (st, pace, mu, lab, role) in enumerate(a.model)]
    shutil.rmtree(S.OUT / a.name, ignore_errors=True)
    with mp.get_context('spawn').Pool(min(nm, a.workers), maxtasksperchild=1) as p:
        for res in p.imap_unordered(run_one_v131, jobs):
            print('ran', res, flush=True)
    v = {'name': a.name, 'title': a.title, 'models': [(labs[i], role, st) for i, (st, _, _, _, role) in enumerate(a.model)], 'walk_s': 12.0,
         'pitch_note': 'Pitch = simulated torso pitch (+ = nose down; the run gaits lean forward by design).'}
    if a.band:
        v['band'] = tuple(float(x) for x in a.band.split(','))
    S.VIDEOS.append(v)
    path = S.compose(v)
    for dd in (S.OUT / a.name).glob('*_npy'):
        shutil.rmtree(dd, ignore_errors=True)
    dst = HERE / 'videos' / f'{a.name}.mp4'
    dst.parent.mkdir(exist_ok=True)
    shutil.copy2(path, dst)
    Mt = [json.loads(p_.read_text()) for p_ in sorted((S.OUT / a.name).glob('*.json'))]
    print('wrote', dst, json.dumps([{'label': m['label'], 'stop': m['stop'], 'dist_m': round(m['dist_m'], 2),
                                     'lat_end_cm': round(100 * m['lat_end_m'], 1), 'v_end': m.get('v_end'), 'mu': m.get('fric_mu_used'),
                                     'lead': m.get('gov_lead'), 'pert': m.get('pert_events'), 'pert_ok': [m.get('pert_ok'), m.get('pert_n')], 'rug': m.get('rug')} for m in Mt], default=str))


if __name__ == '__main__':
    main()
