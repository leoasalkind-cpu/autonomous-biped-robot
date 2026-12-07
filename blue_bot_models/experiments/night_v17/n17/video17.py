"""V17 turn and lift videos / trajectories (SIMULATION ONLY).

turn_job   matched Turn_Left(90) and Turn_Right(90) (same seed, placement, grip, command time): one row per direction, panels side | top-down path
           with heading arrows | heading vs time (intended trajectory, measured heading, target); command / stop / standing markers.
lift_job   V16's video (side | front, ankle-centre dots, live lift in cm) with the V17 lift environment (final16._vjob, configs redirected).
lift_traj  requested vs achieved ankle lift per swing: achieved = ankle joint centre above its lift-off height (V16 definition); requested = the same
           point with every joint at its COMMANDED servo target (forward kinematics on the actual torso pose)."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common17 as C17  # noqa: E402

for p in (C17.PKG / 'experiments/walk_v11/v11', C17.PKG / 'experiments/walk_v9/v9'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _font(sz, bold=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def _heading_panel(r, t, W=400, H=300):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    tr = r.get('trace') or []
    tc = r.get('cmd_t') or 0.0
    A = r['angle_deg']
    sgn = 1.0 if A > 0 else -1.0
    hc = None
    for row in tr:
        if row[0] >= tc - 1e-9:
            hc = row[3]
            break
    if hc is None or not tr:
        dr.text((10, 10), 'no turn trace', fill=(0, 0, 0), font=_font(12))
        return np.asarray(im)
    t1 = tr[-1][0]
    x0, x1, y0, y1 = 44, W - 10, 28, H - 30
    T = lambda s: x0 + (x1 - x0) * (s - (tc - 1.0)) / max(t1 - (tc - 1.0), 1e-6)  # noqa: E731
    lo, hi = -20.0, 110.0
    Y = lambda d: y1 - (y1 - y0) * (d - lo) / (hi - lo)  # noqa: E731
    for g in (0, 45, 90):
        dr.line([x0, Y(g), x1, Y(g)], fill=(225, 225, 225))
        dr.text((6, Y(g) - 7), f'{g:+d}' if g else '0', fill=(90, 90, 90), font=_font(10))
    dr.line([x0, Y(90), x1, Y(90)], fill=(21, 128, 61), width=1)
    dr.rectangle([x0, Y(95), x1, Y(85)], outline=(187, 247, 208))
    def unwrap(seq):                                                        # noqa: E306
        out, prev = [], None
        for v in seq:
            if prev is not None:
                while v - prev > 180:
                    v -= 360
                while v - prev < -180:
                    v += 360
            out.append(v)
            prev = v
        return out
    rows = [row for row in tr if row[0] >= tc - 1.0]
    yaw = unwrap([row[3] for row in rows])
    ref = unwrap([row[4] for row in rows])
    base = unwrap([hc] + [row[3] for row in rows])[0]
    pa = [(T(row[0]), Y(sgn * (y - base))) for row, y in zip(rows, yaw)]
    pr = [(T(row[0]), Y(sgn * (y - base))) for row, y in zip(rows, ref) if row[0] >= tc]
    if len(pr) > 1:
        dr.line(pr, fill=(160, 160, 160), width=2)
    if len(pa) > 1:
        dr.line(pa, fill=(37, 99, 235), width=2)
    for tm, col, lab in ((tc, (185, 28, 28), 'command'), (r.get('stop_req_t'), (180, 120, 0), 'stop'), (r.get('standing_t'), (21, 128, 61), 'standing')):
        if tm is not None:
            dr.line([T(tm), y0, T(tm), y1], fill=col, width=1)
            dr.text((T(tm) + 2, y0 - 14 if lab != 'stop' else y0), lab, fill=col, font=_font(10))
    dr.line([T(min(t, t1)), y0, T(min(t, t1)), y1], fill=(0, 0, 0), width=1)
    dr.text((x0, 6), f"turned (deg, toward {'left' if A > 0 else 'right'}): blue measured, grey intended", fill=(30, 30, 30), font=_font(11))
    dr.text((x0, H - 18), 'time (s)', fill=(90, 90, 90), font=_font(10))
    return np.asarray(im)


def _path_panel(r, t, W=400, H=300):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    tr = r.get('trace') or []
    if not tr:
        return np.asarray(im)
    tc = r.get('cmd_t') or 0.0
    xs = np.array([row[1] for row in tr])
    ys = np.array([row[2] for row in tr])
    k0 = next((i for i, row in enumerate(tr) if row[0] >= tc), 0)
    cx, cy = xs[k0], ys[k0]
    h0 = math.radians(tr[k0][3])
    c, s = math.cos(-h0 + math.pi / 2), math.sin(-h0 + math.pi / 2)             # command heading points UP
    P = [((x - cx) * c - (y - cy) * s, (x - cx) * s + (y - cy) * c) for x, y in zip(xs, ys)]
    px = [q[0] for q in P] + [0.0]
    py = [q[1] for q in P] + [0.0]
    span_x, span_y = max(max(px) - min(px), 0.15), max(max(py) - min(py), 0.15)
    sc = min((W - 30) / span_x, (H - 50) / span_y)                              # px per m, path fitted to the panel
    mx, my = (max(px) + min(px)) / 2, (max(py) + min(py)) / 2
    U = lambda p: (W / 2 + sc * (p[0] - mx), (H + 20) / 2 - sc * (p[1] - my))  # noqa: E731
    g0x, g0y = math.floor((mx - span_x) / 0.1) * 0.1, math.floor((my - span_y) / 0.1) * 0.1
    for k in range(0, int(2 * max(span_x, span_y) / 0.1) + 3):
        gx, gy = g0x + 0.1 * k, g0y + 0.1 * k
        dr.line([U((gx, my - 2 * span_y)), U((gx, my + 2 * span_y))], fill=(232, 232, 232))
        dr.line([U((mx - 2 * span_x, gy)), U((mx + 2 * span_x, gy))], fill=(232, 232, 232))
    upto = [i for i, row in enumerate(tr) if row[0] <= t + 1e-9]
    if len(upto) > 1:
        dr.line([U(P[i]) for i in upto], fill=(37, 99, 235), width=2)
    for i in upto[::5] + upto[-1:]:
        a = math.radians(tr[i][3]) - h0 + math.pi / 2
        p = U(P[i])
        dr.line([p, (p[0] + 14 * math.cos(a), p[1] - 14 * math.sin(a))], fill=(30, 30, 30) if i == upto[-1] else (150, 150, 150), width=2 if i == upto[-1] else 1)
    A = math.radians(r['angle_deg'])
    p = U((0, 0))
    a = math.pi / 2 + A
    dr.line([p, (p[0] + 40 * math.cos(a), p[1] - 40 * math.sin(a))], fill=(21, 128, 61), width=3)
    dr.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(185, 28, 28))
    dr.text((6, 6), 'top-down torso path from the command (10 cm grid); red = turn point, green = target heading', fill=(30, 30, 30), font=_font(11))
    return np.asarray(im)


def turn_job(job):
    import eval17 as E17
    import v9_video as V9V
    from PIL import Image
    from env_t17 import TurnEnv
    V9V.VW, V9V.VH = 400, 300
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for tk in job['tasks']:
        r = E17.run_turn({**tk, 'capture': True})
        rows.append(r)
    cfg = C17.load_config(job['cfg'])
    env = TurnEnv(C17.cfg_d_turn(cfg), mode='parent')
    views = V9V.Views(env.env.model)
    tmax = max(r['capture']['t'][-1] for r in rows)
    fd = out / f"frames_{job['name']}"
    fd.mkdir(exist_ok=True)
    for fi, t in enumerate(np.arange(0.0, tmax + 1e-9, 1 / 30.0)):
        blocks = []
        for r in rows:
            cap = r['capture']
            te = min(t, cap['t'][-1])
            k = int(np.clip(np.searchsorted(np.asarray(cap['t']), te, side='right') - 1, 0, len(cap['t']) - 1))
            h = float(r['trace9'][0]['yaw'])
            o = np.asarray(r['trace9'][0]['torso_xy'], float)
            side = views.render(np.asarray(cap['qpos'][k]), 'side', h, o)
            lines = [(f"{job['label']} | Turn_{'Left' if r['angle_deg'] > 0 else 'Right'}(90) | t {te:5.2f} s", (20, 20, 20))]
            if r.get('cmd_t') is not None and te >= r['cmd_t']:
                lines.append((f"command at {r['cmd_t']:.2f} s ({r.get('swing_at_cmd')})", (185, 28, 28)))
            if r.get('standing_t') is not None and te >= r['standing_t']:
                lines.append((f"STANDING at {r['standing_t']:.2f} s", (21, 128, 61)))
            if te >= cap['t'][-1] - 0.5:
                lines.append(('RESULT: ' + ('TURN SUCCESS' if r['success'] else 'FAILED ' + (r['protective_stop'] or ', '.join(k for k, v in (r['checks'] or {}).items() if not v))),
                              (21, 128, 61) if r['success'] else (185, 28, 28)))
                if r.get('final_err_deg') is not None:
                    lines.append((f"final heading error {r['final_err_deg']:+.1f} deg (+ = too far)", (20, 20, 20)))
            side = V9V.text(side, lines, size=11)
            blocks.append(np.concatenate([np.asarray(side), _path_panel(r, te), _heading_panel(r, te)], axis=1))
            blocks.append(np.full((4, blocks[-1].shape[1], 3), 40, np.uint8))
        g = np.concatenate(blocks[:-1], axis=0)
        g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
        Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    '-movflags', '+faststart', str(out / f"{job['name']}.mp4")], check=True)
    for q in fd.glob('*.png'):
        q.unlink()
    fd.rmdir()
    meta = {'name': job['name'], 'label': job['label'], 'rows': [{k: r.get(k) for k in ('dir', 'seed', 'placement', 'grip', 'mu', 'cmd_t', 'swing_at_cmd', 'success',
                                                                                          'strict_hold', 'final_err_deg', 'overshoot_deg', 'settle_s', 'displacement_m',
                                                                                          'protective_stop', 'checks')} for r in rows]}
    (out / f"{job['name']}.json").write_text(json.dumps(meta, indent=1, default=float) + '\n')
    return job['name']


def lift_job(job):
    """final16._vjob with the V17 lift environment: configs 'L17:...' resolve to the V16 run config / calibration; the arm's LiftEnv is pre-installed."""
    import common16 as C16
    import eval16 as E16
    import final16 as F16
    c16, cal16 = C17.cfg16(), C17.cal16()
    o_load, o_cal = C16.load_config, C16.calib
    C16.load_config = lambda p=None: c16 if (p and str(p).startswith('L17')) else o_load(p)
    C16.calib = lambda p=None: cal16 if (p and str(p).startswith('L17')) else o_cal(p)
    arm, cfg_path = job['cfg'].split(':', 2)[1:]
    key = ('env', 'B_4cm', job['cfg'], job['cal'])
    if key not in E16._W:
        import torch as th
        th.set_num_threads(1)
        from env_l17 import LiftEnv
        env = LiftEnv(C17.cfg_d_lift(C17.load_config(cfg_path), arm, training=False, scorer=False))
        C17.push_state(env)
        E16._W[key] = (env, c16)
    return F16._vjob(job)


def lift_traj(task):
    """one nominal episode with the arm's LiftEnv: per-swing achieved and requested ankle lift (normalised swing time, 40 bins) per foot."""
    import mujoco
    import torch as th
    th.set_num_threads(1)
    from env_l17 import LiftEnv
    from stable_baselines3 import PPO
    cfg = C17.load_config(task['cfg17'])
    env = LiftEnv(C17.cfg_d_lift(cfg, task['arm'], training=False, scorer=False))
    C17.push_state(env)
    if task.get('orig_actuation'):
        env.extra_rad = 0.0
    env.set_eval(task['placement'], 1.76, 'pi', task['mu'])
    env.set_cmd(0.025)
    env.set_push(None)
    pol = PPO.load(task['zip'], device='cpu')
    obs, _ = env.reset(seed=int(task['seed']))
    e = env.env
    m = e.model
    aj = env._aj
    d2 = mujoco.MjData(m)
    recs = []
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        d = e.data
        ach = np.array([d.xanchor[j][2] for j in aj])
        d2.qpos[:] = d.qpos
        q_cmd = np.asarray(e.episode.target_buf[-1], float) + e.servo.joint_offset + (env.extra_rad * env._xf if env.extra_rad > 0 else 0.0)
        d2.qpos[e.qpos_idx] = np.clip(q_cmd, e.joint_lo, e.joint_hi)
        mujoco.mj_kinematics(m, d2)
        req = np.array([d2.xanchor[j][2] for j in aj])
        loads = np.asarray(e.tracker.loads, float) / e.weight
        recs.append((float(e.episode.t), ach, req, loads, d.qpos[e.qpos_idx].copy(), q_cmd.copy()))
        if term or trunc:
            break
    out = {'feet': {}, 'stop': (info.get('v9') or {}).get('stop', ''), 'joint_range_deg': None}
    q = np.array([r[4] for r in recs if r[0] > 2.0])
    if len(q):
        out['joint_range_deg'] = np.degrees(q.max(axis=0) - q.min(axis=0)).round(1).tolist()
        out['joint_names'] = ['L hip roll', 'L hip pitch', 'L knee', 'L ankle', 'R hip roll', 'R hip pitch', 'R knee', 'R ankle']
    for f in (0, 1):
        sw, cur = [], None
        for t, ach, req, loads, _, _ in recs:
            if cur is None and loads[f] < 0.02 and t > 2.0:
                cur = {'t0': t, 'a0': prev_a, 'r0': prev_r, 'a': [], 'r': [], 't': []}
            if cur is not None:
                if loads[f] > 0.10:
                    if t - cur['t0'] >= 0.06:
                        sw.append(cur)
                    cur = None
                else:
                    cur['a'].append(ach[f] - cur['a0'])
                    cur['r'].append(req[f] - cur['r0'])
                    cur['t'].append(t - cur['t0'])
            prev_a, prev_r = ach[f], req[f]
        bins = np.linspace(0, 1, 41)
        A, R, durs = [], [], []
        for s in sw:
            n = len(s['a'])
            if n < 3:
                continue
            x = np.linspace(0, 1, n)
            A.append(np.interp(bins, x, s['a']))
            R.append(np.interp(bins, x, s['r']))
            durs.append(s['t'][-1])
        out['feet'][f] = {'n': len(A), 'achieved_mean_m': np.mean(A, axis=0).tolist() if A else [], 'requested_mean_m': np.mean(R, axis=0).tolist() if R else [],
                          'achieved_swing_mean_m': float(np.mean([a.mean() for a in A])) if A else float('nan'),
                          'requested_swing_mean_m': float(np.mean([r.mean() for r in R])) if R else float('nan'), 'dur_s': float(np.mean(durs)) if durs else float('nan')}
    out['task'] = {k: task[k] for k in ('arm', 'seed', 'placement', 'grip', 'zip') if k in task}
    return out
