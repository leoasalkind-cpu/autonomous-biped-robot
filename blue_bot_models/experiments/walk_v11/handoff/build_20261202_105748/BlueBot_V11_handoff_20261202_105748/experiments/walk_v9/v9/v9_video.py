#!/usr/bin/env python3
"""Matched V9 videos (EVALUATION ONLY, simulation): frozen V8-C and the V9 branches on the SAME episode (seed, mass, friction, start).

    .venv/bin/python experiments/walk_v9/v9/v9_video.py --walkers V8C A:<zip> B:<zip> ... --grip low --out <dir> [--seed N]

One row per walker, three synchronized views: SIDE (with a floor ruler: marks every 50 mm, red = start), FRONT, and TOP-DOWN with both
foot paths drawn on the floor (planted = dark, swinging = left blue / right orange; torso path grey). Live text: time, WALK / RETURN,
torso travel vs commanded travel, each foot PLANT / SWING, credited clean steps, stop. Below: torso travel (solid) vs commanded
(dashed) for every walker on one clock with a cursor.
Outputs: walk_1x.mp4 (10 s walk + return), first_steps_0.25x.mp4 (start through the latest walker's second real step, >= 3 mm clearance and >= 4 mm forward, + 0.4 s),
paths.png (full top-down foot paths per walker), traces_<walker>.csv, metrics.json, meta.json.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common9 as C9  # noqa: E402
import v9_eval as VE  # noqa: E402

VW, VH = 320, 240
COLORS = ['#555555', '#2563eb', '#e8590c', '#0f8a6a', '#9333ea', '#b91c1c']
FOOT_RGBA = [np.array([0.15, 0.39, 0.92, 1.0], np.float32), np.array([0.91, 0.35, 0.05, 1.0], np.float32)]
PLANT_RGBA = np.array([0.12, 0.12, 0.12, 1.0], np.float32)


def label(w):
    return 'V8-C frozen' if w == 'V8C' else f'V9-{w.split(":")[0]}'


def rgb(c):
    return tuple(int(c[j:j + 2], 16) for j in (1, 3, 5))


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


def text(img, lines, xy=(5, 3), size=11):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    f = _font(size)
    y = xy[1]
    for ln, col in lines:
        dr.text((xy[0] + 1, y + 1), ln, fill=(255, 255, 255), font=f)
        dr.text((xy[0], y), ln, fill=col, font=f)
        y += size + 2
    return np.asarray(im)


class Views:
    def __init__(self, model):
        import mujoco
        self.m, self.mj = model, mujoco
        self.d = mujoco.MjData(model)
        self.r = mujoco.Renderer(model, VH, VW, max_geom=12000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        names = ('torso', 'left_hip_carrier', 'right_hip_carrier', 'left_thigh', 'right_thigh')
        self.upper = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}

    def _add(self, sc, kind, size, pos, rgba, rot=None):
        if sc.ngeom >= sc.maxgeom:
            return
        g = sc.geoms[sc.ngeom]
        self.mj.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten() if rot is None else rot, rgba)
        sc.ngeom += 1

    def render(self, qpos, view, h, origin, ruler=True, paths=None):
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        p = self.d.xpos[1]
        c = self.cam
        if view == 'side':
            c.lookat[:] = [p[0], p[1], 0.22]
            c.distance, c.elevation, c.azimuth = 0.95, -10.0, math.degrees(h) + 90.0
        elif view == 'front':
            c.lookat[:] = [p[0], p[1], 0.22]
            c.distance, c.elevation, c.azimuth = 0.95, -10.0, math.degrees(h) + 180.0
        else:
            c.lookat[:] = [p[0] - 0.07 * math.cos(h), p[1] - 0.07 * math.sin(h), 0.0]   # a little behind the robot: the recent trail stays in view
            c.distance, c.elevation, c.azimuth = 0.95, -89.9, math.degrees(h) + 90.0      # walking direction = image right
        self.r.update_scene(self.d, camera=c)
        sc = self.r.scene
        if view == 'top':                                   # torso / hips / thighs translucent so the feet and paths stay visible
            for i in range(sc.ngeom):
                g = sc.geoms[i]
                if g.objtype == self.mj.mjtObj.mjOBJ_GEOM and self.m.geom_bodyid[g.objid] in self.upper:
                    g.rgba[3] = 0.12
        ax = np.array([math.cos(h), math.sin(h)])
        lat = np.array([-ax[1], ax[0]])
        rot = np.array([[ax[0], lat[0], 0.0], [ax[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
        if ruler:
            for k in range(-2, 9):
                long_ = k % 2 == 0
                self._add(sc, self.mj.mjtGeom.mjGEOM_BOX, [0.0015, 0.04 if long_ else 0.025, 0.0006],
                          [*(origin + 0.05 * k * ax + (0.13 if long_ else 0.12) * lat), 0.0006], np.array([0.05, 0.05, 0.05, 1.0] if k else [0.85, 0.1, 0.1, 1.0], np.float32), rot)
        if paths is not None:
            for pt, rgba in paths:
                self._add(sc, self.mj.mjtGeom.mjGEOM_SPHERE, [0.0035, 0, 0], [pt[0], pt[1], 0.001], rgba)
        return self.r.render().copy()


def trail(tr9, k_now, step=1):
    pts = []
    for k in range(0, min(k_now + 1, len(tr9)), step):
        x = tr9[k]
        for f in range(2):
            pts.append((x['feet_xy'][f], FOOT_RGBA[f] if x['swing'][f] else PLANT_RGBA))
        if k % 3 == 0:
            pts.append((x['torso_xy'], np.array([0.6, 0.6, 0.6, 1.0], np.float32)))
    return pts


def plot_strip(walkers, S, t0, t1, width, height=230, path=None):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    fk, ft = _font(10), _font(12)
    X0, X1, Y0, Y1 = 60, width - 160, 22, height - 26
    hi = max(max(1000 * float(np.max(S[w]['x'])) for w in walkers), 1000 * float(S[walkers[0]]['xc'][-1])) * 1.05 + 5
    lo = min(0.0, min(1000 * float(np.min(S[w]['x'])) for w in walkers))
    X = lambda t: X0 + (t - t0) / max(t1 - t0, 1e-9) * (X1 - X0)
    Y = lambda v: Y1 - (v - lo) / max(hi - lo, 1e-9) * (Y1 - Y0)
    tw = S[walkers[0]]['t_walk_end']
    if t0 < tw < t1:
        dr.rectangle([X(tw), Y0, X1, Y1], fill=(246, 243, 236))
    step = 100 if hi > 300 else 50
    for v in np.arange(0, hi, step):
        dr.line([(X0, Y(v)), (X1, Y(v))], fill=(232, 232, 232))
        dr.text((X0 - 4, Y(v)), f'{v:.0f}', fill=(90, 90, 90), font=fk, anchor='rm')
    for v in np.arange(math.ceil(t0), t1 + 1e-9, 1.0 if t1 - t0 > 4 else 0.5):
        dr.text((X(v), Y1 + 3), f'{v:g}', fill=(90, 90, 90), font=fk, anchor='ma')
    dr.line([(X0, Y0), (X0, Y1), (X1, Y1)], fill=(150, 150, 150))
    dr.text((X0, Y0 - 5), 'torso travel along the start heading [mm]: actual solid, commanded dashed; time [s]; shaded = return to crouch', fill=(30, 30, 30), font=ft, anchor='ls')
    for i, w in enumerate(walkers):
        s, col = S[w], rgb(COLORS[i % len(COLORS)])
        k = (s['t'] >= t0) & (s['t'] <= t1)
        pts = [(X(a), Y(1000 * b)) for a, b in zip(s['t'][k], s['x'][k])]
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
        cp = [(X(a), Y(1000 * b)) for a, b in zip(s['t'][k], s['xc'][k])]
        for j in range(0, len(cp) - 1, 2):
            dr.line([cp[j], cp[j + 1]], fill=col, width=1)
        dr.text((X1 + 10, Y0 + 14 * i), f"{label(w)}: {1000 * s['x'][-1]:.0f} mm", fill=col, font=ft)
    if path:
        im.save(path)
    return np.asarray(im).copy(), (X0, X1, Y0, Y1, t0, t1)


def series(row):
    T, T9, R = row['trace'], row['trace9'], row.get('ret_trace') or []
    t = [x['t'] for x in T9] + [T9[-1]['t'] + x['t_ret'] for x in R]
    return {'t': np.array(t), 'x': np.array([x['x'] for x in T9] + [x['x'] for x in R]), 'xc': np.array([x['xc'] for x in T9] + [T9[-1]['xc']] * len(R)),
            't_walk_end': T9[-1]['t']}


def render(walkers, runs, S, views, out, t0, t1, fps_sim, name, sub):
    from PIL import Image
    fd = out / f'frames_{name}'
    fd.mkdir(exist_ok=True)
    width = 3 * VW
    strip, box = plot_strip(walkers, S, t0, t1, width)
    times = np.arange(t0, t1 + 1e-9, 1.0 / fps_sim)
    for fi, t in enumerate(times):
        rows = []
        for i, w in enumerate(walkers):
            r = runs[w]
            cap = r['capture']
            ct = np.asarray(cap['t'])
            k = int(np.clip(np.searchsorted(ct, t, side='right') - 1, 0, len(ct) - 1))
            q = np.asarray(cap['qpos'][k])
            tr9 = r['trace9']
            k9 = int(np.clip(np.searchsorted([x['t'] for x in tr9], t, side='right') - 1, 0, len(tr9) - 1))
            h, origin = r['_h0'], r['_xy0']
            imgs = [views.render(q, 'side', h, origin), views.render(q, 'front', h, origin, ruler=False),
                    views.render(q, 'top', h, origin, ruler=True, paths=trail(tr9, k9))]
            s = S[w]
            ki = int(np.clip(np.searchsorted(s['t'], t, side='right') - 1, 0, len(s['t']) - 1))
            phase = 'RETURN' if t > s['t_walk_end'] + 1e-9 else 'WALK'
            st = f"  STOP {r['stop']} {r['stop_t']:.2f}s" if r['stop'] and t >= r['stop_t'] - 1e-9 else ''
            rt = '' if phase == 'WALK' else ('  return OK' if r['ret_success'] else '  return FAIL')
            feet = ' '.join(f"{'LR'[f]}:{'SWING' if tr9[k9]['swing'][f] else 'PLANT'}" for f in range(2))
            ncl = sum(1 for td in r['tds'] if td['t_td'] <= t + 1e-9 and td.get('alt') and td['peak'] >= 0.003 and td['air'] >= 0.04 - 1e-9 and td['fwd'] >= 0.008)
            imgs[0] = text(imgs[0], [(f'{label(w)} [{phase}]{st}{rt}', rgb(COLORS[i % len(COLORS)])),
                                     (f"t {t:5.2f}s travel {1000 * s['x'][ki]:4.0f} / cmd {1000 * s['xc'][ki]:3.0f} mm", (20, 20, 20))])
            imgs[1] = text(imgs[1], [('FRONT', (60, 60, 60)), (feet, (20, 20, 20))])
            imgs[2] = text(imgs[2], [('TOP, walking right (blue L / orange R swing, dark planted)', (60, 60, 60)), (f'clean steps (3 mm/40 ms/8 mm) {ncl}', (20, 20, 20))])
            rows.append(np.concatenate(imgs, axis=1))
        grid = np.concatenate(rows, axis=0)
        head = text(np.full((22, grid.shape[1], 3), 255, np.uint8), [(sub, (20, 20, 20))], xy=(5, 5), size=11)
        cur = strip.copy()
        x0, x1, y0, y1, a, b = box
        xx = int(round(x0 + (t - a) / max(b - a, 1e-9) * (x1 - x0)))
        cur[y0:y1, max(xx - 1, 0):xx + 1] = (200, 30, 30)
        frame = np.concatenate([head, grid, cur], axis=0)
        frame = frame[:frame.shape[0] - frame.shape[0] % 2, :frame.shape[1] - frame.shape[1] % 2]
        Image.fromarray(frame).save(fd / f'f{fi:05d}.png')
    mp4 = out / f'{name}.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', str(mp4)], check=True)
    for f in fd.glob('*.png'):
        f.unlink()
    fd.rmdir()
    return mp4, len(times)


def paths_png(walkers, runs, path):
    from PIL import Image, ImageDraw
    W, H = 360, 260
    im = Image.new('RGB', (W * len(walkers), H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f = _font(11)
    for i, w in enumerate(walkers):
        r = runs[w]
        h, o = r['_h0'], r['_xy0']
        ax, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        tr = r['trace9']
        xs = [((np.asarray(x['feet_xy'][fo]) - o) @ ax, (np.asarray(x['feet_xy'][fo]) - o) @ lat) for x in tr for fo in range(2)]
        xmax = max(0.25, max(a for a, _ in xs) + 0.03)
        sc = (W - 30) / (xmax + 0.05)
        P = lambda u, v: (i * W + 15 + (u + 0.05) * sc, H / 2 - v * sc * 1.0)
        for k in range(0, int(xmax / 0.1) + 1):
            x0 = P(0.1 * k, 0)[0]
            dr.line([(x0, 20), (x0, H - 34)], fill=(235, 235, 235))
            dr.text((x0, H - 32), f'{100 * k}', fill=(120, 120, 120), font=f, anchor='ma')
        for fo, col in ((0, (37, 99, 235)), (1, (232, 89, 12))):
            prev = None
            for x in tr:
                p = np.asarray(x['feet_xy'][fo]) - o
                q = P(p @ ax, p @ lat)
                c = col if x['swing'][fo] else (40, 40, 40)
                if prev is not None:
                    dr.line([prev, q], fill=c, width=2)
                prev = q
        dr.text((i * W + 8, 4), f"{label(w)}: travel {1000 * r['travel_m']:.0f} mm, swings with a loop {100 * r['loop_frac']:.0f} %", fill=rgb(COLORS[i % len(COLORS)]), font=f)
    dr.text((8, H - 6), 'top-down foot paths, start heading -> right [mm]; lateral scale = forward scale; blue L / orange R swing, dark planted', fill=(80, 80, 80), font=f, anchor='ls')
    im.save(path)


def pick_seed(grip):
    for s in VE.seeds('V9_VIDEO', 40, offset=VE.GRIPS.index(grip) * 100):
        r = VE.run(dict(policy='V8C', placement='v7_shell', kg=C9.EVAL_KG, seed=s, grip=grip, mu=VE.grip_mu(grip, s)))
        if r['standable'] and not r['stopped']:
            return s
    return VE.seeds('V9_VIDEO', 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walkers', nargs='+', required=True, help='V8C and/or <branch>:<checkpoint zip>')
    ap.add_argument('--grip', required=True, choices=VE.GRIPS)
    ap.add_argument('--placement', default='v7_shell')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed if a.seed is not None else pick_seed(a.grip)
    mu = VE.grip_mu(a.grip, seed)
    env = VE._env()
    runs, S = {}, {}
    for w in a.walkers:
        pol = 'V8C' if w == 'V8C' else 'V9:' + w.split(':', 1)[1]
        r = VE.run(dict(policy=pol, placement=a.placement, kg=C9.EVAL_KG, seed=seed, grip=a.grip, mu=mu, trace=True, capture=True, keep_tds=True))
        q0 = np.asarray(r['capture']['qpos'][0])
        r['_xy0'] = np.asarray(r['trace9'][0]['torso_xy'], float)
        r['_h0'] = float(r['trace9'][0]['yaw'])
        runs[w] = r
        S[w] = series(r)
        with open(out / f"traces_{label(w).replace(' ', '_')}.csv", 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['t_s', 'travel_mm', 'cmd_mm', 'lat_mm', 'L_x', 'L_y', 'R_x', 'R_y', 'L_swing', 'R_swing', 'L_load', 'R_load', 'L_sole_mm', 'R_sole_mm', 'q_prog', 'q_grip', 'q_str'])
            for x in r['trace9']:
                wr.writerow([f"{x['t']:.2f}", f"{1000 * x['x']:.1f}", f"{1000 * x['xc']:.1f}", f"{1000 * x['y']:.1f}"] + [f'{v:.4f}' for v in np.asarray(x['feet_xy']).ravel()]
                            + [int(x['swing'][0]), int(x['swing'][1]), f"{x['loads'][0]:.2f}", f"{x['loads'][1]:.2f}", f"{1000 * x['sole_z'][0]:.1f}", f"{1000 * x['sole_z'][1]:.1f}",
                               f"{x['q_prog']:.3f}", f"{x['q_grip']:.3f}", f"{x['q_str']:.3f}"])
        del q0
    views = Views(env.env.model)
    sub = (f"SIMULATION 1.806 kg, grip {a.grip} (mu {mu:.2f}), seed {seed}; Pi profile: crouch, 0 -> 0.025 m/s at 0.010 m/s^2, 10 s (219 mm commanded), "
           f"no push, then the Pi return to crouch")
    t_end = max(float(S[w]['t'][-1]) for w in a.walkers)
    v1, n1 = render(a.walkers, runs, S, views, out, 0.0, t_end, 30.0, 'walk_1x', sub)
    t2 = []                                                 # the second REAL step (>= 3 mm clearance, >= 4 mm forward) of each walker
    for r in runs.values():
        real = [td for td in r['tds'] if td['peak'] >= 0.003 and td['fwd'] >= 0.004]
        t2.append(real[1]['t_td'] if len(real) >= 2 else 3.6)
    t_first = min(4.0, max(t2) + 0.4)
    v2, n2 = render(a.walkers, runs, S, views, out, 0.0, t_first, 120.0, 'first_steps_0.25x', sub + '  [0.25x: first two steps]')
    paths_png(a.walkers, runs, out / 'paths.png')
    keep = ('travel_m', 'clean_A', 'clean_B', 'productive_m', 'slide_rate', 'drag_share', 'loop_frac', 'rev_per_swing', 'first_two', 'head_max_deg', 'stopped', 'stop',
            'ret_success', 'walk_score9', 'mu')
    (out / 'metrics.json').write_text(json.dumps({label(w): {k: r[k] for k in keep} for w, r in runs.items()}, indent=1, default=float) + '\n')
    (out / 'meta.json').write_text(json.dumps({'walkers': {label(w): w for w in a.walkers}, 'grip': a.grip, 'mu': mu, 'seed': seed, 'placement': a.placement,
                                               'frames': {'walk_1x': n1, 'first_steps_0.25x': n2}}, indent=1) + '\n')
    print(f'video -> {v1}, {v2}; seed {seed}, mu {mu:.2f}', flush=True)


if __name__ == '__main__':
    main()
