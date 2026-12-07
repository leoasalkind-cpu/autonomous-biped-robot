#!/usr/bin/env python3
"""Matched V8 videos (EVALUATION ONLY, simulation): parent and V8-A / B / C on the SAME episode (seed, mass, friction, start).

    .venv/bin/python experiments/walk_v8/v8/v8_video.py --walkers PARENT A:<zip> B:<zip> C:<zip> --grip A --out <dir>

Per frame: side views (2 x 2 grid) with a floor ruler (marks every 50 mm, long every 100 mm, red = start), live text (time, phase
WALK / RETURN, torso travel vs commanded distance, cumulative planted-foot slide, clean steps, stop); below, on one clock for all
walkers: torso travel (solid) vs the integrated command (dashed), cumulative planted-foot slide, torso pitch change, and all eight joints
(target dashed, measured solid). The return to crouch (Pi sequence) follows the 5 s walk on the same clock.
Outputs: walk_1x.mp4 (walk + return), first_steps_0.25x.mp4 (0 - 2.0 s), return_0.25x.mp4 (4.8 s - end), plots.png, traces_<walker>.csv,
metrics.json, meta.json.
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
import common as CM  # noqa: E402
import v8_eval as VE  # noqa: E402

VIEW_W, VIEW_H = 400, 300
COLORS = ['#555555', '#2563eb', '#e8590c', '#0f8a6a']          # parent grey, A blue, B orange, C teal (validated palette + neutral)


def label(w):
    return 'V06-A2 parent' if w == 'PARENT' else f'V8-{w.split(":")[0]}'


def rgb(c):
    return tuple(int(c[j:j + 2], 16) for j in (1, 3, 5))


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _ticks(lo, hi, n=4):
    raw = max(hi - lo, 1e-9) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    v, out = math.ceil(lo / step) * step, []
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _line(dr, pts, col, width, dash=False):
    if len(pts) < 2:
        return
    if not dash:
        dr.line(pts, fill=col, width=width)
        return
    for i in range(0, len(pts) - 1, 2):
        dr.line([pts[i], pts[i + 1]], fill=col, width=width)


def series(row):
    """walk + return traces on one clock."""
    T, R = row['trace'], row.get('ret_trace') or []
    t = [x['t'] for x in T] + [T[-1]['t'] + x['t_ret'] for x in R] if T else []
    s0 = T[-1]['slide_mm'] if T else 0.0
    out = {'t': np.array(t),
           'x': np.array([x['x'] for x in T] + [x['x'] for x in R]),
           'xc': np.array([x['xc'] for x in T] + [T[-1]['xc']] * len(R)),
           'slide': np.array([x['slide_mm'] for x in T] + [s0 + x['slide_mm'] for x in R]),
           'pitch': np.array([x['pitch'] for x in T] + [x['pitch'] for x in R]),
           'roll': np.array([x['roll'] for x in T] + [x['roll'] for x in R]),
           'q_cmd': np.degrees(np.array([x['q_cmd'] for x in T] + [x['q_cmd'] for x in R])),
           'q_meas': np.degrees(np.array([x['q_meas'] for x in T] + [x['q_meas'] for x in R])),
           'load_l': np.array([x['loads'][0] for x in T] + [x['loads'][0] for x in R]),
           'load_r': np.array([x['loads'][1] for x in T] + [x['loads'][1] for x in R]),
           'clear_l': 1000 * np.array([x['clear'][0] for x in T] + [x['clear'][0] for x in R]),
           'clear_r': 1000 * np.array([x['clear'][1] for x in T] + [x['clear'][1] for x in R]),
           'steps': np.array([x['steps'] for x in T] + [T[-1]['steps']] * len(R)),
           't_walk_end': T[-1]['t'] if T else 0.0}
    return out


def plot_base(walkers, S, t0, t1, width=800, path=None):
    from PIL import Image, ImageDraw
    sc = width / 800.0
    H = int(760 * sc)
    im = Image.new('RGB', (width, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_t, f_k = _font(int(11 * sc)), _font(int(9 * sc))
    specs = [('x', 0, 0, 2, 'torso travel [mm]: actual solid, commanded dashed'), ('slide', 0, 2, 1, 'planted-foot slide [mm]'),
             ('pitch', 0, 3, 1, 'torso pitch change [deg]')]
    specs += [(f'j{j}', 1 + j // 4, j % 4, 1, f'{VE.JOINTS[j]} [deg] target -- / meas') for j in range(8)]
    rows, cw, rh = 3, width / 4, H / 3
    boxes = {}
    for key, r, c0, span, title in specs:
        X0, X1 = int(c0 * cw + 36 * sc), int((c0 + span) * cw - 8 * sc)
        Y0, Y1 = int(r * rh + 16 * sc), int((r + 1) * rh - 16 * sc)
        ser = []
        for i, w in enumerate(walkers):
            s, col = S[w], rgb(COLORS[i % len(COLORS)])
            if key == 'x':
                ser += [(s['t'], 1000 * s['x'], col, False), (s['t'], 1000 * s['xc'], col, True)]
            elif key in ('slide', 'pitch'):
                ser.append((s['t'], s[key], col, False))
            else:
                j = int(key[1:])
                ser += [(s['t'], s['q_cmd'][:, j], col, True), (s['t'], s['q_meas'][:, j], col, False)]
        vals = [y[(t >= t0) & (t <= t1)] for t, y, _, _ in ser]
        vals = [v for v in vals if len(v)]
        lo, hi = (min(float(v.min()) for v in vals), max(float(v.max()) for v in vals)) if vals else (0.0, 1.0)
        pad = 0.08 * max(hi - lo, 1e-3)
        lo, hi = lo - pad, hi + pad
        X = lambda tt: X0 + (tt - t0) / max(t1 - t0, 1e-9) * (X1 - X0)
        Y = lambda yy: Y1 - (yy - lo) / max(hi - lo, 1e-9) * (Y1 - Y0)
        tw = S[walkers[0]]['t_walk_end']
        if t0 < tw < t1:
            dr.rectangle([X(tw), Y0, X1, Y1], fill=(246, 243, 236))
        for v in _ticks(lo, hi):
            dr.line([(X0, Y(v)), (X1, Y(v))], fill=(232, 232, 232))
            dr.text((X0 - 3 * sc, Y(v)), f'{v:g}', fill=(90, 90, 90), font=f_k, anchor='rm')
        for v in _ticks(t0, t1, 5):
            dr.text((X(v), Y1 + 2 * sc), f'{v:g}', fill=(90, 90, 90), font=f_k, anchor='ma')
        dr.line([(X0, Y0), (X0, Y1), (X1, Y1)], fill=(150, 150, 150))
        dr.text((X0, Y0 - 3 * sc), title, fill=(30, 30, 30), font=f_t, anchor='ls')
        for t, y, col, dash in ser:
            k = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
            _line(dr, [(X(a), Y(b)) for a, b in zip(t[k], y[k])], col, max(1, int(round((1.2 if dash else 1.6) * sc))), dash)
        boxes[key] = (int(X0), int(X1), int(Y0), int(Y1), t0, t1)
    x0, _, y0, _, _, _ = boxes['x']
    for i, w in enumerate(walkers):
        dr.text((x0 + 6 * sc, y0 + (4 + 11 * i) * sc), label(w), fill=rgb(COLORS[i % len(COLORS)]), font=f_k)
    dr.text((x0 + 6 * sc, y0 + (4 + 11 * len(walkers)) * sc), 'shaded = Pi return to crouch', fill=(120, 110, 90), font=f_k)
    if path:
        im.save(path)
    return np.asarray(im).copy(), boxes


def cursor(img, boxes, t):
    out = img.copy()
    for x0, x1, y0, y1, t0, t1 in boxes.values():
        if t0 <= t <= t1:
            x = int(round(x0 + (t - t0) / (t1 - t0) * (x1 - x0)))
            out[y0:y1, max(x - 1, 0):x + 1] = (200, 30, 30)
    return out


class Views:
    def __init__(self, model):
        import mujoco
        self.m, self.mj = model, mujoco
        self.d = mujoco.MjData(model)
        self.r = mujoco.Renderer(model, VIEW_H, VIEW_W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def render(self, qpos, h0, root_body, ruler):
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        p = self.d.xpos[root_body]
        self.cam.lookat[:] = [p[0], p[1], 0.24]
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 1.05, -12.0, math.degrees(h0) + 90.0
        self.r.update_scene(self.d, camera=self.cam)
        sc = self.r.scene
        xy, h = ruler
        ax = np.array([math.cos(h), math.sin(h)])
        lat = np.array([-ax[1], ax[0]])
        rot = np.array([[ax[0], lat[0], 0.0], [ax[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
        for k in range(-2, 9):
            if sc.ngeom >= sc.maxgeom:
                break
            long_ = k % 2 == 0
            g = sc.geoms[sc.ngeom]
            self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_BOX, np.array([0.0015, 0.04 if long_ else 0.025, 0.0006]),
                                 np.array([*(xy + 0.05 * k * ax + (0.13 if long_ else 0.12) * lat), 0.0006]), rot,
                                 np.array([0.05, 0.05, 0.05, 1.0] if k != 0 else [0.85, 0.1, 0.1, 1.0], np.float32))
            sc.ngeom += 1
        return self.r.render().copy()


def text(img, lines, xy=(6, 4), size=12):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    font = _font(size)
    y = xy[1]
    for ln, col in lines:
        dr.text((xy[0] + 1, y + 1), ln, fill=(255, 255, 255), font=font)
        dr.text((xy[0], y), ln, fill=col, font=font)
        y += size + 3
    return np.asarray(im)


def render(walkers, runs, S, views, root, out, t0, t1, fps_sim, name, sub):
    from PIL import Image
    fd = out / f'frames_{name}'
    fd.mkdir(exist_ok=True)
    base, boxes = plot_base(walkers, S, t0, t1)
    times = np.arange(t0, t1 + 1e-9, 1.0 / fps_sim)
    for fi, t in enumerate(times):
        tiles = []
        for i, w in enumerate(walkers):
            cap = runs[w]['capture']
            ct = np.asarray(cap['t'])
            k = int(np.clip(np.searchsorted(ct, t, side='right') - 1, 0, len(ct) - 1))
            q0 = np.asarray(cap['qpos'][0])
            h0 = 2.0 * math.atan2(q0[6], q0[3]) + runs[w]['_yaw_off']
            img = views.render(np.asarray(cap['qpos'][k]), h0, root, (q0[0:2].copy(), h0))
            s = S[w]
            ki = int(np.clip(np.searchsorted(s['t'], t, side='right') - 1, 0, len(s['t']) - 1))
            phase = 'RETURN' if t > s['t_walk_end'] + 1e-9 else 'WALK'
            r = runs[w]
            st = f"  STOP {r['stop']} {r['stop_t']:.2f}s" if r['stop'] and t >= r['stop_t'] - 1e-9 else ''
            rt = '' if phase == 'WALK' else ('  return OK' if r['ret_success'] else f"  return FAIL ({r['ret_reason']})")
            img = text(img, [(f'{label(w)}  [{phase}]{st}{rt}', rgb(COLORS[i % len(COLORS)])),
                             (f"t {t:4.2f}s travel {1000 * s['x'][ki]:4.0f} mm (cmd {1000 * s['xc'][ki]:3.0f})", (20, 20, 20)),
                             (f"slide {s['slide'][ki]:4.0f} mm  steps {int(s['steps'][ki])}  pitch {s['pitch'][ki]:+.1f}", (20, 20, 20))])
            tiles.append(img)
        n_rows = (len(tiles) + 1) // 2
        while len(tiles) < 2 * n_rows:
            tiles.append(np.full((VIEW_H, VIEW_W, 3), 255, np.uint8))
        grid = np.concatenate([np.concatenate(tiles[2 * i:2 * i + 2], axis=1) for i in range(n_rows)], axis=0)
        head = text(np.full((24, grid.shape[1], 3), 255, np.uint8), [(sub, (20, 20, 20))], xy=(6, 5), size=11)
        frame = np.concatenate([head, grid, cursor(base, boxes, t)[:, :grid.shape[1]]], axis=0)
        frame = frame[:frame.shape[0] - frame.shape[0] % 2, :frame.shape[1] - frame.shape[1] % 2]
        Image.fromarray(frame).save(fd / f'f{fi:05d}.png')
    mp4 = out / f'{name}.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '21', str(mp4)], check=True)
    for f in fd.glob('*.png'):
        f.unlink()
    fd.rmdir()
    return mp4, len(times)


def pick_seed(grip, fr):
    """the first V8_VIDEO seed whose parent episode is a standable start (no re-draw needed) - fixed before any walker is compared."""
    for s in VE.seeds('V8_VIDEO', 40):
        r = VE.run(dict(policy='PARENT', profile='pi', placement='v7_shell', kg=CM.EVAL_KG, seed=s, grip=grip, mu=VE.grip_mu(grip, s, fr)))
        if r['standable']:
            return s
    return VE.seeds('V8_VIDEO', 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walkers', nargs='+', required=True, help="PARENT and/or <branch>:<checkpoint zip>")
    ap.add_argument('--grip', required=True, help='A | B | N (frozen levels) or a number')
    ap.add_argument('--placement', default='v7_shell', choices=['v7_shell', 'v7_cad'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    fr = CM.frozen_friction()
    seed = a.seed if a.seed is not None else pick_seed(a.grip, fr)
    mu = VE.grip_mu(a.grip, seed, fr)
    env = VE._env()
    from blue_bot_rl import robot as R
    yaw_off = math.atan2(R.BODY_FROM_ROBOT[1, 0], R.BODY_FROM_ROBOT[0, 0])
    runs, S = {}, {}
    for w in a.walkers:
        pol = 'PARENT' if w == 'PARENT' else 'V8:' + w.split(':', 1)[1]
        r = VE.run(dict(policy=pol, profile='pi', placement=a.placement, kg=CM.EVAL_KG, seed=seed, grip=a.grip, mu=mu, trace=True, capture=True))
        r['_yaw_off'] = yaw_off
        runs[w] = r
        S[w] = series(r)
        with open(out / f"traces_{label(w).replace(' ', '_')}.csv", 'w', newline='') as f:
            wr = csv.writer(f)
            s = S[w]
            wr.writerow(['t_s', 'phase', 'travel_mm', 'cmd_dist_mm', 'slide_mm', 'pitch_deg', 'roll_deg', 'load_l_bw', 'load_r_bw', 'clear_l_mm', 'clear_r_mm',
                         'steps'] + [f'cmd_{j}_deg' for j in VE.JOINTS] + [f'meas_{j}_deg' for j in VE.JOINTS])
            for k in range(len(s['t'])):
                wr.writerow([f"{s['t'][k]:.3f}", 'return' if s['t'][k] > s['t_walk_end'] + 1e-9 else 'walk', f"{1000 * s['x'][k]:.1f}", f"{1000 * s['xc'][k]:.1f}",
                             f"{s['slide'][k]:.1f}", f"{s['pitch'][k]:.2f}", f"{s['roll'][k]:.2f}", f"{s['load_l'][k]:.3f}", f"{s['load_r'][k]:.3f}",
                             f"{s['clear_l'][k]:.1f}", f"{s['clear_r'][k]:.1f}", int(s['steps'][k])]
                            + [f'{x:.2f}' for x in s['q_cmd'][k]] + [f'{x:.2f}' for x in s['q_meas'][k]])
    views = Views(env.env.model)
    sub = (f"SIMULATION 1.806 kg ({a.placement}), floor friction mu {mu:.2f} (grip {a.grip}), seed {seed}; Pi launcher: crouch, "
           f"0 -> 0.025 m/s at 0.010 m/s^2, 5 s, then Pi return to crouch")
    t_end = max(float(S[w]['t'][-1]) for w in a.walkers)
    v1, n1 = render(a.walkers, runs, S, views, env.env.root, out, 0.0, t_end, 30.0, 'walk_1x', sub)
    v2, n2 = render(a.walkers, runs, S, views, env.env.root, out, 0.0, 2.0, 120.0, 'first_steps_0.25x', sub + '  [0.25x]')
    v3, n3 = render(a.walkers, runs, S, views, env.env.root, out, 4.8, t_end, 120.0, 'return_0.25x', sub + '  [0.25x]')
    plot_base(a.walkers, S, 0.0, t_end, width=1400, path=out / 'plots.png')
    keep = ('travel_m', 'slide_mm', 'slide_rate', 'steps', 'stopped', 'stop', 'stop_t', 'ret_success', 'ret_reason', 'walk_score', 'walk_ok',
            'clear_mm', 'drag_share', 'pitch_fwd_15', 'pitch_back_15', 'lat_max_m', 'head_max_deg', 'mu', 'mu_eff')
    (out / 'metrics.json').write_text(json.dumps({label(w): {k: r[k] for k in keep} for w, r in runs.items()}, indent=1, default=float) + '\n')
    (out / 'meta.json').write_text(json.dumps({'walkers': {label(w): w for w in a.walkers}, 'grip': a.grip, 'mu': mu, 'seed': seed, 'placement': a.placement,
                                               'videos': {'walk_1x': n1, 'first_steps_0.25x': n2, 'return_0.25x': n3}}, indent=1) + '\n')
    print(f'video -> {v1}, {v2}, {v3}; seed {seed}, mu {mu:.2f}')


if __name__ == '__main__':
    main()
