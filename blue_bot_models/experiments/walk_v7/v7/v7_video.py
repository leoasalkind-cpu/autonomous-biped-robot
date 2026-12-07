#!/usr/bin/env python3
"""Matched walker videos + CSV traces on ONE clock (EVALUATION ONLY, simulation). Item 4 of the V7 request.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v7/v7/v7_video.py --walkers V06 V7:<run>/checkpoints/checkpoint_XXXk.zip \
        --profile native --out experiments/walk_v7/results/video/native_v06_v7
    ... --walkers V06 GoalV2 --profile pi --physical      # Pi-profile replay, with the real Goal V2 floor log's IMU pitch overlaid

Every walker runs the SAME episode (same environment, 1.806 kg placement, seed, start, command profile); t = 0 is the first walking tick
(the command starts ramping; on the Pi this is the first PPO tick after Enter + the static check).
Per walker: side view and front view, camera following the torso; a floor ruler along the start heading (marks every 50 mm, long marks
every 100 mm, red mark = the torso's start position) gives the side view a distance reference.
Plots under the views (cursor = current time): torso pitch change (+ = nose forward), forward distance (actual CoM travel; dashed =
commanded distance = integrated command), swing-foot clearance left / right (lowest point of each foot above the floor), and all eight
joints: commanded target (dashed) vs measured angle (solid).
Outputs in --out: walk_1x.mp4 (whole episode, real time), first_two_steps_0.25x.mp4 (t 0 .. end of the 2nd swing + 0.3 s, quarter speed),
traces_<walker>.csv (one row per 20 ms control tick, identical clock for all walkers), metrics.json, meta.json, plots_full.png.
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
import v7_eval as VE  # noqa: E402

VIEW_W, VIEW_H = 400, 300
COLORS = ['#2a6fdb', '#e8590c', '#2f9e44', '#862e9c']          # walker identity: fixed order, never cycled
PHYS_COLOR = '#555555'
PHYS = Path.home() / 'Desktop' / 'ppo_floor_20261127_175745.json'


def label(w):
    if w == 'V06':
        return 'V06-B3-A 300K (parent)'
    if w == 'GoalV2':
        return 'Goal V2'
    if w.startswith('V7:'):
        p = Path(w[3:])
        return f"V7 {p.stem}" if p.stem != 'v7_init' else 'V7 (initial = V06)'
    return w


def pick_seed(profile, placement):
    """first V7_BASE seed where V06 completes the profile without a stop or Pi-limit trip (a representative, not a cherry-picked best)."""
    for s in VE.seeds('V7_BASE', 48):
        r = VE.run(dict(policy='V06', profile=profile, placement=placement, kg=CM.EVAL_KG, seed=s))
        if r['standable'] and not r['stopped'] and not r['pi_trip']:
            return s
    raise SystemExit('no clean V06 episode found')


def write_csv(path, T):
    cols = ['t', 'cmd_mps', 'cmd_dist_m', 'travel_m', 'lateral_m', 'pitch_deg', 'pitch_imu_deg', 'pitch_rate_dps', 'roll_deg', 'tilt_deg',
            'clear_l_mm', 'clear_r_mm', 'load_l_bw', 'load_r_bw']
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols + [f'q_cmd_{j}_deg' for j in VE.JOINTS] + [f'q_meas_{j}_deg' for j in VE.JOINTS] + [f'q_feedback_{j}_deg' for j in VE.JOINTS])
        for i in range(len(T['t'])):
            w.writerow([f'{T[c][i]:.6g}' for c in cols] + [f'{x:.4f}' for x in T['q_cmd'][i]] + [f'{x:.4f}' for x in T['q_meas'][i]]
                       + [f'{x:.4f}' for x in T['q_fb'][i]])


def physical_trace():
    if not PHYS.exists():
        return None
    d = json.loads(PHYS.read_text())
    tk = d['ticks'] if isinstance(d.get('ticks'), list) else d['ppo']['ticks']
    t = np.array([x['t'] for x in tk])
    g = np.array([x['grav'] for x in tk])
    p = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
    return {'t': t, 'pitch': p - p[0], 'q_cmd': np.degrees(np.array([x['q_cmd'] for x in tk])),
            'q_meas': np.degrees(np.array([x['q_meas'] for x in tk])), 'cmd': np.array([x['cmd_mps'] for x in tk])}


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _ticks(lo, hi, n=4):
    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    v = math.ceil(lo / step) * step
    out = []
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _hex(c):
    return tuple(int(c[j:j + 2], 16) for j in (1, 3, 5))


def _polyline(dr, pts, col, width, dash=None):
    if len(pts) < 2:
        return
    if dash is None:
        dr.line(pts, fill=col, width=width, joint='curve')
        return
    on, off = dash
    acc, draw = 0.0, True
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < seg - 1e-9:
            left = (on if draw else off) - acc
            step = min(left, seg - pos)
            if draw:
                a, b = pos / max(seg, 1e-9), (pos + step) / max(seg, 1e-9)
                dr.line([(x0 + a * (x1 - x0), y0 + a * (y1 - y0)), (x0 + b * (x1 - x0), y0 + b * (y1 - y0))], fill=col, width=width)
            pos += step
            acc += step
            if acc >= (on if draw else off) - 1e-9:
                acc, draw = 0.0, not draw


def plot_base(walkers, traces, t0, t1, phys, path=None, width=VIEW_W * 2):
    """PIL plot panel. -> (RGB array, {axis: (x0_px, x1_px, y0_px, y1_px, t0, t1)}); the time cursor is drawn per frame.
    Walker identity = colour (fixed order); commanded / target = dashed, actual / measured = solid; grey dash-dot = the REAL robot."""
    from PIL import Image, ImageDraw
    sc = width / 800.0
    H = int(960 * sc)
    im = Image.new('RGB', (width, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_t, f_k = _font(int(11 * sc)), _font(int(9 * sc))
    ml, mr, mt, mb, gx, gy = int(36 * sc), int(8 * sc), int(16 * sc), int(16 * sc), int(10 * sc), int(8 * sc)
    rows = 4
    rh = (H - int(4 * sc)) / rows
    specs = [('pitch', 0, 0, 2, 'torso pitch change [deg] (+ nose forward)'), ('dist', 0, 2, 2, 'forward distance [mm]: actual solid, commanded dashed'),
             ('clear_l', 1, 0, 2, 'left foot clearance [mm]'), ('clear_r', 1, 2, 2, 'right foot clearance [mm]')]
    specs += [(f'j{j}', 2 + j // 4, j % 4, 1, f'{VE.JOINTS[j]} [deg]  target -- / measured') for j in range(8)]
    cw = width / 4
    series = {k: [] for k, *_ in specs}
    for i, w in enumerate(walkers):
        T, c = traces[w], _hex(COLORS[i % len(COLORS)])
        t = T['t']
        series['pitch'].append((t, T['pitch_deg'], c, None))
        series['dist'].append((t, 1000 * T['travel_m'], c, None))
        series['dist'].append((t, 1000 * T['cmd_dist_m'], c, (5, 4)))
        series['clear_l'].append((t, T['clear_l_mm'], c, None))
        series['clear_r'].append((t, T['clear_r_mm'], c, None))
        for j in range(8):
            series[f'j{j}'].append((t, T['q_cmd'][:, j], c, (5, 4)))
            series[f'j{j}'].append((t, T['q_meas'][:, j], c, None))
    if phys is not None:
        series['pitch'].append((phys['t'], phys['pitch'], _hex(PHYS_COLOR), (7, 3)))
    boxes = {}
    for key, r, c0, span, title in specs:
        X0 = int(c0 * cw) + ml
        X1 = int((c0 + span) * cw) - mr
        Y0 = int(r * rh) + mt
        Y1 = int((r + 1) * rh) - mb
        vals = [y[(t >= t0 - 1e-9) & (t <= t1 + 1e-9)] for t, y, _, _ in series[key]]
        vals = [v for v in vals if len(v)]
        lo = min(float(v.min()) for v in vals) if vals else 0.0
        hi = max(float(v.max()) for v in vals) if vals else 1.0
        if key.startswith('clear'):
            lo, hi = -1.0, max(15.0, hi * 1.05)
        pad = 0.08 * max(hi - lo, 1e-3)
        lo, hi = lo - pad, hi + pad
        if hi - lo < 1.0:
            mid = 0.5 * (hi + lo)
            lo, hi = mid - 0.5, mid + 0.5
        X = lambda tt: X0 + (tt - t0) / max(t1 - t0, 1e-9) * (X1 - X0)
        Y = lambda yy: Y1 - (yy - lo) / (hi - lo) * (Y1 - Y0)
        for v in _ticks(lo, hi):
            dr.line([(X0, Y(v)), (X1, Y(v))], fill=(232, 232, 232), width=1)
            dr.text((X0 - int(3 * sc), Y(v)), f'{v:g}', fill=(90, 90, 90), font=f_k, anchor='rm')
        for v in _ticks(t0, t1, 5):
            dr.line([(X(v), Y0), (X(v), Y1)], fill=(242, 242, 242), width=1)
            dr.text((X(v), Y1 + int(2 * sc)), f'{v:g}', fill=(90, 90, 90), font=f_k, anchor='ma')
        if lo < 0 < hi:
            dr.line([(X0, Y(0)), (X1, Y(0))], fill=(190, 190, 190), width=1)
        dr.line([(X0, Y0), (X0, Y1), (X1, Y1)], fill=(150, 150, 150), width=1)
        dr.text((X0, Y0 - int(3 * sc)), title, fill=(30, 30, 30), font=f_t, anchor='ls')
        for t, y, col, dash in series[key]:
            k = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
            pts = [(X(a), Y(b)) for a, b in zip(t[k], y[k])]
            _polyline(dr, pts, col, max(1, int(round(1.6 * sc))) if dash is None else max(1, int(round(1.2 * sc))), dash)
        boxes[key] = (int(X0), int(X1), int(Y0), int(Y1), t0, t1)
    x0, _, y0, _, _, _ = boxes['pitch']
    ly = y0 + int(4 * sc)
    for i, w in enumerate(walkers):
        dr.text((x0 + int(6 * sc), ly), label(w), fill=_hex(COLORS[i % len(COLORS)]), font=f_k)
        ly += int(11 * sc)
    if phys is not None:
        dr.text((x0 + int(6 * sc), ly), 'REAL ROBOT: Goal V2 floor log 27 Nov 17:57:45 (IMU pitch)', fill=_hex(PHYS_COLOR), font=f_k)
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
        self.m = model
        self.d = mujoco.MjData(model)
        self.r = mujoco.Renderer(model, VIEW_H, VIEW_W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.mj = mujoco

    def render(self, qpos, h0, root_body, az_off, ruler=None):
        """ruler = (start_xy, heading): floor marks every 50 mm (long every 100 mm) along the start heading, 0 at the start position."""
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        p = self.d.xpos[root_body]
        self.cam.lookat[:] = [p[0], p[1], 0.24]
        self.cam.distance = 1.05
        self.cam.elevation = -12.0
        self.cam.azimuth = math.degrees(h0) + az_off
        self.r.update_scene(self.d, camera=self.cam)
        if ruler is not None:
            sc = self.r.scene
            xy, h = ruler
            ax = np.array([math.cos(h), math.sin(h)])
            lat = np.array([-ax[1], ax[0]])
            rot = np.array([[ax[0], lat[0], 0.0], [ax[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
            for k in range(-2, 21):
                if sc.ngeom >= sc.maxgeom:
                    break
                long_ = k % 2 == 0
                pos = np.array([*(xy + 0.05 * k * ax + (0.13 if long_ else 0.12) * lat), 0.0006])
                g = sc.geoms[sc.ngeom]
                self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_BOX, np.array([0.0015, 0.04 if long_ else 0.025, 0.0006]), pos, rot,
                                     np.array([0.05, 0.05, 0.05, 1.0] if k != 0 else [0.85, 0.1, 0.1, 1.0], np.float32))
                sc.ngeom += 1
            if sc.ngeom < sc.maxgeom:
                g = sc.geoms[sc.ngeom]
                self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_BOX, np.array([0.55, 0.0012, 0.0006]),
                                     np.array([*(xy + 0.45 * ax + 0.12 * lat), 0.0006]), rot, np.array([0.1, 0.1, 0.1, 1.0], np.float32))
                sc.ngeom += 1
        return self.r.render().copy()


def text(img, lines, xy=(6, 4), size=13):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)
    except OSError:
        font = ImageFont.load_default()
    y = xy[1]
    for ln, col in lines:
        dr.text((xy[0] + 1, y + 1), ln, fill=(255, 255, 255), font=font)
        dr.text((xy[0], y), ln, fill=col, font=font)
        y += size + 3
    return np.asarray(im)


def encode(frames_dir, out, fps):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps}', '-i', str(frames_dir / 'f%05d.png'), '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '20', str(out)], check=True)


def render_video(walkers, runs, traces, h0s, views, root, out, t0, t1, fps_sim, fps_out, name, phys, sub):
    from PIL import Image
    fd = out / f'frames_{name}'
    fd.mkdir(exist_ok=True)
    base, boxes = plot_base(walkers, traces, t0, t1, phys)
    times = np.arange(t0, t1 + 1e-9, 1.0 / fps_sim)
    for fi, t in enumerate(times):
        rows = []
        for i, w in enumerate(walkers):
            cap = runs[w]['capture']
            ct = np.asarray(cap['t'])
            k = int(np.clip(np.searchsorted(ct, t, side='right') - 1, 0, len(ct) - 1))
            qp = np.asarray(cap['qpos'][k])
            q0 = np.asarray(cap['qpos'][0])
            ruler = (q0[0:2].copy(), h0s[w])
            side = views.render(qp, h0s[w], root, 90.0, ruler)
            front = views.render(qp, h0s[w], root, 180.0, ruler)
            T = traces[w]
            ki = int(np.clip(np.searchsorted(T['t'], t, side='right') - 1, 0, len(T['t']) - 1))
            stop = runs[w]['stop']
            st = f"  STOP {stop} at {runs[w]['stop_t']:.2f} s" if stop and t >= (runs[w]['stop_t'] or 1e9) - 1e-9 else ''
            info = [(f'{label(w)}{st}', tuple(int(COLORS[i % len(COLORS)][j:j + 2], 16) for j in (1, 3, 5))),
                    (f"t {t:5.2f} s  cmd {T['cmd_mps'][ki]:.3f} m/s  pitch {T['pitch_deg'][ki]:+.1f} deg  travel {1000 * T['travel_m'][ki]:.0f} mm "
                     f"(cmd {1000 * T['cmd_dist_m'][ki]:.0f})", (20, 20, 20))]
            row = np.concatenate([side, front], axis=1)
            row = text(row, info)
            row = text(row, [('side', (60, 60, 60))], xy=(6, VIEW_H - 18), size=11)
            row = text(row, [('front', (60, 60, 60))], xy=(VIEW_W + 6, VIEW_H - 18), size=11)
            rows.append(row)
        top = np.concatenate(rows, axis=0)
        head = np.full((26, top.shape[1], 3), 255, np.uint8)
        head = text(head, [(sub, (20, 20, 20))], xy=(6, 5), size=12)
        frame = np.concatenate([head, top, cursor(base, boxes, t)[:, :top.shape[1]]], axis=0)
        h, w_ = frame.shape[:2]
        frame = frame[:h - h % 2, :w_ - w_ % 2]
        Image.fromarray(frame).save(fd / f'f{fi:05d}.png')
    mp4 = out / f'{name}.mp4'
    encode(fd, mp4, fps_out)
    for f in fd.glob('*.png'):
        f.unlink()
    fd.rmdir()
    return mp4, len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walkers', nargs='+', default=['V06'])
    ap.add_argument('--profile', choices=list(VE.PROFILES), default='native')
    ap.add_argument('--placement', default='v7_shell', choices=['v7_shell', 'v7_cad'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--physical', action='store_true', help='overlay the real Goal V2 floor log (Pi profile)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed if a.seed is not None else pick_seed(a.profile, a.placement)
    env = VE._env()
    runs, traces, h0s = {}, {}, {}
    for w in a.walkers:
        r = VE.run(dict(policy=w, profile=a.profile, placement=a.placement, kg=CM.EVAL_KG, seed=seed, trace=True, capture=True))
        runs[w] = r
        T = {k: np.asarray(v, float) for k, v in r['trace'].items()}
        traces[w] = T
        q0 = np.asarray(r['capture']['qpos'][0])
        h0s[w] = env.env.yaw() if False else 2.0 * math.atan2(q0[6], q0[3])          # torso yaw from the free-joint quaternion (z rot)
        write_csv(out / f"traces_{label(w).split(' (')[0].replace(' ', '_')}.csv", T)
    from blue_bot_rl import robot as R
    yaw_off = math.atan2(R.BODY_FROM_ROBOT[1, 0], R.BODY_FROM_ROBOT[0, 0])           # robot forward relative to the torso body x axis
    h0s = {w: h + yaw_off for w, h in h0s.items()}
    phys = physical_trace() if a.physical else None
    views = Views(env.env.model)
    P = VE.PROFILES[a.profile]
    sub = (f"SIMULATION, 1.806 kg ({a.placement}), seed {seed}, robot start; command 0 -> {P['v']:.3f} m/s at {P['accel']:.3f} m/s^2"
           + ("; grey = REAL robot, Goal V2" if phys is not None else ''))
    t_end = max(float(traces[w]['t'][-1]) for w in a.walkers)
    mp4_full, n1 = render_video(a.walkers, runs, traces, h0s, views, env.env.root, out, 0.0, t_end, 30.0, 30.0, 'walk_1x', phys, sub)
    t2 = max(r['t_2steps'] for r in runs.values()) + 0.3
    mp4_slow, n2 = render_video(a.walkers, runs, traces, h0s, views, env.env.root, out, 0.0, t2, 120.0, 30.0, 'first_two_steps_0.25x', phys,
                                sub + '  [0.25x]')
    plot_base(a.walkers, traces, 0.0, t_end, phys, path=out / 'plots_full.png', width=1400)
    plot_base(a.walkers, traces, 0.0, t2, phys, path=out / 'plots_first_two_steps.png', width=1400)
    metrics = {label(w): {k: v for k, v in r.items() if k not in ('trace', 'capture')} for w, r in runs.items()}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1, default=float) + '\n')
    (out / 'meta.json').write_text(json.dumps({'walkers': {w: label(w) for w in a.walkers}, 'profile': a.profile, 'placement': a.placement,
                                               'kg': CM.EVAL_KG, 'seed': seed, 'frames_1x': n1, 'frames_0.25x': n2, 't_two_steps_end': t2,
                                               'physical_overlay': str(PHYS) if phys is not None else None,
                                               'note': 'simulation; t = 0 is the first walking tick; capture at 4 ms, frames at 30 fps (1x) and 120 fps of sim time (0.25x)'},
                                              indent=1) + '\n')
    print(f'video -> {mp4_full} ({n1} frames), {mp4_slow} ({n2} frames); seed {seed}')


if __name__ == '__main__':
    main()
