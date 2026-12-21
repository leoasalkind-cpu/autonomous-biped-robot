#!/usr/bin/env python3
"""Side-by-side straight-line videos of the current models (SIMULATION ONLY, Mac). 2026-12-09.

Each model walks the SAME start (seed, converter placement, surface) in the same evaluation harness used for the reports
(overnight_20261208/evalc.py: V13 = eval22 harness, V19 = seq4 session harness; 1.839 kg, converter position ESTIMATED, Pi protections).
Only the first 10 s walk is shown (V19 sessions continue to brake / restart off-camera, exactly as evaluated).

Per model column:
  top     3D chase view from BEHIND, camera fixed on the start line (it follows forward progress only, not sideways drift), so the
          green start line shows any drift; footprints at each touchdown (blue = physical left, orange = physical right)
  middle  FRONT view (camera facing the robot) and SIDE view (from the robot's right), both following the torso, start line + footprints drawn
  bottom  top-down map: start line (green), torso path (black), footprints; SIDEWAYS IS DRAWN 3x the forward scale (labelled)
  text    time, forward distance, sideways offset (+ = left), heading, step length L / R (stride: forward advance of each foot between its own
          touchdowns, median so far), lift L / R (median swing apex of the sole above the floor / pile top), stop reason if any

    .venv/bin/python experiments/videos_20261209/straight_line_videos.py            # all three videos
"""
import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
EXP = PKG / 'experiments'
sys.path.insert(0, str(EXP / 'surface_20261209'))
OUT = HERE / 'out'
FPS, SUB = 25, 2                      # sim ticks are 20 ms; every 2nd tick -> 25 fps real time
W, H = 1920, 1440
SMALL_H = 260                         # front / side view height (2026-12-09: user asked for front + side views in every video)

V13 = [('v13_cl_str_4000k', 'reference - on the Pi', 'walk_v13_2/parent/checkpoint_4000k.zip'),
       ('v13.2_strait_improved 7000k', 'overnight child (Columbia pkg)', 'walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip'),
       ('v13_3_robust c3_4000k', 'today - earned A/B', 'campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip')]
P19 = 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'
V19 = [('v19_sess_w6000k', 'reference - on the Pi', P19),
       ('v19.2_straiter_sym 3000k', 'overnight child (Columbia pkg)', 'walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k.zip'),
       ('v19_4_startup c3_3200k', 'today - no A/B (sideways)', 'campaign_20261209/runs/v19_4_startup/checkpoints/c3_3200k.zip'),
       ('v19_grip_rug c3_2000k', 'today - surface child', 'surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip')]
GRIP = [('v19_sess_w6000k', 'reference - on the Pi', P19),
        ('v19_grip_medium final_4186k', 'surface child', 'surface_20261209/runs/v19_grip_medium/final/c3_final_4186k.zip'),
        ('v19_grip_high c3_2000k', 'surface child', 'surface_20261209/runs/v19_grip_high/checkpoints/c3_2000k.zip'),
        ('v19_grip_rug c3_2000k', 'surface child', 'surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip')]
SSR = 'straight_speed_20261209/runs/'
SS = [('v19_sess_w6000k', 'baseline - on the Pi', P19),
      ('ss_control 3600k', 'no drift penalty', SSR + 'ss_control/checkpoints/ss_3600k.zip'),
      ('ss_drift_mod 3600k', 'drift 0.25 / cm / cycle', SSR + 'ss_drift_mod/checkpoints/ss_3600k.zip'),
      ('ss_drift_strong 3600k', 'drift 1.0 / cm / cycle', SSR + 'ss_drift_strong/checkpoints/ss_3600k.zip')]
VIDEOS = [
    {'name': 'v13_family_parquet', 'title': 'V13 family - parquet (mu 0.40-0.50), held-out start 28500012 / v7_cad', 'family': 'v13', 'seed': 28500012,
     'placement': 'v7_cad', 'surface': 'parquet', 'models': V13},
    {'name': 'v19_family_parquet', 'title': 'V19 walkers - parquet (mu 0.40-0.50), held-out start 28500006 / v7_cad', 'family': 'v19', 'seed': 28500006,
     'placement': 'v7_cad', 'surface': 'parquet', 'models': V19},
    {'name': 'v19_surface_children_rug', 'title': 'V19 surface children - simulated rug (ESTIMATE: mu 1.6, pivot, soft, 3 mm pile), start 29500002 / v7_shell',
     'family': 'v19', 'seed': 29500002, 'placement': 'v7_shell', 'surface': 'rug', 'models': GRIP},
    {'name': 'ss_arms_parquet', 'title': 'Straight-then-fast arms (stopped 3600k) - parquet (mu 0.40-0.50), start 28500006 / v7_cad', 'family': 'v19',
     'seed': 28500006, 'placement': 'v7_cad', 'surface': 'parquet', 'models': SS},
    {'name': 'ss_arms_rug', 'title': 'Straight-then-fast arms (stopped 3600k) - simulated rug (ESTIMATE), start 29500002 / v7_shell', 'family': 'v19',
     'seed': 29500002, 'placement': 'v7_shell', 'surface': 'rug', 'models': SS},
]


# ------------------------------------------------------------------ worker: run one model, capture the first walk, render the 3D view
def run_one(job):
    import torch as th
    th.set_num_threads(1)
    import surf as S
    import evalc as E
    cap = {'m': None, 'qpos': [], 't': [], 'feet': [], 'load': [], 'sole_z': []}
    base_init, base_tick = E.Meter.__init__, E.Meter.tick

    def init(self, e):
        base_init(self, e)
        if cap['m'] is None:
            cap['m'] = self

    def tick(self, t):
        base_tick(self, t)
        if self is cap['m']:
            e = self.e
            cap['qpos'].append(e.data.qpos.copy())
            cap['t'].append(t)
            cap['feet'].append([e.data.xpos[e.foot_bodies[k]][:2].copy() for k in (0, 1)])
            cap['load'].append((e.foot_forces() / max(float(e.weight), 1e-6)).tolist())
            pts, _ = e.soles()
            cap['sole_z'].append([float(pts[k][2]) for k in (0, 1)])
    E.Meter.__init__, E.Meter.tick = init, tick
    task = {'label': job['label'], 'zip': str(EXP / job['zip']), 'family': job['family'], 'seed': job['seed'], 'surface': job['surface'],
            'placement': job['placement'], 'cond': 'nominal', 'set': 'VIDEO', 'mass': '1.839'}
    if job['surface'] == 'rug' and job['family'] == 'v13':
        sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug']
        E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
        env_model = E._env13().env
        S.apply_surface(env_model, sp)
        row = E.run13(task)
        margin = float(sp['margin'])
    elif job['surface'] == 'rug':
        sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug']
        row = S.run_surf({**task, 'surf': sp})
        env_model = E._env19().env
        margin = float(sp['margin'])
    elif job['family'] == 'v13':
        row = E.run13(task)
        env_model = E._env13().env
        margin = 0.0
    else:
        row = E.run19(task)
        env_model = E._env19().env
        margin = 0.0
    M = cap['m']
    e = env_model
    x0, yaw0 = M.xy0.copy(), M.yaw0
    fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
    lat = np.array([-fwd[1], fwd[0]])
    loc = lambda p: (float((np.asarray(p) - x0) @ fwd), float((np.asarray(p) - x0) @ lat))  # noqa: E731
    # touchdowns + swing apex per foot
    n = len(cap['t'])
    td, apex, cur = [], [[], []], [None, None]
    for k in range(n):
        for leg in (0, 1):
            ld = cap['load'][k][leg]
            if ld <= 0.05:
                z = 1000 * (cap['sole_z'][k][leg] - margin)
                cur[leg] = z if cur[leg] is None else max(cur[leg], z)
            elif ld > 0.3 and cur[leg] is not None:
                fx, fy = loc(cap['feet'][k][leg])
                td.append({'k': k, 'leg': leg, 'x': fx, 'y': fy, 'world': cap['feet'][k][leg].tolist(), 'apex_mm': cur[leg]})
                apex[leg].append((k, cur[leg]))
                cur[leg] = None
    torso = [loc(q[0:2]) for q in cap['qpos']]
    head = list(M.T['h'][:n])                                    # the evaluation's own heading (+ = left), same ticks
    # 3D render
    import mujoco
    m = e.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, job['vw'])
    m.vis.global_.offheight = max(m.vis.global_.offheight, job['vh'])
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, job['vh'], job['vw'], max_geom=12000)
    sw = (job['vw'] // 2 - 4) // 2 * 2
    r2 = mujoco.Renderer(m, SMALL_H, sw, max_geom=12000)              # front and side views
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
        add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.75, 0.0025, 0.0004], [*(x0 + 0.6 * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for j in range(-1, 13):                                      # 10 cm ticks across the line
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.0015, 0.03, 0.0004], [*(x0 + 0.1 * j * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for s in td:
            if s['k'] > k:
                break
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.012, 0.008, 0.0005], [*s['world'], zf + 0.0002], FOOT[s['leg']])
    for k in range(SUB - 1, n, SUB):
        d.qpos[:] = cap['qpos'][k]
        mujoco.mj_forward(m, d)
        xf = torso[k][0]
        look = x0 + xf * fwd                                         # on the start line: sideways drift shows against it
        cam.lookat[:] = [look[0] + 0.12 * fwd[0], look[1] + 0.12 * fwd[1], 0.10]
        cam.distance, cam.elevation, cam.azimuth = 1.05, -32.0, math.degrees(yaw0)
        r.update_scene(d, camera=cam)
        marks(r.scene, k)
        frames.append(r.render().copy())
        p = d.xpos[1]                                                # front and side follow the torso
        for az, store in ((180.0, fronts), (90.0, sides)):           # front: facing the robot; side: from the robot's RIGHT
            cam.lookat[:] = [p[0], p[1], 0.17]
            cam.distance, cam.elevation, cam.azimuth = 0.85, -8.0, math.degrees(yaw0) + az
            r2.update_scene(d, camera=cam)
            marks(r2.scene, k)
            store.append(r2.render().copy())
    r.close()
    r2.close()
    out = OUT / job['video'] / f"{job['idx']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = None if row.get('completed') else f"{row.get('stop')} at {row.get('stop_t'):.1f} s"
    np.savez_compressed(out, frames=np.stack(frames), fronts=np.stack(fronts), sides=np.stack(sides), t=np.array(cap['t']), torso=np.array(torso), head=np.array(head))
    meta = {'label': job['label'], 'role': job['role'], 'td': [{k: v for k, v in s.items() if k != 'world'} for s in td], 'stop': stop,
            'dist_m': row.get('dist_m'), 'lat_end_m': row.get('lat_end_m'), 'head_end_deg': row.get('head_end_deg'), 'n': n}
    (out.with_suffix('.json')).write_text(json.dumps(meta, default=float))
    return job['label'], stop, row.get('dist_m'), row.get('lat_end_m')


# ------------------------------------------------------------------ compose
def font(sz, bold=False):
    from PIL import ImageFont
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if bold else ('/System/Library/Fonts/Supplemental/Arial.ttf',)) + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(v):
    from PIL import Image, ImageDraw
    nm = len(v['models'])
    cw = W // nm
    D = [np.load(OUT / v['name'] / f'{i}.npz') for i in range(nm)]
    Mt = [json.loads((OUT / v['name'] / f'{i}.json').read_text()) for i in range(nm)]
    nf = max(len(d['frames']) for d in D)
    vh = D[0]['frames'].shape[1]
    sh = D[0]['fronts'].shape[1]
    top = 62
    smy = top + 70 + vh + 30                                         # front / side row (captions above)
    mapy0 = smy + sh + 24
    maph = H - mapy0 - 150
    F = {s: font(s) for s in (15, 17, 19)}
    FB = {s: font(s, True) for s in (17, 20, 24)}
    # map scale: forward 0..1.1 m over maph px; sideways 3x
    fwd_m = 1.1
    sy = maph / fwd_m
    sx = 3 * sy
    INK, INK2, GREEN, BLUE, ORANGE, RED = (25, 25, 25), (100, 100, 100), (25, 160, 70), (38, 100, 235), (232, 90, 13), (210, 40, 40)
    path = OUT / f"{v['name']}.mp4"
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)], stdin=subprocess.PIPE)
    hold = FPS * 2
    for fi in range(nf + hold):
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 16), v['title'], font=FB[24], fill=INK)
        g.text((W - 20, 20), 'simulation, 1.839 kg (converter position estimated), Pi protections on', font=F[17], fill=INK2, anchor='ra')
        for i in range(nm):
            d, mt = D[i], Mt[i]
            nfi = len(d['frames'])
            f = min(fi, nfi - 1)
            k = min((f + 1) * SUB - 1, mt['n'] - 1)
            x0 = i * cw
            g.text((x0 + 12, top + 6), mt['label'], font=FB[20], fill=INK)
            g.text((x0 + 12, top + 34), mt['role'], font=F[17], fill=INK2)
            fr = Image.fromarray(d['frames'][f])
            img.paste(fr, (x0 + (cw - fr.width) // 2, top + 70))
            g.text((x0 + 12, top + 74), 'behind (camera on the start line)', font=F[15], fill=(255, 255, 255))
            fo, si = Image.fromarray(d['fronts'][f]), Image.fromarray(d['sides'][f])
            sx0 = x0 + (cw - fo.width - si.width - 6) // 2
            g.text((sx0, smy - 22), 'front', font=FB[17], fill=INK)
            g.text((sx0 + fo.width + 6, smy - 22), "side (robot's right)", font=FB[17], fill=INK)
            img.paste(fo, (sx0, smy))
            img.paste(si, (sx0 + fo.width + 6, smy))
            # map
            mx0, my0 = x0 + cw // 2, mapy0 + maph            # start point (bottom centre)
            g.rectangle([x0 + 8, mapy0 - 8, x0 + cw - 8, mapy0 + maph + 8], fill=(255, 255, 255), outline=(220, 220, 220))
            for c in range(-15, 16, 5):                         # sideways grid every 5 cm
                px = mx0 - c / 100 * sx
                if x0 + 10 < px < x0 + cw - 10:
                    g.line([px, mapy0, px, my0], fill=(235, 235, 235) if c else GREEN, width=1 if c else 3)
                    if c:
                        g.text((px, my0 + 10), f'{c:+d}', font=F[15], fill=INK2, anchor='ma')
            for yy in range(0, 11):
                py = my0 - yy / 10 * sy
                g.line([x0 + 10, py, x0 + 22, py], fill=INK2)
                if yy % 2 == 0:
                    g.text((x0 + 26, py), f'{yy / 10:.1f} m', font=F[15], fill=INK2, anchor='lm')
            for s in mt['td']:
                if s['k'] > k:
                    break
                px, py = mx0 - s['y'] * sx, my0 - s['x'] * sy
                g.rectangle([px - 5, py - 3, px + 5, py + 3], fill=BLUE if s['leg'] == 0 else ORANGE)
            T = d['torso'][:k + 1]
            pts = [(mx0 - y * sx, my0 - x * sy) for x, y in T[::2]]
            if len(pts) > 1:
                g.line(pts, fill=INK, width=2)
            px, py = mx0 - T[-1][1] * sx, my0 - T[-1][0] * sy
            g.ellipse([px - 5, py - 5, px + 5, py + 5], fill=INK)
            # stats
            tt = d['t'][k]
            stl = [[], []]
            for s in mt['td']:
                if s['k'] <= k:
                    stl[s['leg']].append(s)
            step = [np.median(np.diff([s['x'] for s in L])) * 1000 if len(L) > 2 else float('nan') for L in stl]
            lift = [np.median([s['apex_mm'] for s in L]) if L else float('nan') for L in stl]
            ty = mapy0 + maph + 34
            lines = [f't {tt:4.1f} s    forward {T[-1][0]:.2f} m    sideways {100 * T[-1][1]:+.1f} cm',
                     f"heading {d['head'][k]:+.1f} deg    steps {len(stl[0])} L / {len(stl[1])} R",
                     f'stride (same foot) L / R  {step[0]:.0f} / {step[1]:.0f} mm    lift L / R  {lift[0]:.0f} / {lift[1]:.0f} mm']
            for j, ln in enumerate(lines):
                g.text((x0 + 14, ty + 24 * j), ln, font=F[17], fill=INK)
            if mt['stop'] and f >= nfi - 1:
                g.text((x0 + 14, ty + 74), f"STOPPED: {mt['stop']}", font=FB[17], fill=RED)
            elif f >= nfi - 1:
                g.text((x0 + 14, ty + 74), '10 s walk completed', font=FB[17], fill=GREEN)
            if i:
                g.line([x0, top, x0, H - 10], fill=(210, 210, 210), width=2)
        g.text((20, H - 26), 'Map: green = start line, black = torso path, blue = physical LEFT footprint, orange = RIGHT. Sideways drawn 3x forward scale '
               '(cm labels). + sideways = left.', font=F[15], fill=INK2)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    return path


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', help='video names to (re)render (default: all)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    vids = [v for v in VIDEOS if not a.only or v['name'] in a.only]
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in vids:
        nm = len(v['models'])
        vw = min(W // nm - 16, 620)
        for i, (lab, role, z) in enumerate(v['models']):
            jobs.append({'video': v['name'], 'idx': i, 'label': lab, 'role': role, 'zip': z, 'family': v['family'], 'seed': v['seed'],
                         'placement': v['placement'], 'surface': v['surface'], 'vw': vw - vw % 2, 'vh': 400})
    with mp.get_context('spawn').Pool(min(len(jobs), a.workers), maxtasksperchild=1) as p:
        for res in p.imap_unordered(run_one, jobs):
            print('ran', res, flush=True)
    for v in vids:
        print('wrote', compose(v), flush=True)


if __name__ == '__main__':
    main()
